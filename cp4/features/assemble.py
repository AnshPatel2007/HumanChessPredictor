"""Construct position-aligned NumPy memmaps from verified raw feature shards."""

from collections import defaultdict
from itertools import chain
from time import monotonic

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.io import atomic_write_json, atomic_write_parquet, exclusive_file_lock
from cp4.common.paths import DATA, ROOT
from . import extract, featurize, repertoire, sampling, schema
from .positions import replay


TENSORS = DATA / "tensors"
PART = 256
FILES = ("X", "mask", "dsc_logp", "other_logmass", "U", "Cx", "y", "w", "player", "legal_logp", "legal_cand", "y_legal")


def tensor_id(spec, variant):
    sources = ("schema", "featurize", "context", "repertoire", "assemble")
    return sha256_obj({"raw_config": spec, "variant": variant,
                       "assembly_sha256": {name: sha256_file(ROOT / f"cp4/features/{name}.py") for name in sources}})[:20]


def locate_tensors(spec, variant, group):
    return TENSORS / tensor_id(spec, variant) / group


def settings_for(arm=None):
    dsc = extract.configuration(extract.DSC_CONFIG)
    policy = extract.policy_spec(dsc["precision"], dsc["batch_size"])
    path, settings = extract.engine_configuration()
    recipe = extract.configuration(extract.PILOT)["arms"][arm] if arm else extract.selected_recipe()
    mode = "shared_dsc_only" if arm else "engine_union"
    return extract.feature_spec(policy, path, settings, recipe, mode)


def positions_and_book(selection, window, run):
    records = {group: sampling.materialize(indices) for group, indices in selection.items()}
    relevant = defaultdict(lambda: (set(), set()))
    for row in chain.from_iterable(records.values()):
        window.check()
        key = replay(row["history"]).epd()
        players, events = relevant[key]
        players.add(row["player"])
        events.add(row["event_key"])
    paths = repertoire.build(window, run)
    memory = repertoire.Repertoire.from_paths(paths, relevant, window.check)
    digest = sha256_obj({path.name: extract.configuration(path.with_suffix(".done"))["sha256"] for path in paths})
    return records, memory, digest


def sizes(n, k, l):
    return {"X": ("float16", (n, k, len(schema.MOVE_NAMES))), "mask": ("uint8", (n, k)),
            "dsc_logp": ("float32", (n, k)), "other_logmass": ("float32", (n,)),
            "U": ("float16", (n, len(schema.OTHER))), "Cx": ("float16", (n, len(schema.CONTEXT_NAMES))),
            "y": ("int16", (n,)), "w": ("float32", (n,)), "player": ("int32", (n,)),
            "legal_logp": ("float32", (n, l)), "legal_cand": ("int16", (n, l)), "y_legal": ("int16", (n,))}


def encode_row(arrays, i, row, raw, book, settings, mode, variant):
    x, cx, other, prior, cand_indices, logmass, cats = featurize.inputs(row, raw, book, settings, mode, variant)
    k = arrays["mask"].shape[1]
    n = len(cand_indices)
    y_legal = raw["moves"].index(row["played"])
    y = cand_indices.index(y_legal) if y_legal in cand_indices else k
    arrays["X"][i, :n], arrays["Cx"][i], arrays["U"][i] = x, cx, other
    arrays["mask"][i, :n] = 1
    arrays["dsc_logp"][i] = -np.inf
    arrays["dsc_logp"][i, :n] = prior[cand_indices]
    arrays["other_logmass"][i] = logmass
    arrays["legal_logp"][i] = -np.inf
    arrays["legal_logp"][i, :len(prior)] = prior
    arrays["legal_cand"][i] = -1
    arrays["legal_cand"][i, :len(prior)] = k
    arrays["legal_cand"][i, cand_indices] = np.arange(n, dtype=np.int16)
    arrays["y"][i] = -1 if row["forced"] else y
    arrays["y_legal"][i] = y_legal
    arrays["player"][i] = 0
    arrays["w"][i] = 0 if row["forced"] else {"classical": 1.0, "rapid": .5, "blitz": .25}[row["format"]]
    return {key: row[key] for key in ("pos_id", "game_id", "event_key", "split", "format", "ply", "player", "target")} | {
        "categories": cats, "legal_moves": raw["moves"], "failed": raw["failed"], "forced": row["forced"]}


def open_tensors(directory):
    commit = extract.configuration(directory / "complete.json")
    paths = {name: directory / f"{name}.npy" for name in FILES} | {"meta": directory / "meta.parquet"}
    for name, path in paths.items():
        if sha256_file(path) != commit["files"][name]:
            raise ValueError(f"Tensor hash mismatch at {path}")
    arrays = {name: np.load(paths[name], mmap_mode="r", allow_pickle=False) for name in FILES}
    return arrays, pq.read_table(paths["meta"]).to_pylist()


def group(records, raw, book, book_sha, spec, variant, directory, window, progress, run):
    if not records or len(records) != len(raw):
        raise ValueError("Cannot assemble an empty or misaligned feature group")
    settings = spec["settings"]["candidate_settings"]
    n, k, l = len(records), settings["k_max"], max(len(row["logp"]) for row in raw)
    config = {"source": sha256_obj(spec), "positions": sha256_obj([row["pos_id"] for row in records]),
              "feature_content_sha256": sha256_obj(raw), "repertoire_sha256": book_sha,
              "variant": variant, "n": n, "k": k, "l": l}
    path = directory / "checkpoint.json"
    progress.write(force=True, dataset=directory.name, total=n, processed=0, checkpointed=0)
    with exclusive_file_lock(directory / "write.lock"):
        done = directory / "complete.json"
        if done.exists():
            if extract.configuration(done)["config"] != config:
                raise ValueError(f"Tensor inputs differ at {directory}")
            open_tensors(directory)
            run.log(f"Verified tensor checkpoint {directory.name}: {n:,} positions")
            return
        if path.exists():
            checkpoint = extract.configuration(path)
            if checkpoint["config"] != config:
                raise ValueError(f"Cannot resume modified tensor inputs at {directory}")
            start = checkpoint["count"]
            mode = "r+"
        else:
            start, mode = 0, "w+"
        arrays = {name: np.lib.format.open_memmap(directory / f"{name}.npy", mode=mode, dtype=dtype, shape=shape)
                  for name, (dtype, shape) in sizes(n, k, l).items()}
        tic = monotonic()
        for first in range(start, n, PART):
            window.check(20)
            last = min(n, first + PART)
            details = [encode_row(arrays, i, records[i], raw[i], book, settings, spec["mode"], variant)
                       for i in range(first, last)]
            for value in arrays.values():
                value.flush()
            atomic_write_parquet(directory / f"meta_{first:06d}.parquet", pa.Table.from_pylist(details), compression="zstd")
            atomic_write_json(path, {"config": config, "count": last})
            rate = (last - start) / max(.001, monotonic() - tic)
            progress.write(processed=last, checkpointed=last, positions_per_s=rate, eta_s=(n - last) / rate)
        metadata = [row for first in range(0, n, PART)
                    for row in pq.read_table(directory / f"meta_{first:06d}.parquet").to_pylist()]
        meta = directory / "meta.parquet"
        if [row["pos_id"] for row in metadata] != [row["pos_id"] for row in records]:
            raise ValueError("Tensor metadata is misaligned after resume")
        atomic_write_parquet(meta, pa.Table.from_pylist(metadata), compression="zstd")
        features = {name: sha256_file(directory / f"{name}.npy") for name in FILES}
        features["meta"] = sha256_file(meta)
        atomic_write_json(done, {"config": config, "files": features})
        run.artifact(done)
        run.log(f"Assembled {n:,} positions in {directory}")


def norm_stats(directory, train_group):
    train = directory / train_group
    if train_group not in {"POP-TRAIN", "pilot_train", "pilot_train_extended"}:
        raise ValueError("Normalization is fitted to POP-TRAIN exclusively")
    arrays, _ = open_tensors(train)
    results = {}
    for key in ("X", "Cx", "U"):
        values = np.asarray(arrays[key][arrays["mask"].astype(bool)] if key == "X" else arrays[key], dtype=np.float32)
        mean, std = values.mean(axis=0), values.std(axis=0)
        results[key] = {"mean": mean.tolist(), "std": np.where(std > 1e-6, std, 1).tolist()}
    label = "extended" if train_group.endswith("_extended") else "pilot" if train_group == "pilot_train" else "S1"
    path = directory / f"norm_stats_{label}.json"
    atomic_write_json(path, {"fit_group": train_group, "input": sha256_file(train / "complete.json"), "stats": results})
    return path


def assemble_groups(selection, arm, variant, suffix, window, progress, run):
    spec = settings_for(arm)
    positions, memory, book_sha = positions_and_book(selection, window, run)
    for name, records in positions.items():
        group_name = name + suffix
        source = extract.group_path(spec, group_name)
        raw = extract.read_feature_group(source, spec, records)
        directory = locate_tensors(spec, variant, group_name)
        group(records, raw, memory, book_sha, spec, variant, directory, window, progress, run)
        atomic_write_json(directory.parent / "feature_schema.json", schema.specification())
        if name in {"POP-TRAIN", "pilot_train"}:
            run.artifact(norm_stats(directory.parent, group_name))
