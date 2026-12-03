import json
from collections import Counter, defaultdict
from math import log

import chess
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.io import atomic_write_json, atomic_write_parquet, atomic_write_text, exclusive_file_lock
from cp4.common.paths import CONFIGS, DATA, ROOT
from cp4.data.ledger import ANCHOR, open_batches
from .positions import TARGETS, earlier_match_scores, has_choice, position_rows


SAMPLE = DATA / "manifests/samples_v1.parquet"
SAMPLE_PIN = CONFIGS / "samples_v1.sha256"
PILOT = CONFIGS / "pilot_engine_budget_v1.json"
SEED = 20261202
POP = {"POP-TRAIN": (20_000, 50_000, 100_000, 250_000, 500_000), "POP-VAL": (10_000, 20_000),
       "POSTWIN-DEV": (10_000,)}
TARGET = ("TGT-TRAIN", "TGT-VAL", "TGT-DEV-C", "WCC-RETRO")
S1 = (*POP, *TARGET)
GAME_SAMPLE_COLUMNS = ("game_id", "white_elo", "black_elo", "white_target", "black_target", "format",
                       "event_key", "moves_uci", "date_best", "in_dsc_window")
SAMPLE_SCHEMA = pa.schema([("split", pa.string()), ("game_id", pa.string()), ("event_key", pa.string()),
                           ("ply", pa.int16())])


def games(split, columns=None):
    for batch in open_batches(split, columns):
        yield from batch.to_pylist()


def _eligible(game, population):
    if game["format"] != "classical":
        return False
    if population:
        return min(game["white_elo"] or 0, game["black_elo"] or 0) >= 2400
    return any(game[f"{side}_target"] in TARGETS for side in ("white", "black"))


def sampled_plies(game, rng, *, population):
    board = chess.Board()
    eligible = []
    target_turns = tuple(game[f"{side}_target"] in TARGETS for side in ("white", "black"))
    for ply, move in enumerate(game["moves_uci"]):
        if (population or target_turns[ply % 2]) and has_choice(board):
            eligible.append(ply)
        board.push_uci(move)
    if not population:
        return eligible
    buckets = defaultdict(list)
    for ply in eligible:
        buckets[min(ply // 20, 4)].append(ply)
    for plies in buckets.values():
        rng.shuffle(plies)
    picked = []
    while buckets and len(picked) < 10:
        for key in rng.permutation(sorted(buckets)):
            picked.append(buckets[key].pop())
            if not buckets[key]:
                del buckets[key]
            if len(picked) == 10:
                break
    return picked


def sample_split(split, passed_games, *, check=lambda: None):
    population = split in POP
    rng = np.random.default_rng(SEED)
    ranked, missing = [], []
    for game in passed_games:
        if not _eligible(game, population):
            continue
        elos = game["white_elo"], game["black_elo"]
        if not all(elo is not None and elo > 0 for elo in elos):
            missing.append(game["game_id"])
            continue
        weight = 2 if population and max(elos) >= 2650 else 1
        key = -log(max(rng.random(), np.finfo(float).tiny)) / weight
        ranked.append((key, game["game_id"], game))
    ranked.sort()
    records = []
    bound = POP[split][-1] if population else None
    for index, (_, gid, game) in enumerate(ranked):
        if index % 64 == 0:
            check()
        for ply in sampled_plies(game, rng, population=population):
            records.append(dict(split=split, game_id=gid, event_key=game["event_key"], ply=ply))
        if bound is not None and len(records) >= bound:
            break
    return records[:bound], missing


def freeze_samples(run, check):
    from .store import write_rows, read_rows

    with exclusive_file_lock(SAMPLE.with_suffix(".lock")):
        if SAMPLE_PIN.exists():
            return load_samples()
        parts = SAMPLE.parent / "sample_parts_v1"
        provenance = {"split_manifest": ANCHOR.read_text(encoding="utf-8").strip(), "seed": SEED,
                      "sampler": sha256_file(ROOT / "cp4/features/sampling.py"),
                      "replay": sha256_file(ROOT / "cp4/features/positions.py")}
        version = json.dumps(provenance, sort_keys=True)
        records, exclusions = [], {}
        for name in S1:
            check()
            path = parts / name / f"{provenance['sampler'][:16]}.parquet"
            metadata = path.with_suffix(".json")
            if not metadata.exists() or not path.exists():
                subset, missing = sample_split(name, games(name, GAME_SAMPLE_COLUMNS), check=check)
                write_rows(path, subset, SAMPLE_SCHEMA, {"config": version})
                atomic_write_json(metadata, {"config": provenance, "missing_elo": missing})
            extra = json.loads(metadata.read_text(encoding="utf-8"))
            if extra["config"] != provenance:
                raise ValueError(f"Sampling checkpoint provenance mismatch for {name}")
            subset = read_rows(path, {"config": version})
            records.extend(subset)
            exclusions[name] = extra["missing_elo"]
            run.log(f"Sample {name}: {len(subset):,} eligible positions, {len(exclusions[name])} games missing Elo")
        if SAMPLE.exists():
            raise ValueError(f"Unpinned prior manifest exists at {SAMPLE}; preserve it before regenerating")
        atomic_write_parquet(SAMPLE, pa.Table.from_pylist(records, schema=SAMPLE_SCHEMA), compression="zstd")
        atomic_write_json(SAMPLE.with_suffix(".json"), {**provenance, "excluded_missing_elo_games": exclusions,
                                                       "position_counts": dict(Counter(row["split"] for row in records))})
        atomic_write_text(SAMPLE_PIN, sha256_file(SAMPLE) + "\n")
        for path in (SAMPLE, SAMPLE_PIN, SAMPLE.with_suffix(".json")):
            run.artifact(path)
    return load_samples()


def load_samples():
    if sha256_file(SAMPLE) != SAMPLE_PIN.read_text(encoding="utf-8").strip():
        raise ValueError("Position manifest no longer matches its frozen hash")
    table = pq.read_table(SAMPLE)
    return {name: table.filter(pc.equal(table["split"], name)).to_pylist() for name in S1}


def s1_indices(samples, split, block=1):
    if split not in samples:
        raise ValueError(f"{split} is not part of the open feature manifest")
    if split not in POP:
        if block != 1:
            raise ValueError(f"Only block 1 exists for {split}")
        return samples[split]
    if not 1 <= block <= len(POP[split]):
        raise ValueError(f"Invalid block {block} for {split}")
    return samples[split][(POP[split][block - 2] if block > 1 else 0):POP[split][block - 1]]


def pilot_indices(samples, *, extended=False):
    spec = json.loads(PILOT.read_text(encoding="utf-8"))
    train, val, target = spec["train"], spec["validation"], spec["transfer"]
    val_indices = s1_indices(samples, val["split"])
    event_sizes = Counter(row["event_key"] for row in val_indices)
    events, event_rows = set(), 0
    for event in sorted(event_sizes, key=lambda event: sha256_obj([spec["seed"], event])):
        events.add(event)
        event_rows += event_sizes[event]
        if event_rows >= val["tune_count"]:
            break
    tune = [row for row in val_indices if row["event_key"] in events][:val["tune_count"]]
    comparison = [row for row in val_indices if row["event_key"] not in events]
    count = len(comparison) if extended else val["compare_count"]
    if len(comparison) < count:
        raise ValueError("Insufficient POP-VAL positions outside the tuning events")
    return {"pilot_train": samples[train["split"]][:(8000 if extended else train["count"])],
            "pilot_tune": tune, "pilot_compare": comparison[:count],
            "pilot_transfer": samples[target["split"]]}


def materialize(selection):
    if not selection:
        return []
    split, = {row["split"] for row in selection}
    by_game = defaultdict(list)
    for row in selection:
        by_game[row["game_id"]].append(row["ply"])
    selected = {game["game_id"]: game for game in games(split) if game["game_id"] in by_game}
    if selected.keys() != by_game.keys():
        raise ValueError("Selected games are missing from the frozen split")
    match = earlier_match_scores(selected.values()) if split == "WCC-RETRO" else {}
    positions = {row["pos_id"]: row for gid, plies in by_game.items()
                 for row in position_rows(selected[gid], plies, match)}
    return [positions[f"{row['game_id']}:{row['ply']}"] for row in selection]
