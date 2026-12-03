"""Batch access and training-only normalization across verified tensor packs."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.io import atomic_write_json
from cp4.common.paths import DATA
from cp4.features.assemble import FILES
from cp4.features.extract import configuration
from cp4.features.schema import CONTEXT_NAMES


KEYS = ("X", "mask", "dsc_logp", "other_logmass", "U", "Cx", "y", "w", "legal_logp", "legal_cand", "y_legal")


@lru_cache(maxsize=256)
def _open(directory, digest):
    commit = configuration(directory / "complete.json")
    if sha256_file(directory / "complete.json") != digest:
        raise ValueError(f"Tensor receipt changed at {directory}")
    arrays = {}
    for key in FILES:
        path = directory / f"{key}.npy"
        if sha256_file(path) != commit["files"][key]:
            raise ValueError(f"Tensor digest changed at {path}")
        arrays[key] = np.load(path, mmap_mode="r", allow_pickle=False)
    if sha256_file(directory / "meta.parquet") != commit["files"]["meta"]:
        raise ValueError(f"Tensor metadata digest changed at {directory}")
    return arrays


class PackSet:
    def __init__(self, paths):
        self.paths = tuple(map(Path, paths))
        if not self.paths:
            raise ValueError("A population cohort needs at least one verified tensor pack")
        self.receipts = [configuration(path / "wp15.json") for path in self.paths]
        self.digests = [value["tensor_sha256"] for value in self.receipts]
        self.packs = tuple(_open(path, digest) for path, digest in zip(self.paths, self.digests, strict=True))
        self.ends = np.cumsum([len(arrays["y"]) for arrays in self.packs])
        self.starts = np.r_[0, self.ends[:-1]]
        self.n = int(self.ends[-1])
        self.minimum_elo = np.concatenate([item["min_elo"] for item in self.receipts])
        if len(self.minimum_elo) != self.n:
            raise ValueError("Tensor Elo rows are misaligned")

    def digest(self, indices):
        return sha256_obj({"packs": self.digests, "indices": indices.tolist()})

    def segments(self, indices):
        at = np.searchsorted(self.ends, indices, side="right")
        for block in np.unique(at):
            local = np.flatnonzero(at == block)
            yield self.packs[block], local, indices[local] - self.starts[block]

    def gather(self, indices):
        parts = list(self.segments(indices))
        output = {}
        for key in KEYS:
            first = parts[0][0][key]
            if key in ("legal_logp", "legal_cand"):
                width = max(arrays[key].shape[1] for arrays, _, _ in parts)
                value = np.full((len(indices), width), -np.inf if key == "legal_logp" else -1, dtype=first.dtype)
                for arrays, local, source in parts:
                    value[local, :arrays[key].shape[1]] = arrays[key][source]
            else:
                value = np.empty((len(indices), *first.shape[1:]), dtype=first.dtype)
                for arrays, local, source in parts:
                    value[local] = arrays[key][source]
            output[key] = value
        return output


def normalization(packs, indices, window):
    digest = packs.digest(indices)
    path = DATA / "tensors/wp15_norm" / f"{digest}.json"
    if path.is_file():
        record = configuration(path)
        if record["input"] != digest or record["fit_positions"] != len(indices):
            raise ValueError("Saved normalization refers to another training cohort")
        return path
    moments = {}
    for start in range(0, len(indices), 2_048):
        window.check(20)
        selected = packs.gather(indices[start:start + 2_048])
        for key in ("X", "Cx", "U"):
            data = selected[key][selected["mask"].astype(bool)] if key == "X" else selected[key]
            values = data.astype(np.float64)
            count, total, squared = moments.get(key, (0, 0, 0))
            moments[key] = count + len(values), total + values.sum(0), squared + (values * values).sum(0)
    stats = {}
    for key, (count, total, squared) in moments.items():
        mean = total / count
        sd = np.sqrt(np.maximum(0, squared / count - mean**2))
        stats[key] = {"mean": mean.tolist(), "std": np.where(sd > 1e-6, sd, 1).tolist()}
    atomic_write_json(path, {"fit_group": "POP-TRAIN", "input": digest, "fit_positions": len(indices), "stats": stats})
    return path


class PopulationData:
    def __init__(self, packs, norm, *, indices=None, evaluation=False, omit=(), elo_weight=None):
        self.packs = packs
        self.indices = np.arange(packs.n) if indices is None else np.asarray(indices, dtype=np.int64)
        if (not len(self.indices) or self.indices.min() < 0 or self.indices.max() >= packs.n
                or len(np.unique(self.indices)) != len(self.indices)):
            raise ValueError("Population view is empty, contains duplicates or extends outside its verified packs")
        self.directory = Path("Population evaluation" if evaluation else f"POP-TRAIN · {len(self.indices):,} unique")
        self.digest = sha256_obj([packs.digest(self.indices), list(omit), elo_weight])
        self.omit = [CONTEXT_NAMES.index(name) for name in omit]
        self.elo_weight = elo_weight
        self.stats = {key: tuple(torch.tensor(stats[name], dtype=torch.float32, device="cuda") for name in ("mean", "std"))
                      for key, stats in configuration(norm)["stats"].items()}
        if evaluation:
            if len(packs.paths) != 1 or not np.array_equal(self.indices, np.arange(packs.n)):
                raise ValueError("Evaluation requires one complete, ordered development pack")
            self.arrays = packs.packs[0]
            self.metadata = pq.read_table(packs.paths[0] / "meta.parquet").to_pylist()
            self.mover_elo = np.asarray(packs.receipts[0]["mover_elo"])
            for row, elo in zip(self.metadata, self.mover_elo, strict=True):
                if elo >= 2700:
                    row["categories"].append("elite_2700")

    def __len__(self):
        return len(self.indices)

    def batches(self, count, order=None):
        order = np.arange(len(self)) if order is None else order
        for start in range(0, len(order), count):
            indices = self.indices[order[start:start + count]]
            block = self.packs.gather(indices)
            if self.elo_weight:
                block["w"][self.packs.minimum_elo[indices] < self.elo_weight] *= .35
            batch = {key: torch.as_tensor(value, dtype=torch.bool if key == "mask" else torch.long
                                         if key in {"y", "y_legal", "legal_cand"} else torch.float32, device="cuda")
                     for key, value in block.items()}
            batch["raw_cx"] = batch["Cx"].clone()
            for key, (mean, std) in self.stats.items():
                batch[key] = ((batch[key] - mean) / std).clamp(-12, 12)
            batch["X"] *= batch["mask"].unsqueeze(-1)
            batch["Cx"][:, self.omit] = 0
            batch["raw_cx"][:, self.omit] = 0
            yield batch
