"""Development-only paired comparisons with matching position identities."""

from collections import defaultdict

import numpy as np
import pyarrow as pa

from cp4.common.io import atomic_write_parquet
from cp4.eval.bootstrap import paired_mean_delta
from cp4.eval.metrics import summarize


def cluster_unit(split):
    return "game" if split.startswith(("TGT-", "WCC-")) else "event"


def cluster_key(row, unit=None):
    if (unit or cluster_unit(row["split"])) == "game":
        return row["game_id"]
    return row["event_key"] or row["game_id"]


def comparison(a, b):
    if [row["pos_id"] for row in a] != [row["pos_id"] for row in b]:
        raise ValueError("Paired rows are in different position order")
    if [row["played"] for row in a] != [row["played"] for row in b]:
        raise ValueError("Paired positions have different human moves")
    return paired_mean_delta(np.array([row["hit"] for row in a], dtype=np.float64) - [row["hit"] for row in b],
                             [cluster_key(row) for row in a])


def prediction_rows(dataset, details, probs=None):
    arrays = dataset.arrays
    rows = []
    for index, meta in enumerate(dataset.metadata):
        legal = meta["legal_moves"]
        target = arrays["y_legal"][index]
        predicted = details["predicted"][index]
        k = arrays["mask"].shape[1]
        row = {**meta, "played": legal[target], "top1": legal[predicted], "hit": bool(details["top1"][index]),
               "rank": int(details["rank"][index]), "nll": float(details["nll"][index]),
               "confidence": float(details["confidence"][index]), "in_candidates": bool(arrays["y"][index] < k),
               "argmax_other": bool(arrays["legal_cand"][index, predicted] == k)}
        if probs is not None:
            policy = probs[index, :len(legal)]
            row["probabilities"] = policy.tolist()
            row["other_mass"] = float(policy[arrays["legal_cand"][index, :len(legal)] == k].sum())
        rows.append(row)
    return rows


def write_predictions(path, dataset, details, probs=None):
    rows = prediction_rows(dataset, details, probs)
    atomic_write_parquet(path, pa.Table.from_pylist(rows), compression="zstd")
    return rows


def category_metrics(rows):
    bins = defaultdict(list)
    for row in rows:
        for category in row["categories"]:
            bins[category].append(row)
    return {category: {**summarize({"top1": np.array([row["hit"] for row in group]),
                                   "rank": np.array([row["rank"] for row in group]),
                                   "confidence": np.array([row["confidence"] for row in group]),
                                   "nll": np.array([row["nll"] for row in group])}),
                       "clusters": len({cluster_key(row) for row in group}), "cluster_unit": cluster_unit(group[0]["split"])}
            for category, group in sorted(bins.items())}
