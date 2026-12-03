"""Measure DSC accuracy across the data-release window using open development splits."""

from collections import Counter
from datetime import date
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp4.common.guard import HeavyWindowClosed
from cp4.common.io import atomic_write_json, atomic_write_text
from cp4.common.paths import DATA
from cp4.common.runrec import RunRecord, utc_stamp
from cp4.common.winpower import keep_awake
from cp4.features import extract, sampling
from cp4.features.dsc_batch import DscBatch, model_files
from cp4.features.runtime import ComputeWindow, Progress


def rows_for_e1(samples, window):
    def h2(game):
        day = game["date_best"]
        return day is not None and date(2025, 7, 1) <= day < date(2026, 1, 1) and game["in_dsc_window"]

    prior, _ = sampling.sample_split("POP-TRAIN", (game for game in sampling.games("POP-TRAIN", sampling.GAME_SAMPLE_COLUMNS)
                                                   if h2(game)), check=window.check)
    choices = {"in_POP-VAL": samples["POP-VAL"][:10_000], "in_2025-H2": prior[:10_000],
               "post_POSTWIN-DEV": samples["POSTWIN-DEV"][:10_000]}
    return {name: sampling.materialize(indices) for name, indices in choices.items()}


def outcomes(records, policies):
    result = []
    for row, policy in zip(records, policies, strict=True):
        elos = row["white_elo"], row["black_elo"]
        mover_elo = elos[row["ply"] % 2]
        elo_bucket = min(max(mover_elo // 100 - 24, 0), 3)
        bucket = elo_bucket, min(row["ply"] // 20, 4)
        target = policy["moves"].index(row["played"])
        best = min(range(len(policy["moves"])), key=lambda i: (-policy["logp"][i], policy["moves"][i]))
        result.append((row["event_key"] or row["game_id"], bucket, best == target,
                       float(logsumexp(policy["logp"]) - policy["logp"][target])))
    return result


def weighted(group, common, reference, seed):
    eligible = [row for row in group if row[1] in common]
    counts = Counter(row[1] for row in eligible)
    clusters = sorted({row[0] for row in eligible})
    at = {name: i for i, name in enumerate(clusters)}
    values = np.zeros((len(clusters), 3), dtype=np.float64)
    for event, bucket, hit, ll in eligible:
        weight = reference[bucket] / counts[bucket]
        values[at[event]] += (weight, weight * hit, weight * ll)
    total, hit, ll = values.sum(0)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(100):
        ids = rng.integers(len(values), size=(100, len(values)))
        selected = values[ids].sum(axis=1)
        draws.extend(selected[:, 1] / selected[:, 0])
    return {"n": len(eligible), "events": len(clusters), "top1": float(hit / total), "ll": float(ll / total),
            "outside_common_support": len(group) - len(eligible)}, np.asarray(draws)


def main():
    config = extract.configuration(extract.DSC_CONFIG)
    if config["status"] != "E2_validated":
        raise ValueError("E1 requires the measured E2 precision")
    with RunRecord(Path(__file__), config) as run, keep_awake():
        progress = Progress(run, "E1 DSC window study")
        try:
            window = ComputeWindow()
            run.artifact(extract.DSC_CONFIG, input=True)
            run.artifact(sampling.SAMPLE_PIN, input=True)
            for path in model_files():
                run.artifact(path, input=True)
            groups = rows_for_e1(sampling.load_samples(), window)
            model = lru_cache(maxsize=1)(DscBatch)
            spec = extract.policy_spec(config["precision"], config["batch_size"])
            measures = {}
            for name, positions in groups.items():
                progress.write(force=True, dataset=name, processed=0, checkpointed=0, total=len(positions))
                raw = extract.policies(positions, "E1_" + name, spec, model, window, progress, run)
                measures[name] = outcomes(positions, raw)
            reference = Counter(row[1] for row in measures["post_POSTWIN-DEV"])
            common = set.intersection(*(set(row[1] for row in group) for group in measures.values()))
            measures["in_pooled"] = measures["in_POP-VAL"] + measures["in_2025-H2"]
            summaries, boot = {}, {}
            for i, (group, values) in enumerate(measures.items()):
                summaries[group], boot[group] = weighted(values, common, reference, 20261202 + i)
            gaps = {}
            post = "post_POSTWIN-DEV"
            for key in ("in_POP-VAL", "in_2025-H2", "in_pooled"):
                gaps[key] = {"top1_delta": summaries[key]["top1"] - summaries[post]["top1"],
                             "ci95": np.percentile(boot[key] - boot[post], [2.5, 97.5]).tolist()}
            pooled = gaps["in_pooled"]
            action = pooled["top1_delta"] > .01 and pooled["ci95"][0] > 0
            path = DATA / "reports" / f"E1_dsc_window_{utc_stamp(run.start)}.json"
            result = {"groups": summaries, "gaps": gaps, "common_cells": sorted(common), "countermeasure_triggered": action,
                      "report_scope": "open development", "reserve_accessed": False}
            atomic_write_json(path, result)
            lines = ["# E1 DSC performance by training window", "",
                     "Classical development positions are standardized to POSTWIN-DEV's mover Elo and ply mix.",
                     "The per-game cap yields fewer than 10,000 post-window positions.", "",
                     "| Slice | Positions | Event clusters | Top-1 | Log loss |", "| --- | ---: | ---: | ---: | ---: |"]
            for name, group in summaries.items():
                lines.append(f"| {name} | {group['n']:,} | {group['events']} | {group['top1']:.2%} | {group['ll']:.4f} |")
            lines += ["", f"Pooled in-window gap {100 * pooled['top1_delta']:+.2f} pp "
                      f"(95% CI {100 * pooled['ci95'][0]:+.2f} to {100 * pooled['ci95'][1]:+.2f} pp).",
                      f"Pre-registered countermeasure {'triggered' if action else 'not triggered'}. The reserve was untouched."]
            atomic_write_text(path.with_suffix(".md"), "\n".join(lines) + "\n")
            for artifact in (path, path.with_suffix(".md")):
                run.artifact(artifact)
            run.log(f"E1 report written to {path.name}. Countermeasure triggered: {action}")
            progress.write(force=True, state="complete", eta_s=0, positions_per_s=None)
        except BaseException as exc:
            paused = isinstance(exc, HeavyWindowClosed)
            progress.write(force=True, state="paused" if paused else "failed", error=str(exc))
            if not paused:
                raise
            run.log(str(exc))
            return 75


if __name__ == "__main__":
    sys.exit(main())
