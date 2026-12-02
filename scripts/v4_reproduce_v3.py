"""Reproduce inspected v3 baselines and optionally extract V1-DET twice."""

import argparse
import math
from pathlib import Path

from v4_run_record import RunRecord, utc_stamp

import pyarrow as pa

from cp4.common.hashing import sha256_obj
from cp4.common.io import atomic_write_json, atomic_write_parquet, atomic_write_text
from cp4.common.paths import DATA
from cp4.eval.bootstrap import paired_mean_delta
from cp4.legacy.v1_cache import (PREDICTION_SCHEMA, archived_wcc, counts, load_features, load_games,
                                 prediction_rows, subset)
from cp4.legacy.v1_model import WEIGHTS_SHA256, load_frozen


CACHED_MODELS = ("sf50k_cached", "dsc_fp32", "v1_cached")
DET_MODELS = ("sf50k_det", "dsc_fp32_det", "v1_det")
EXPECTED_RECENT = dict(zip(CACHED_MODELS, (2978, 3277, 3430), strict=True))


def summaries(rows):
    result = {}
    for name, selected in (("legacy", rows), ("nonforced", subset(rows, include_armageddon=True)),
                           ("known_classical_nonforced", subset(rows))):
        result[name] = counts(selected)
        logps = [row["logp_played"] for row in selected if row.get("logp_played") is not None]
        result[name]["ll"] = -math.fsum(logps) / len(logps) if len(logps) == len(selected) and logps else None
    return result


def save_table(run, split, name, rows):
    path = DATA / "baselines" / f"{name}_{split}.parquet"
    atomic_write_parquet(path, pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA), compression="zstd")
    run.artifact(path)


def paired(cached, deterministic):
    lookup = {row["pos_id"]: row for row in deterministic}
    if len(lookup) != len(deterministic) or set(lookup) != {row["pos_id"] for row in cached}:
        raise ValueError("Cached and deterministic position IDs differ")
    rows = subset(cached, include_armageddon=True)
    delta, clusters = [], []
    for row in rows:
        other = lookup[row["pos_id"]]
        if (other["played_uci"], other["forced"]) != (row["played_uci"], row["forced"]):
            raise ValueError("Deterministic position label or forced flag differs from cache")
        delta.append(int(other["hit"]) - int(row["hit"]))
        clusters.append(row["game_id"])
    return paired_mean_delta(delta, clusters)


def write_report(run, report):
    prefix = DATA / "reports" / f"E0_{utc_stamp(run.start)}"
    json_path = prefix.with_suffix(".json")
    report["predictions_sha256"] = run.value["output_sha256"].copy()
    atomic_write_json(json_path, report)
    run.artifact(json_path)
    lines = ["# E0 legacy baseline integrity", "", f"Git commit `{run.value['git_commit']}`.",
             "RECENT and WCC Games 1–6 are inspected benchmarks.", "",
             "| Model and source | Legacy RECENT hits | Non-forced RECENT hits | Non-forced, known Armageddon excluded |",
             "|---|---|---|---|"]
    for name, result in report["recent"].items():
        values = [f"{x['hits']:,}/{x['n']:,} ({x['games']} games)" for x in result.values()]
        lines.append(f"| {name} | {' | '.join(values)} |")
    wcc = report["wcc16"]["v1_cached"]
    lines.extend(["", f"WCC V1 stored predictions yielded {wcc['legacy']['hits']}/{wcc['legacy']['n']} "
                  f"and {wcc['nonforced']['hits']}/{wcc['nonforced']['n']} after forced exclusions.",
                  "The WCC backtest persisted V1 top-five probabilities and played-move rank and probability. "
                  "Its DSC and Stockfish results survive as aggregates. Full archived WCC policies are unavailable.",
                  f"The RECENT cache identifies {report['recent_armageddon_games']} known Armageddon games. "
                  "WP-08 will verify the corrected format denominator."])
    if report["deterministic"]:
        lines += ["", "| V1-DET split | Non-forced hits | Paired Δ vs V1-CACHED, pp (95% game-cluster CI) |",
                  "|---|---|---|"]
        for split, result in report["deterministic"]["splits"].items():
            metric, comparison = result["v1_det"]["nonforced"], result["comparison"]
            delta = comparison["delta"] * 100
            low, high = [x * 100 for x in comparison["ci95"]]
            lines.append(f"| {split} | {metric['hits']}/{metric['n']} | {delta:+.2f} [{low:+.2f}, {high:+.2f}] |")
        lines.append(f"\nDeterminism check across independent extractions: {report['deterministic']['identical']}.")
    else:
        lines.append("\nV1-DET repeat verification is pending.")
    lines.append(f"\nExact cached-hit reproduction: {report['exact_cached_hits']}.")
    md_path = prefix.with_suffix(".md")
    atomic_write_text(md_path, "\n".join(lines) + "\n")
    run.artifact(md_path)
    run.log(f"Report: {md_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-det", action="store_true")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--override-window")
    args = parser.parse_args()
    if args.repeat < 1 or not 1 <= args.workers <= 8:
        parser.error("require a positive repeat count and between one and eight workers")
    with RunRecord(Path(__file__), vars(args)) as run:
        theta, config = load_frozen(run)
        games = load_games(run, config)
        recent = load_features("recent", games.recent, config, run)
        cached_cfg = sha256_obj({"model": WEIGHTS_SHA256, "config": config,
                                "engine_settings": {"threads": 4, "hash_mb": 256, "multipv": 5, "persistent": True}})
        cached = prediction_rows(recent, theta, cached_cfg, games.armageddon, model_ids=CACHED_MODELS)
        wcc, wcc_aggregates = archived_wcc(games.wcc16, cached_cfg, run)
        for name, rows in cached.items():
            save_table(run, "recent", name, rows)
        save_table(run, "wcc16", "v1_cached", wcc)

        cached_summaries = {name: summaries(rows) for name, rows in cached.items()}
        exact = (all(result["legacy"]["n"] == 5334 and result["legacy"]["hits"] == EXPECTED_RECENT[name]
                     for name, result in cached_summaries.items()) and len(wcc) == 446 and sum(row["hit"] for row in wcc) == 279)
        report = {"recent": cached_summaries, "recent_armageddon_games": len(games.armageddon),
                  "wcc16": {"v1_cached": summaries(wcc), "legacy_report_aggregates": wcc_aggregates},
                  "cached_cfg_hash": cached_cfg, "exact_cached_hits": exact, "deterministic": None}
        run.log(f"Exact-cache hits: RECENT {[(name, x['legacy']['hits']) for name, x in cached_summaries.items()]} "
                f"and WCC V1 {sum(row['hit'] for row in wcc)}/{len(wcc)}")
        if not exact:
            write_report(run, report)
            raise ValueError("Legacy cache did not reproduce the expected hit counts")

        if args.v1_det:
            from cp4.legacy.v1_det import extract

            trials, stats = {"recent": [], "wcc16": []}, {}
            reference = {"recent": cached["v1_cached"], "wcc16": wcc}
            for trial, split, cfg_hash, hashes, features in extract(
                config, {"recent": games.recent, "wcc16": games.wcc16}, run, workers=args.workers,
                repeat=args.repeat, resume=args.resume, override_window=args.override_window,
            ):
                tables = prediction_rows(features, theta, cfg_hash, games.armageddon, model_ids=DET_MODELS)
                pred_hash = sha256_obj({name: [row["top1"] for row in rows] for name, rows in tables.items()})
                trials[split].append({"repeat": trial, **hashes, "top1": pred_hash})
                if trial == 1:
                    for name, rows in tables.items():
                        save_table(run, split, name, rows)
                    stats[split] = {name: summaries(rows) for name, rows in tables.items()}
                    stats[split]["comparison"] = paired(reference[split], tables["v1_det"])
            identical = args.repeat >= 2 and all(
                len({(x["canonical"], x["top1"]) for x in hashes}) == 1 for hashes in trials.values()
            )
            report["deterministic"] = {"identical": identical, "trials": trials, "splits": stats,
                                       "feature_cfg_hash": cfg_hash}
        write_report(run, report)
        if args.v1_det and args.repeat >= 2 and not report["deterministic"]["identical"]:
            raise ValueError("Independent deterministic repeats disagreed. Checkpoints retained.")


if __name__ == "__main__":
    main()
