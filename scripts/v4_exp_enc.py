"""Refit the original V1 recipe and measure unlisted-move encodings on inspected data."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"

from v4_run_record import RunRecord, utc_stamp

import numpy as np

from cp4.common.hashing import sha256_file
from cp4.common.io import atomic_write_json, atomic_write_text, read_jsonl
from cp4.common.paths import DATA
from cp4.legacy.v1_ablation import VARIANTS, evaluate, fit, summarize
from cp4.legacy.v1_cache import load_features, load_games
from cp4.legacy.v1_model import load_frozen


def wcc_det(report_path, run):
    run.artifact(report_path, input=True)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report["exact_cached_hits"] or not report["deterministic"]["identical"]:
        raise ValueError("E-ENC requires an E0 report with verified deterministic repeats")
    deterministic = report["deterministic"]
    path = DATA / "baselines/v1_det_checkpoints" / deterministic["feature_cfg_hash"] / "repeat_01/wcc16"
    digest = hashlib.sha256()
    rows = []
    for game in sorted(path.glob("*.jsonl")):
        done = game.with_suffix(".done.json")
        record = json.loads(done.read_text(encoding="utf-8"))
        if record["sha256"] != sha256_file(game):
            raise ValueError(f"WCC deterministic checkpoint hash mismatch: {game.name}")
        digest.update(game.read_bytes())
        rows.extend(read_jsonl(game))
        run.artifact(game, input=True, digest=record["sha256"])
    if len(rows) != 446 or digest.hexdigest() != deterministic["trials"]["wcc16"][0]["raw"]:
        raise ValueError("WCC deterministic checkpoint group does not match E0")
    return rows


def publish(report, run):
    prefix = DATA / "reports" / f"E-ENC_{utc_stamp(run.start)}"
    json_path = prefix.with_suffix(".json")
    atomic_write_json(json_path, report)
    run.artifact(json_path)
    lines = ["# E-ENC unlisted-move encoding", "", f"Git commit `{run.value['git_commit']}`. All evaluation sets are inspected.",
             f"ENC-0 maximum coefficient error from frozen V1 is {report['enc0_max_weight_delta']:.3g}.",
             f"ENC-0 historical cache used {report['training_positions']:,} positions in {report['training_games']} games.",
             f"ENC-0 reproduced {report['enc0_legacy_hits']}/5334 RECENT hits.", ""]
    for split, variants in report["results"].items():
        lines += [f"## {split}", "", "| Encoding | Top-1 hits | Δ pp [95% CI] | Δ LL [95% CI] |", "|---|---|---|---|"]
        for variant, row in variants.items():
            top, ll = row["top1_delta"], row["ll_delta"]
            low, high = top["ci95"]
            ll_low, ll_high = ll["ci95"]
            lines.append(f"| {variant} | {row['hits']}/{row['n']} | {top['delta'] * 100:+.2f} "
                         f"[{low * 100:+.2f}, {high * 100:+.2f}] | {ll['delta']:+.4f} [{ll_low:+.4f}, {ll_high:+.4f}] |")
        lines.append("")
    lines.append("ENC-1 and ENC-2 use V1's cached fifth-move gap in V1's clipped units. WCC uses the matched deterministic features from E0.")
    md_path = prefix.with_suffix(".md")
    atomic_write_text(md_path, "\n".join(lines) + "\n")
    run.artifact(md_path)
    run.log(f"Report: {md_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e0-report", type=Path, required=True)
    args = parser.parse_args()
    with RunRecord(Path(__file__), {"e0_report": str(args.e0_report)}) as run:
        frozen, config = load_frozen(run)
        games = load_games(run, config)
        historical = load_features("historical", games.historical, config, run)
        recent = load_features("recent", games.recent, config, run)
        wcc = wcc_det(args.e0_report, run)
        theta0, iterations = fit(historical, None)
        weight_delta = float(np.max(np.abs(theta0 - frozen)))
        legacy_hits = int(evaluate(recent, theta0, None)[0].sum())
        report = {"enc0_max_weight_delta": weight_delta, "enc0_legacy_hits": legacy_hits,
                  "training_positions": len(historical), "training_games": len(games.historical),
                  "iterations": {"ENC-0": iterations}, "weights": {"ENC-0": theta0.tolist()}, "results": {}}
        run.log(f"ENC-0 maximum coefficient difference {weight_delta:.3g}; RECENT {legacy_hits}/5334")
        if weight_delta > 1e-6 or legacy_hits != 3430:
            publish(report, run)
            raise ValueError("ENC-0 sanity check failed. Alternate encodings remain unevaluated.")

        eval_sets = {
            "RECENT non-forced": [row for row in recent if len(row["moves"]) > 1],
            "RECENT non-forced excluding known Armageddon": [row for row in recent if len(row["moves"]) > 1
                                                             and row["game_id"] not in games.armageddon],
            "WCC Games 1–6 non-forced (V1-DET features)": [row for row in wcc if len(row["moves"]) > 1],
        }
        references = {name: evaluate(rows, theta0, None) for name, rows in eval_sets.items()}
        for variant, extra_cp in VARIANTS.items():
            if extra_cp is None:
                theta = theta0
            else:
                theta, iterations = fit(historical, extra_cp)
                report["iterations"][variant] = iterations
                report["weights"][variant] = theta.tolist()
            for name, rows in eval_sets.items():
                predictions = references[name] if extra_cp is None else evaluate(rows, theta, extra_cp)
                report["results"].setdefault(name, {})[variant] = summarize(rows, predictions, references[name])
            run.log(f"Completed {variant} ({report['iterations'][variant]} iterations)")
        publish(report, run)


if __name__ == "__main__":
    main()
