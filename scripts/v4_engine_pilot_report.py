"""Evaluate the preregistered engine-budget pilot from paired development predictions."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp4.common.hashing import sha256_file
from cp4.common.io import atomic_write_json, atomic_write_text
from cp4.common.paths import DATA, ROOT
from cp4.common.runrec import RunRecord, utc_stamp
from cp4.eval.bootstrap import paired_mean_delta
from cp4.features import extract


GROUPS = ("pilot_compare", "pilot_transfer")
PILOT_RUNS = DATA / "models/pilot_engine_budget_v1"


def paired(a, b, *, target=None):
    def fingerprints(rows):
        return [(row["pos_id"], row["played"], row["game_id"], row["event_key"]) for row in rows]

    fingerprint = fingerprints(a[0])
    if any(fingerprints(rows) != fingerprint for rows in (*a, *b)):
        raise ValueError("The pilot arms differ in evaluation positions, labels or order")
    if any(row["legal_moves"] != original["legal_moves"] for series in (*a, *b)
           for row, original in zip(series, a[0], strict=True)):
        raise ValueError("A pilot arm has a different legal-move universe")
    if target is not None:
        a = [[row for row in series if row["target"] == target] for series in a]
        b = [[row for row in series if row["target"] == target] for series in b]
    hits = lambda series: np.asarray([[row["hit"] for row in rows] for rows in series], dtype=np.float64)
    deltas = hits(a) - hits(b)
    diff = paired_mean_delta(deltas.mean(axis=0), [row["event_key"] or row["game_id"] for row in a[0]])
    return {**diff, "seed_deltas": deltas.mean(axis=1).tolist(), "seed_sd": float(deltas.mean(axis=1).std(ddof=1))}


def summarize(seeds):
    result = {key: float(np.mean([row[key] for row in seeds])) for key in ("top1", "log_loss", "ece", "top3", "top5")}
    return result | {key: seeds[0][key] for key in ("n", "event_clusters", "coverage", "failures")}


def measurements(prereg, phase, run):
    samples, results = {}, {}
    for arm in prereg["arms"]:
        samples[arm] = {group: [] for group in GROUPS}
        results[arm] = {group: [] for group in GROUPS}
        for seed in prereg["training"]["seeds"]:
            path = PILOT_RUNS / phase / arm / f"seed_{seed}"
            result = extract.configuration(path / "result.json")
            run.artifact(path / "result.json", input=True)
            for group in GROUPS:
                artifact = path / f"{group}.parquet"
                if sha256_file(artifact) != result["prediction_sha256"][group]:
                    raise ValueError(f"Pilot prediction digest changed at {artifact}")
                samples[arm][group].append(pq.read_table(artifact).to_pylist())
                results[arm][group].append(result["results"][group])
    return samples, {arm: {group: summarize(seeds) for group, seeds in groups.items()} for arm, groups in results.items()}


def decisions(samples, results, prereg, phase):
    comparisons = {}
    for label in prereg["comparisons"]:
        a, b = label.split("-")
        dev = paired(samples[a]["pilot_compare"], samples[b]["pilot_compare"])
        transfer = paired(samples[a]["pilot_transfer"], samples[b]["pilot_transfer"])
        top, base = results[a]["pilot_compare"], results[b]["pilot_compare"]
        ll_gap = top["log_loss"] - base["log_loss"]
        practical = max(.003, dev["seed_sd"])
        passes = (dev["delta"] >= practical and dev["ci95"][0] > 0 and ll_gap <= .005
                  and top["ece"] <= .02 and transfer["ci95"][1] >= 0)
        comparisons[label] = {"population": dev, "target": transfer, "practical_margin": practical,
                              "ll_gap": ll_gap, "passes": passes,
                              "target_by_player": {name: paired(samples[a]["pilot_transfer"], samples[b]["pilot_transfer"],
                                                                target=name) for name in ("gukesh", "sindarov")}}
    engine = "cheap"
    for arm in ("medium", "deep"):
        if comparisons[f"{arm}-{engine}"]["passes"]:
            engine = arm
    ordered = ("cheap", "medium", "deep")
    relevant = [comparison for name, comparison in comparisons.items()
                if name.split("-")[1] == engine and name.split("-")[0] in ordered[ordered.index(engine) + 1:]]
    uncertain = any(row["population"]["ci95"][1] >= row["practical_margin"] and not row["passes"] for row in relevant)
    target_signal = any(row["target"]["ci95"][0] > 0 and row["population"]["ci95"][1] > 0 for row in relevant)
    status = "extend" if phase == "primary" and (uncertain or target_signal) else "selected"
    if status == "selected" and engine == "cheap" and phase == "extended":
        # Apply the approved T2 tie-break if a budget offers a genuine calibrated log-loss gain.
        for arm in ("medium", "deep"):
            value = comparisons[f"{arm}-{engine}"]
            epsilon = max(.0015, value["population"]["seed_sd"])
            if (abs(value["population"]["delta"]) < epsilon and value["ll_gap"] <= -.003
                    and value["target"]["ci95"][1] >= 0):
                engine = arm
    return comparisons, {"status": status, "candidate": engine,
                         "further_pilot_signal": uncertain or target_signal}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--publish", action="store_true", help="Write the S1 recipe once the pilot permits selection")
    args = parser.parse_args()
    phase = "extended" if args.extended else "primary"
    with RunRecord(Path(__file__), vars(args)) as run:
        prereg = extract.configuration(extract.PILOT)
        run.artifact(extract.PILOT, input=True)
        samples, results = measurements(prereg, phase, run)
        comparisons, choice = decisions(samples, results, prereg, phase)
        path = DATA / "reports" / f"E3_engine_pilot_{phase}_{utc_stamp(run.start)}.json"
        atomic_write_json(path, {"phase": phase, "scope": "inspected development", "results": results,
                                 "paired": comparisons, "decision": choice})
        lines = ["# Engine budget pilot", "", f"{phase.capitalize()} stage. Inspected development results.", "",
                 "| Arm | Split | Positions | Events | Top-1 | Calibrated log loss | ECE | Coverage |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for arm, groups in results.items():
            for group, m in groups.items():
                lines.append(f"| {arm} | {group} | {m['n']:,} | {m['event_clusters']} | {m['top1']:.2%} | "
                             f"{m['log_loss']:.4f} | {m['ece']:.4f} | {m['coverage']:.2%} |")
        lines += ["", "| Contrast | Population delta (95% CI), pp | Target delta (95% CI), pp | Clears threshold |",
                  "| --- | ---: | ---: | --- |"]
        for label, value in comparisons.items():
            widths = [f"{100 * value[g]['delta']:+.2f} ({100 * value[g]['ci95'][0]:+.2f}, "
                      f"{100 * value[g]['ci95'][1]:+.2f})" for g in ("population", "target")]
            lines.append(f"| {label} | {' | '.join(widths)} | {value['passes']} |")
        lines += ["", f"Pilot decision **{choice['status']}**. Current engine candidate **{choice['candidate']}**."]
        atomic_write_text(path.with_suffix(".md"), "\n".join(lines) + "\n")
        run.artifact(path)
        run.artifact(path.with_suffix(".md"))
        if choice["status"] == "selected" and args.publish:
            if extract.S1_CONFIG.exists():
                raise FileExistsError("An S1 engine recipe has already been recorded")
            candidate = choice["candidate"]
            atomic_write_json(extract.S1_CONFIG, {"arm": candidate, "recipe": prereg["arms"][candidate],
                                                  "pilot_report": str(path.relative_to(ROOT)),
                                                  "pilot_report_sha256": sha256_file(path), "decision": choice})
            run.artifact(extract.S1_CONFIG)
        run.log(f"Pilot {phase} decision: {choice}. Report {path.name}")


if __name__ == "__main__":
    main()
