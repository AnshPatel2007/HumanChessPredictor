"""Evaluate the preregistered engine-budget pilot from paired development predictions."""

import argparse
from datetime import datetime
from pathlib import Path
import re
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp4.common.hashing import sha256_file
from cp4.common.io import atomic_write_json, atomic_write_text
from cp4.common.paths import CONFIGS, DATA, ROOT
from cp4.common.runrec import RunRecord, utc_stamp
from cp4.eval.bootstrap import paired_mean_delta
from cp4.eval.compare import cluster_key
from cp4.eval.metrics import fit_padded_temperature, per_position, summarize as policy_metrics
from cp4.features import assemble, extract


GROUPS = ("pilot_compare", "pilot_transfer")
PILOT_RUNS = DATA / "models/pilot_engine_budget_v1"


def verify_paired_tensors(prereg, phase):
    suffix = "_extended" if phase == "extended" else ""
    for group in ("pilot_train", "pilot_tune", *GROUPS):
        baseline, expected_ids = None, None
        for arm in prereg["arms"]:
            spec = assemble.settings_for(arm)
            directory = assemble.locate_tensors(spec, "full", group + suffix)
            arrays, meta = assemble.open_tensors(directory)
            aligned = {name: arrays[name] for name in ("legal_logp", "legal_cand", "y_legal")}
            position_ids = [row["pos_id"] for row in meta]
            if baseline is None:
                baseline, expected_ids = aligned, position_ids
            elif position_ids != expected_ids or any(not np.array_equal(arrays, baseline[name]) for name, arrays in aligned.items()):
                raise ValueError(f"The engine arms used different positions, legal priors or candidates in {group}")


def extraction_times(phase):
    folders = sorted((DATA / "runs/v4_extract_features").glob("[0-9]*"), reverse=True)
    for folder in folders:
        if not (folder / "feature_summary.json").is_file():
            continue
        config = extract.configuration(folder / "run.json")["config"]
        if (config["plan"] != "pilot" or bool(config["extended"]) != (phase == "extended")
                or config["determinism_check"] or config["arms"]):
            continue
        durations = {}
        previous = None
        log = (folder / "run.log").read_text(encoding="utf-8")
        for line in log.splitlines():
            match = re.match(r"(\S+) (noeng|cheap|medium|deep)/pilot_\S+: coverage .*failures (\d+)/(\d+)", line)
            if match:
                stamp, arm, failures, n = match.groups()
                end = datetime.fromisoformat(stamp)
                if previous is not None and arm != "noeng":
                    stage = durations.setdefault(arm, {"seconds": 0.0, "positions": 0, "failures": 0})
                    stage["seconds"] += (end - previous).total_seconds()
                    stage["positions"] += int(n)
                    stage["failures"] += int(failures)
                previous = end
        return {"run": folder.name, "includes_cached_work": phase == "extended" or bool(re.search(r"\b[1-9]\d* resumed", log)),
                "arms": durations}
    return None


def reference_dsc(phase):
    suffix = "_extended" if phase == "extended" else ""
    spec = assemble.settings_for("noeng")
    tune, _ = assemble.open_tensors(assemble.locate_tensors(spec, "full", "pilot_tune" + suffix))
    temperature = fit_padded_temperature(tune["legal_logp"].astype(np.float64), tune["y_legal"])
    report = {}
    for name in GROUPS:
        arrays, metadata = assemble.open_tensors(assemble.locate_tensors(spec, "full", name + suffix))
        prior = arrays["legal_logp"]
        stats = per_position(prior, prior, arrays["y_legal"], temperature)
        report[name] = {**policy_metrics(stats), "temperature": temperature,
                        "event_clusters": len({row["event_key"] or row["game_id"] for row in metadata})}
    return report


def paired(a, b, *, target=None, phase_label=None, unit="event"):
    def fingerprints(rows):
        return [(row["pos_id"], row["played"], row["game_id"], row["event_key"]) for row in rows]

    fingerprint = fingerprints(a[0])
    if any(fingerprints(rows) != fingerprint for rows in (*a, *b)):
        raise ValueError("The pilot arms differ in evaluation positions, labels or order")
    if any(row["legal_moves"] != original["legal_moves"] for series in (*a, *b)
           for row, original in zip(series, a[0], strict=True)):
        raise ValueError("A pilot arm has a different legal-move universe")
    if target is not None or phase_label is not None:
        include = [i for i, row in enumerate(a[0]) if (target is None or row["target"] == target)
                   and (phase_label is None or phase_label in row["categories"])]
        a = [[series[i] for i in include] for series in a]
        b = [[series[i] for i in include] for series in b]
        if not include:
            return None
    hits = lambda series: np.asarray([[row["hit"] for row in rows] for rows in series], dtype=np.int64)
    deltas = hits(a) - hits(b)
    diff = paired_mean_delta(deltas.sum(axis=0), [cluster_key(row, unit) for row in a[0]], trials=len(deltas))
    return {**diff, "cluster_unit": unit, "seed_deltas": deltas.mean(axis=1).tolist(),
            "seed_sd": float(deltas.mean(axis=1).std(ddof=1))}


def summarize(seeds):
    result = {key: float(np.mean([row[key] for row in seeds])) for key in ("top1", "log_loss", "ece", "top3", "top5")}
    return result | {key: seeds[0][key] for key in ("n", "event_clusters", "coverage", "failures")}


def measurements(prereg, phase, run):
    samples, results, provenance = {}, {}, {}
    for arm in prereg["arms"]:
        samples[arm] = {group: [] for group in GROUPS}
        results[arm] = {group: [] for group in GROUPS}
        provenance[arm] = []
        for seed in prereg["training"]["seeds"]:
            path = PILOT_RUNS / phase / arm / f"seed_{seed}"
            result = extract.configuration(path / "result.json")
            run.artifact(path / "result.json", input=True)
            provenance[arm].append({"seed": seed, "model_id": result["model_id"], "model_sha256": result["model_sha256"],
                                    "selected_epoch": result["selected_epoch"], "predictions_sha256": result["prediction_sha256"]})
            for group in GROUPS:
                artifact = path / f"{group}.parquet"
                if sha256_file(artifact) != result["prediction_sha256"][group]:
                    raise ValueError(f"Pilot prediction digest changed at {artifact}")
                samples[arm][group].append(pq.read_table(artifact).to_pylist())
                results[arm][group].append(result["results"][group])
    means = {arm: {group: summarize(seeds) for group, seeds in groups.items()} for arm, groups in results.items()}
    return samples, means, provenance


def decisions(samples, results, prereg, phase):
    comparisons = {}
    for label in prereg["comparisons"]:
        a, b = label.split("-")
        dev = paired(samples[a]["pilot_compare"], samples[b]["pilot_compare"])
        transfer = paired(samples[a]["pilot_transfer"], samples[b]["pilot_transfer"])
        top, base = results[a]["pilot_compare"], results[b]["pilot_compare"]
        ll_gap = top["log_loss"] - base["log_loss"]
        practical = max(.003, dev["seed_sd"])
        accuracy_signal = dev["delta"] >= practical and dev["ci95"][0] > 0 and transfer["ci95"][1] >= 0
        calibration_passes = ll_gap <= .005 and top["ece"] <= .02
        passes = accuracy_signal and calibration_passes
        comparisons[label] = {"population": dev, "target": transfer, "practical_margin": practical,
                              "ll_gap": ll_gap, "passes": passes, "t4_review": accuracy_signal and not calibration_passes,
                              "target_game_cluster": paired(samples[a]["pilot_transfer"], samples[b]["pilot_transfer"], unit="game"),
                              "target_by_player": {name: paired(samples[a]["pilot_transfer"], samples[b]["pilot_transfer"],
                                                                target=name, unit="game") for name in ("gukesh", "sindarov")},
                              "descriptive_population_by_phase": {
                                  phase: paired(samples[a]["pilot_compare"], samples[b]["pilot_compare"], phase_label=phase)
                                  for phase in ("K-OPEN", "K-MID", "K-LATE")}}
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
    if phase == "extended" and any(row["t4_review"] for row in relevant):
        status = "calibration_review"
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
    parser.add_argument("--publish-wp15", action="store_true", help="Record the corrected WP-15 decision separately from S1")
    args = parser.parse_args()
    if args.publish_wp15 and (args.publish or not args.extended):
        parser.error("--publish-wp15 requires --extended and preserves the S1 choice")
    phase = "extended" if args.extended else "primary"
    with RunRecord(Path(__file__), vars(args)) as run:
        prereg = extract.configuration(extract.PILOT)
        run.artifact(extract.PILOT, input=True)
        verify_paired_tensors(prereg, phase)
        samples, results, provenance = measurements(prereg, phase, run)
        comparisons, choice = decisions(samples, results, prereg, phase)
        timing = extraction_times(phase)
        dsc = reference_dsc(phase)
        path = DATA / "reports" / f"E3_engine_pilot_{phase}_{utc_stamp(run.start)}.json"
        atomic_write_json(path, {"phase": phase, "scope": "inspected development", "results": results,
                                 "identical_positions_candidates_and_dsc": True, "extraction_timing": timing, "DSC": dsc,
                                 "models": provenance,
                                 "paired": comparisons, "decision": choice})
        lines = ["# Engine budget pilot", "", f"{phase.capitalize()} stage. Inspected development results.", "",
                 "| Arm | Split | Positions | Events | Top-1 | Calibrated log loss | ECE | Coverage |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for group, m in dsc.items():
            lines.append(f"| DSC | {group} | {m['n']:,} | {m['event_clusters']} | {m['top1']:.2%} | "
                         f"{m['log_loss']:.4f} | {m['ece']:.4f} | — |")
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
        if timing and timing["arms"]:
            lines += ["", "Engine extraction wall time in the completed pilot invocation, including verified cache reuse when present.",
                      "", "| Arm | Positions | Minutes | Positions/s |", "| --- | ---: | ---: | ---: |"]
            for arm, result in timing["arms"].items():
                elapsed = result["seconds"]
                lines.append(f"| {arm} | {result['positions']:,} | {elapsed / 60:.1f} | {result['positions'] / max(elapsed, .001):.2f} |")
        lines += ["", f"Pilot decision **{choice['status']}**. Current engine candidate **{choice['candidate']}**."]
        atomic_write_text(path.with_suffix(".md"), "\n".join(lines) + "\n")
        run.artifact(path)
        run.artifact(path.with_suffix(".md"))
        if choice["status"] == "selected" and (args.publish or args.publish_wp15):
            selected = CONFIGS / "engine_wp15.json" if args.publish_wp15 else extract.S1_CONFIG
            if selected.exists():
                raise FileExistsError("An S1 engine recipe has already been recorded")
            candidate = choice["candidate"]
            atomic_write_json(selected, {"arm": candidate, "recipe": prereg["arms"][candidate],
                                                  "pilot_report": str(path.relative_to(ROOT)),
                                                  "pilot_report_sha256": sha256_file(path), "decision": choice})
            run.artifact(selected)
        run.log(f"Pilot {phase} decision: {choice}. Report {path.name}")


if __name__ == "__main__":
    main()
