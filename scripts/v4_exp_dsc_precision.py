"""Run E2 on 10,000 frozen development positions in FP32, BF16 and FP16."""

import argparse
from functools import lru_cache
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp4.common.guard import HeavyWindowClosed
from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.io import atomic_write_json, atomic_write_text
from cp4.common.paths import DATA
from cp4.common.runrec import RunRecord, utc_stamp
from cp4.common.winpower import keep_awake
from cp4.features.dsc_batch import DscBatch, model_files
from cp4.features.extract import DSC_CONFIG, configuration, policies, policy_spec
from cp4.features.runtime import ComputeWindow, Progress
from cp4.features.sampling import SAMPLE_PIN, load_samples, materialize


def agreement(actual, reference):
    hits, error, count = 0, 0.0, 0
    for row, ref in zip(actual, reference, strict=True):
        if row["pos_id"] != ref["pos_id"] or row["moves"] != ref["moves"]:
            raise ValueError("Precision changed the position or its legal moves")
        ordered = sorted(range(len(ref["moves"])), key=lambda i: (-ref["logp"][i], ref["moves"][i]))
        top = min(range(len(row["moves"])), key=lambda i: (-row["logp"][i], row["moves"][i]))
        hits += top == ordered[0]
        for index in ordered[:12]:
            error += abs(row["logp"][index] - ref["logp"][index])
            count += 1
    return {"top1_same": hits, "positions": len(reference), "top1_agreement": hits / len(reference),
            "mean_abs_logp_delta_top12": error / count}


def measure(run, window, progress, *, publish):
    import torch

    run.artifact(SAMPLE_PIN, input=True)
    for path in model_files():
        run.artifact(path, input=True)
    samples = load_samples()
    selected = {"POP-VAL": materialize(samples["POP-VAL"][:7500]), "TGT-VAL": materialize(samples["TGT-VAL"][:2500])}
    if sum(map(len, selected.values())) != 10_000:
        raise ValueError("E2 requires all 10,000 planned development positions")
    batch = configuration(DSC_CONFIG)["batch_size"]
    model = lru_cache(maxsize=1)(DscBatch)
    model()
    result, reference = {}, None
    for precision in ("fp32", "bf16", "fp16"):
        torch.cuda.reset_peak_memory_stats()
        start = monotonic()
        outputs = {}
        for split, rows in selected.items():
            progress.write(force=True, stage=f"E2 precision · {precision.upper()}", dataset=split,
                           total=len(rows), processed=0, checkpointed=0, positions_per_s=None, eta_s=None)
            outputs[split] = policies(rows, f"E2_{split}", policy_spec(precision, batch), model, window, progress, run)
        elapsed = monotonic() - start
        if reference is None:
            reference = outputs
        stats = agreement([row for rows in outputs.values() for row in rows],
                          [row for rows in reference.values() for row in rows])
        stats.update(elapsed_s=elapsed, policy_artifact_sha256=sha256_obj(outputs),
                     peak_vram_bytes=torch.cuda.max_memory_allocated(),
                     by_split={name: agreement(rows, reference[name]) for name, rows in outputs.items()})
        stats["passes_e2"] = stats["top1_agreement"] >= .995 and stats["mean_abs_logp_delta_top12"] <= .01
        result[precision] = stats
        run.log(f"{precision}: {stats['top1_same']:,}/10,000 unchanged Top-1, "
                f"mean |delta logp| {stats['mean_abs_logp_delta_top12']:.6f}")
    choice = "bf16" if result["bf16"]["passes_e2"] and result["bf16"]["peak_vram_bytes"] <= 3_000_000_000 else "fp32"
    report = DATA / "reports" / f"E2_dsc_precision_{utc_stamp(run.start)}.json"
    atomic_write_json(report, {"split_sizes": {k: len(v) for k, v in selected.items()}, "batch_size": batch,
                               "precision": choice, "comparison": result, "probability_floor": 1e-8})
    lines = ["# E2 DSC precision", "", "Development positions from POP-VAL (7,500) and TGT-VAL (2,500).",
             "Agreement uses the same legal probabilities stored for training.", "",
             "| Precision | Same Top-1 | Mean absolute top-12 log-probability drift | Passes |",
             "| --- | ---: | ---: | --- |"]
    for precision, stats in result.items():
        lines.append(f"| {precision} | {stats['top1_same']:,}/10,000 | "
                     f"{stats['mean_abs_logp_delta_top12']:.6f} | {stats['passes_e2']} |")
    lines += ["", f"Selected **{choice.upper()}** under WP-11. FP16 is measured for comparison."]
    atomic_write_text(report.with_suffix(".md"), "\n".join(lines) + "\n")
    run.artifact(report)
    run.artifact(report.with_suffix(".md"))
    if publish:
        config = {**configuration(DSC_CONFIG), "precision": choice, "status": "E2_validated",
                  "e2_report": report.name, "e2_report_sha256": sha256_file(report)}
        atomic_write_json(DSC_CONFIG, config)
        run.artifact(DSC_CONFIG)
    progress.write(force=True, state="complete", eta_s=0, positions_per_s=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Publish the measured choice to configs/v4/dsc.json")
    args = parser.parse_args()
    with RunRecord(Path(__file__), vars(args)) as run:
        with keep_awake():
            progress = Progress(run, "E2 precision")
            try:
                measure(run, ComputeWindow(), progress, publish=args.publish)
            except BaseException as exc:
                paused = isinstance(exc, HeavyWindowClosed)
                progress.write(force=True, state="paused" if paused else "failed", error=str(exc))
                if not paused:
                    raise
                run.log(str(exc))
                return 75


if __name__ == "__main__":
    sys.exit(main())
