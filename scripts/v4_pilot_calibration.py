"""Test phase-specific temperature scaling for an open pilot arm under T4."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp4.common.hashing import sha256_file
from cp4.common.io import atomic_write_json
from cp4.common.paths import DATA
from cp4.common.runrec import RunRecord, utc_stamp
from cp4.common.seed import set_all
from cp4.common.winpower import keep_awake
from cp4.eval.metrics import nll, per_position, ranked, summarize
from cp4.features import assemble, extract
from cp4.features.runtime import ComputeWindow
from cp4.train import loop
from cp4.train.data import TensorDataset


PHASES = ("K-OPEN", "K-MID", "K-LATE")
MIN_SUPPORT = 100
SHRINKAGE = 100


def masks(dataset):
    return {label: np.array([label in row["categories"] for row in dataset.metadata]) for label in PHASES}


def fit_phases(logits, targets, phase_masks, pooled):
    temperatures = {}
    for label, mask in phase_masks.items():
        size = int(mask.sum())
        if size < MIN_SUPPORT:
            temperatures[label] = pooled
            continue

        def loss(temp):
            return nll(logits[mask], targets[mask], temp).sum() + SHRINKAGE * (np.log(temp / pooled) ** 2)

        solution = minimize_scalar(loss, bounds=(.5, 3), method="bounded")
        if not solution.success:
            raise RuntimeError(f"Phase temperature fitting did not converge for {label}")
        temperatures[label] = min((.5, float(solution.x), 3), key=loss)
    return temperatures


def evaluate(model, dataset, pooled, phases, window, batch_size):
    logits = loop.predict(model, dataset, batch_size, window)
    prior, targets = dataset.arrays["legal_logp"], dataset.arrays["y_legal"]
    temp = np.full((len(dataset), 1), pooled)
    for label, mask in masks(dataset).items():
        temp[mask] = phases[label]
    if not np.array_equal(ranked(logits, prior), ranked(logits / temp, prior)):
        raise ValueError("Phase calibration altered the final legal ranking")
    return {"pooled": summarize(per_position(logits, prior, targets, pooled)),
            "phase": summarize(per_position(logits, prior, targets, temp))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("noeng", "cheap", "medium", "deep"), required=True)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    phase = "extended" if args.extended else "primary"
    suffix = "_extended" if args.extended else ""
    with RunRecord(Path(__file__), vars(args)) as run, keep_awake():
        import torch

        window = ComputeWindow()
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        set_all(20261202)
        run.artifact(extract.PILOT, input=True)
        batch_size = extract.configuration(extract.PILOT)["training"]["batch_size"]
        spec = assemble.settings_for(args.arm)
        base = assemble.locate_tensors(spec, "full", "pilot_tune" + suffix).parent
        norm = base / ("norm_stats_extended.json" if args.extended else "norm_stats_pilot.json")
        names = ("pilot_tune", "pilot_compare", "pilot_transfer")
        sets = {name: TensorDataset(base / (name + suffix), norm, "cuda") for name in names}
        measured = []
        for seed in (0, 1, 2):
            artifact = DATA / f"models/pilot_engine_budget_v1/{phase}/{args.arm}/seed_{seed}/result.json"
            selected = extract.configuration(artifact)
            run.artifact(artifact, input=True)
            model, pooled = loop.load_model(loop.MODELS / selected["model_id"], "cuda")
            tune = sets["pilot_tune"]
            logits = loop.predict(model, tune, batch_size, window)
            temps = fit_phases(logits, tune.arrays["y_legal"], masks(tune), pooled)
            compared = {name: evaluate(model, sets[name], pooled, temps, window, batch_size) for name in names[1:]}
            measured.append({"seed": seed, "model": selected["model_id"], "weights_sha256": selected["model_sha256"],
                             "pooled_temperature": pooled, "phase_temperatures": temps, "evaluation": compared})
        path = DATA / "reports" / f"T4_pilot_{args.arm}_{phase}_{utc_stamp(run.start)}.json"
        atomic_write_json(path, {"scope": "exploratory open development", "fit": "pilot_tune",
                                 "minimum_positions": MIN_SUPPORT, "penalty": SHRINKAGE,
                                 "norm_sha256": sha256_file(norm), "per_seed": measured})
        run.artifact(path)
        for name in names[1:]:
            summary = {method: {key: float(np.mean([record["evaluation"][name][method][key] for record in measured]))
                                for key in ("top1", "log_loss", "ece")} for method in ("pooled", "phase")}
            run.log(f"T4 {args.arm} {name} {summary}")
        run.log(f"Phase temperatures preserved the full legal ranking. Report {path.name}.")


if __name__ == "__main__":
    main()
