"""Evaluate a frozen model or legacy baseline on an open S1 dataset."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp4.common.io import atomic_write_json
from cp4.common.paths import DATA
from cp4.common.runrec import RunRecord
from cp4.common.winpower import keep_awake
from cp4.eval.compare import category_metrics, cluster_key, cluster_unit, write_predictions
from cp4.eval.legacy import cached_matches, cached_tables, shared_scores
from cp4.eval.metrics import per_position, summarize
from cp4.features import assemble, extract, sampling
from cp4.features.runtime import ComputeWindow
from cp4.train import loop
from cp4.train.data import TensorDataset


def collect(directory, split, window, run, device, baseline=None):
    spec = assemble.settings_for()
    settings = extract.configuration(directory / "result.json")["spec"]["settings"] if directory else {}
    variant = settings.get("variant", "full")
    tensors = assemble.locate_tensors(spec, variant, split)
    suffix = f"_{settings['count']}" if settings.get("count") else ""
    dataset = TensorDataset(tensors, tensors.parent / f"norm_stats_S1{suffix}.json", device)
    model, temperature = loop.load_model(directory, device) if directory else (None, 1.0)
    name = directory.name if directory else baseline
    if baseline in {"v1_cached", "v1_det"}:
        tables = cached_tables(run)
        if split not in tables:
            raise ValueError(f"{baseline} does not have preserved predictions for {split}")
        positions = sampling.materialize(sampling.s1_indices(sampling.load_samples(), split))
        stored = cached_matches(positions, tables[split][baseline])
        return {"positions": len(dataset), "covered": len(stored), "hits": sum(row["hit"] for row in stored.values())}
    if baseline == "v1_shared":
        records = sampling.materialize(sampling.s1_indices(sampling.load_samples(), split))
        logits = shared_scores(records, dataset, 4, window, run)
        details = per_position(logits, dataset.arrays["legal_logp"], dataset.arrays["y_legal"], 1)
        metrics = summarize(details)
    else:
        metrics, details, _, logits = loop.assess(model, dataset, 512, window, temperature)
    scaled = logits / temperature
    probs = np.exp(scaled - logsumexp(scaled, axis=1, keepdims=True))
    path = DATA / "predictions" / name / f"{split}.parquet"
    rows = write_predictions(path, dataset, details, probs)
    run.artifact(path)
    return {**metrics, "clusters": len({cluster_key(row) for row in rows}), "cluster_unit": cluster_unit(split),
            "coverage": float(np.mean([row["in_candidates"] for row in rows])),
            "argmax_other": sum(row["argmax_other"] for row in rows), "categories": category_metrics(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", required=True, choices=sampling.S1)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    with RunRecord(Path(__file__), vars(args)) as run, keep_awake():
        window = ComputeWindow()
        base = args.model if args.model in {"dsc", "v1_cached", "v1_det", "v1_shared"} else None
        if not base and (Path(args.model).name != args.model or args.model in {".", ".."}):
            parser.error("--model must be an existing model identifier")
        model = None if base else loop.MODELS / args.model
        result = collect(model, args.split, window, run, args.device, baseline=base)
        path = run.path / "evaluation.json"
        atomic_write_json(path, {"model": args.model, "split": args.split, "scope": "inspected development", "results": result})
        run.artifact(path)
        summary = {key: val for key, val in result.items() if key != "categories"}
        run.log(str(summary))


if __name__ == "__main__":
    main()
