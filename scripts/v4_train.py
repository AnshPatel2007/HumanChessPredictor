"""Train a checkpointed population model on an open development sample."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp4.common.guard import HeavyWindowClosed
from cp4.common.hashing import sha256_file
from cp4.common.io import atomic_write_json
from cp4.common.paths import DATA
from cp4.common.runrec import RunRecord
from cp4.common.winpower import keep_awake
from cp4.eval.compare import write_predictions
from cp4.features import assemble, extract, schema
from cp4.features.runtime import ComputeWindow, Progress
from cp4.train import loop
from cp4.train.data import TensorDataset, prefix_norm


PILOT_MODELS = DATA / "models/pilot_engine_budget_v1"


def train_pilot(args, window, progress, run):
    prereg = extract.configuration(extract.PILOT)
    run.artifact(extract.PILOT, input=True)
    suffix = "_extended" if args.extended else ""
    train_group = "pilot_train" + suffix
    spec = assemble.settings_for(args.arm)
    train_dir = assemble.locate_tensors(spec, "full", train_group)
    norm = train_dir.parent / ("norm_stats_extended.json" if args.extended else "norm_stats_pilot.json")
    train = TensorDataset(train_dir, norm, args.device)
    tune = TensorDataset(train_dir.parent / ("pilot_tune" + suffix), norm, args.device)
    settings = {key: value for key, value in prereg["training"].items() if key != "seeds"}
    seeds = prereg["training"]["seeds"]
    if args.seed is not None:
        if args.seed not in seeds:
            raise ValueError("Pilot seed must be in the committed protocol")
        seeds = [args.seed]
    base = PILOT_MODELS / ("extended" if args.extended else "primary") / args.arm
    trained = []
    for seed in seeds:
        window.check(60)
        config = loop.Settings(seed=seed, **settings)
        directory, report = loop.fit(train, tune, norm, config, args.device, window, progress, run)
        trained.append((seed, directory, report))
    if args.fit_only:
        return
    groups = {group: TensorDataset(train_dir.parent / (group + suffix), norm, args.device)
              for group in ("pilot_compare", "pilot_transfer")}
    for seed, directory, report in trained:
        model, temperature = loop.load_model(directory, args.device)
        output = base / f"seed_{seed}"
        tally, hashes = {}, {}
        for name in ("pilot_compare", "pilot_transfer"):
            dataset = groups[name]
            metrics, details, _, _ = loop.assess(model, dataset, settings["batch_size"], window, temperature)
            table = output / f"{name}.parquet"
            rows = write_predictions(table, dataset, details)
            hashes[name] = sha256_file(table)
            run.artifact(table, digest=hashes[name])
            tally[name] = {**metrics, "event_clusters": len({row["event_key"] or row["game_id"] for row in rows}),
                           "coverage": sum(row["in_candidates"] for row in rows) / len(rows),
                           "argmax_other": sum(row["argmax_other"] for row in rows),
                           "failures": sum(row["failed"] for row in rows)}
        result = output / "result.json"
        atomic_write_json(result, {"model_id": report["model_id"], "model_sha256": report["weights_sha256"],
                                   "selected_epoch": report["selected"]["epoch"], "results": tally, "prediction_sha256": hashes,
                                   "config_sha256": run.value["input_sha256"]})
        run.artifact(result)
        run.log(f"Pilot arm {args.arm}, seed {seed}: frozen predictions written for both development groups")


def train_s1(args, window, progress, run):
    spec = assemble.settings_for()
    train_dir = assemble.locate_tensors(spec, args.variant, "POP-TRAIN")
    norm = (prefix_norm(train_dir.parent, args.count) if args.count else
            train_dir.parent / "norm_stats_S1.json")
    train = TensorDataset(train_dir, norm, args.device)
    val = TensorDataset(train_dir.parent / args.val, norm, args.device)
    settings = loop.Settings(args.family, args.seed, args.variant, count=args.count)
    directory, report = loop.fit(train, val, norm, settings, args.device, window, progress, run)
    run.log(f"Selected {directory.name}, epoch {report['selected']['epoch']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("noeng", "cheap", "medium", "deep"))
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--fit-only", action="store_true", help="Fit pilot seeds without opening comparison or transfer tensors")
    parser.add_argument("--family", choices=loop.BASE_LR)
    parser.add_argument("--variant", choices=schema.VARIANTS, default="full")
    parser.add_argument("--train", choices=("POP-TRAIN", "POP-TRAIN:1"), default="POP-TRAIN")
    parser.add_argument("--val", choices=("POP-VAL",), default="POP-VAL")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--count", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if not args.arm and (args.family is None or args.seed is None):
        parser.error("Population training requires --family and --seed")
    if args.arm and (args.family or args.count):
        parser.error("Pilot settings are fixed by the committed protocol")
    if args.fit_only and not args.arm:
        parser.error("--fit-only is for the controlled engine pilot")
    with RunRecord(Path(__file__), vars(args)) as run, keep_awake():
        progress = Progress(run, "Population model training")
        try:
            job = train_pilot if args.arm else train_s1
            job(args, ComputeWindow(), progress, run)
            progress.write(force=True, state="complete", total=progress.row["processed"], eta_s=0, positions_per_s=None)
        except BaseException as exc:
            paused = isinstance(exc, HeavyWindowClosed)
            progress.write(force=True, state="paused" if paused else "failed", error=str(exc), eta_s=None)
            if not paused:
                raise
            run.log(str(exc))
            return 75


if __name__ == "__main__":
    sys.exit(main())
