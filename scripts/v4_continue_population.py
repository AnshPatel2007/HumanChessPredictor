"""Continue the approved engine pilot and S1, retaining checkpoints at the game-day stop."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp4.common.guard import HeavyWindowClosed
from cp4.common.paths import CONFIGS, DATA, ROOT
from cp4.common.runrec import RunRecord
from cp4.features.runtime import ComputeWindow


ARMS = ("noeng", "cheap", "medium", "deep")
SELECTED = CONFIGS / "engine_s1.json"


def child(run, name, *args):
    ComputeWindow().check(65)
    argv = [sys.executable, "-B", f"scripts/{name}.py", *args]
    run.log(f"Running {' '.join(argv[2:])}")
    result = subprocess.run(argv, cwd=ROOT)
    if result.returncode == 75:
        raise HeavyWindowClosed(f"{name} checkpointed for the game-day stop")
    result.check_returncode()


def wait_for_extraction(identifier, run):
    if Path(identifier).name != identifier or not identifier[0].isdigit():
        raise ValueError("Use the run directory name from data/v4/runs/v4_extract_features")
    path = DATA / "runs/v4_extract_features" / identifier
    if not (path / "run.json").exists():
        raise FileNotFoundError(f"Existing feature run {identifier} does not exist")
    run.log(f"Waiting for the existing checkpointed feature run {identifier}")
    while not (path / "feature_summary.json").exists():
        ComputeWindow().check(65)
        record = json.loads((path / "run.json").read_text(encoding="utf-8"))
        if record["status"] != "running":
            run.log(f"Existing extraction ended with status {record['status']}. Resuming verified shards.")
            return False
        sleep(30)
    return True


def pilot(run, workers, *, extended, existing=None):
    phase = ("--extended",) if extended else ()
    if existing is None or not wait_for_extraction(existing, run):
        child(run, "v4_extract_features", "--plan", "pilot", "--resume", "--workers", str(workers), *phase)
    for arm in ARMS:
        child(run, "v4_assemble", "--arm", arm, *phase)
        child(run, "v4_train", "--arm", arm, *phase)
    child(run, "v4_engine_pilot_report", "--publish", *phase)


def commit_selected(run):
    name = "configs/v4/engine_s1.json"
    committed = subprocess.run(["git", "show", f"HEAD:{name}"], cwd=ROOT, capture_output=True, check=False)
    if committed.returncode == 0:
        if json.loads(committed.stdout) != json.loads(SELECTED.read_text(encoding="utf-8")):
            raise ValueError("The committed S1 budget differs from the working configuration")
        return
    subprocess.run(["git", "add", "--", name], check=True, cwd=ROOT)
    subprocess.run(["git", "commit", "--only", "-m", "Freeze the S1 engine budget selected on development data", "--", name],
                   check=True, cwd=ROOT)
    run.artifact(SELECTED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-feature-run")
    parser.add_argument("--workers", type=int, choices=range(1, 15), default=14, metavar="1..14")
    parser.add_argument("--through", choices=("pilot", "G1"), default="G1")
    args = parser.parse_args()
    with RunRecord(Path(__file__), vars(args)) as run:
        try:
            if not SELECTED.exists():
                pilot(run, args.workers, extended=False, existing=args.existing_feature_run)
            if not SELECTED.exists():
                pilot(run, args.workers, extended=True)
            if not SELECTED.exists():
                run.log("The extended pilot requires T4 calibration review before production feature extraction.")
                return 3
            commit_selected(run)
            if args.through == "pilot":
                return
            flags = ("--plan", "S1", "--resume", "--workers", str(args.workers))
            child(run, "v4_extract_features", *flags, "--determinism-check", "--n", "1000")
            child(run, "v4_extract_features", *flags)
            child(run, "v4_assemble")
            for variant in ("noeng", "shallow", "deep", "gated"):
                for split in ("POP-TRAIN", "POP-VAL"):
                    child(run, "v4_assemble", "--variant", variant, "--split", split)
            child(run, "v4_s1")
        except HeavyWindowClosed as exc:
            run.log(str(exc))
            return 75


if __name__ == "__main__":
    sys.exit(main())
