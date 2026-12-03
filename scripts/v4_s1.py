"""Run the S1 comparison grid after the chosen search recipe and tensors are frozen."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp4.common.guard import HeavyWindowClosed
from cp4.common.runrec import RunRecord
from cp4.common.winpower import keep_awake
from cp4.eval.s1 import run_s1
from cp4.features.runtime import ComputeWindow, Progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    with RunRecord(Path(__file__), vars(args)) as run, keep_awake():
        progress = Progress(run, "S1 population experiments")
        try:
            run_s1(ComputeWindow(), progress, run, args.device)
            progress.write(force=True, state="complete", eta_s=0, positions_per_s=None)
        except BaseException as exc:
            paused = isinstance(exc, HeavyWindowClosed)
            progress.write(force=True, state="paused" if paused else "failed", error=str(exc), eta_s=None)
            if not paused:
                raise
            run.log(str(exc))
            return 75


if __name__ == "__main__":
    sys.exit(main())
