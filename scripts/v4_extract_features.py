"""Prepare the immutable position index and extract verified feature shards."""

import argparse
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp4.common.guard import HeavyWindowClosed
from cp4.common.runrec import RunRecord
from cp4.common.winpower import keep_awake
from cp4.features import sampling
from cp4.features.runtime import ComputeWindow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", choices=("sample", "pilot", "S1"), default="S1")
    parser.add_argument("--split", choices=sampling.S1)
    parser.add_argument("--block", type=int, default=1)
    parser.add_argument("--workers", type=int, default=14, choices=range(1, 15), metavar="1..14")
    parser.add_argument("--arms", nargs="+", choices=("noeng", "cheap", "medium", "deep"))
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--determinism-check", action="store_true")
    parser.add_argument("--policies-only", action="store_true", help="Cache the budget-independent DSC stage of S1")
    parser.add_argument("--n", type=int, default=1000)
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    if args.policies_only and (args.plan != "S1" or args.determinism_check):
        parser.error("--policies-only is for the open S1 policy workload")

    with RunRecord(Path(__file__), vars(args)) as run:
        try:
            with keep_awake():
                window = ComputeWindow()
                if args.plan == "sample":
                    samples = sampling.freeze_samples(run, window.check)
                    run.log(f"Verified immutable position index with {sum(map(len, samples.values())):,} rows")
                    return
                from cp4.features.extract import run_plan

                run_plan(args, window, run)
        except HeavyWindowClosed as exc:
            run.log(str(exc))
            return 75


if __name__ == "__main__":
    sys.exit(main())
