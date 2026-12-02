"""Create an immutable pre-game freeze for an available prediction pipeline."""

import argparse
from pathlib import Path

from v4_run_record import RunRecord

from cp4.legacy.v3_freeze import VERSION, freeze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(VERSION,))
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--late", action="store_true")
    args = parser.parse_args()
    with RunRecord(Path(__file__), vars(args)) as run:
        freeze(args.round, run, late=args.late)


if __name__ == "__main__":
    main()
