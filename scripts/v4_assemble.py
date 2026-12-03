"""Build the causal repertoire and populate versioned feature tensors."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp4.common.guard import HeavyWindowClosed
from cp4.common.runrec import RunRecord
from cp4.common.winpower import keep_awake
from cp4.features import assemble, repertoire, sampling, schema
from cp4.features.runtime import ComputeWindow, Progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("noeng", "cheap", "medium", "deep"))
    parser.add_argument("--cfg", help="Required source feature SHA-256, when supplied")
    parser.add_argument("--variant", choices=schema.VARIANTS, default="full")
    parser.add_argument("--split", action="append", help="Select a group. Repeat to assemble several groups together.")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--index-only", action="store_true")
    args = parser.parse_args()
    with RunRecord(Path(__file__), vars(args)) as run, keep_awake():
        progress = Progress(run, "Repertoire index" if args.index_only else "Tensor assembly")
        try:
            window = ComputeWindow()
            if args.index_only:
                repertoire.build(window, run)
            else:
                from cp4.common.hashing import sha256_obj

                if args.cfg and sha256_obj(assemble.settings_for(args.arm)) != args.cfg:
                    parser.error("--cfg does not match the current feature recipe")
                samples = sampling.load_samples()
                selected = (sampling.pilot_indices(samples, extended=args.extended) if args.arm else
                            {split: sampling.s1_indices(samples, split) for split in sampling.S1})
                if args.split:
                    if set(args.split) - selected.keys():
                        parser.error("A requested group is outside the selected pilot or S1 plan")
                    selected = {name: selected[name] for name in args.split}
                assemble.assemble_groups(selected, args.arm, args.variant, "_extended" if args.extended else "",
                                         window, progress, run)
            progress.write(force=True, state="complete", eta_s=0, positions_per_s=None)
        except BaseException as exc:
            paused = isinstance(exc, HeavyWindowClosed)
            progress.write(force=True, state="paused" if paused else "failed", error=str(exc))
            if not paused:
                raise
            run.log(str(exc))
            return 75


if __name__ == "__main__":
    sys.exit(main())
