"""Verify and build the v4 broadcast dataset from the licensed monthly archives."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from v4_run_record import RunRecord

from cp4.common import guard
from cp4.data.sources import MANIFEST, inventory


def stage(args, run):
    from cp4.data.ingest import checkpoint_paths, extraction_digest, stage_month

    if args.workers > 1:
        guard.require_heavy_window(override_window=args.override_window)
    run.artifact(MANIFEST, input=True)
    sources = json.loads(MANIFEST.read_text(encoding="utf-8"))["archives"]
    selected = sources if args.month is None else [s for s in sources if s["month"] == args.month]
    if not selected:
        raise ValueError(f"Archive month is unavailable: {args.month}")
    recipe = extraction_digest()
    job = partial(stage_month, recipe=recipe, resume=args.resume)

    def save(archives, records):
        for source, record in zip(archives, records, strict=True):
            data, done = checkpoint_paths(source, recipe)
            run.artifact(data, digest=record["output_sha256"])
            run.artifact(done)
            run.log(f"{record['month']}: {record['read']:,} PGNs, {record['rows']:,} retained, "
                    f"{record['invalid']:,} invalid in {record['seconds']:.1f} s")

    if args.workers == 1:
        save(selected, map(job, selected))
    else:
        from datetime import timedelta
        from cp4.common.runrec import utc_now

        deadline = None if args.override_window else guard.stop_deadline()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for start in range(0, len(selected), args.workers):
                if deadline is not None and utc_now() + timedelta(minutes=2) >= deadline:
                    raise guard.HeavyWindowClosed("Approaching the game-day stop deadline. Monthly checkpoints retained.")
                batch = selected[start:start + args.workers]
                save(batch, pool.map(job, batch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="all", choices=("all", "sources", "stage", "finalize"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--month")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--override-window")
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("use between one and four ingest workers")
    if args.month and args.command != "stage":
        parser.error("--month applies only to the stage command")
    with RunRecord(Path(__file__), vars(args)) as run:
        from cp4.data.ledger import ANCHOR

        if args.command in {"sources", "all"} and ANCHOR.exists():
            raise FileExistsError("A split manifest is already frozen. Use its verified sources.")
        if args.command in {"sources", "all"}:
            inventory(run)
        if args.command in {"stage", "all"}:
            stage(args, run)
        if args.command in {"finalize", "all"}:
            import pyarrow as arrow
            from cp4.data.dataset import finalize

            arrow.set_cpu_count(1)
            arrow.set_io_thread_count(1)
            finalize(run)


if __name__ == "__main__":
    main()
