"""Deadline checks and small status files for the localhost dashboard."""

from datetime import timedelta
import os
from time import monotonic

from cp4.common import guard
from cp4.common.io import atomic_write_json
from cp4.common.runrec import utc_now


class ComputeWindow:
    def __init__(self):
        guard.require_heavy_window()
        self.deadline = guard.stop_deadline()
        self.check()

    def check(self, reserve_s=0):
        if self.deadline is not None and utc_now() + timedelta(seconds=reserve_s) >= self.deadline:
            raise guard.HeavyWindowClosed("Approaching the game-day stop deadline. Verified checkpoints are retained.")


class Progress:
    def __init__(self, run, stage, *, total=None):
        self.path = run.path / "status.json"
        self.updated = 0.0
        self.start = monotonic()
        self.row = {"stage": stage, "state": "running", "pid": os.getpid(), "total": total,
                    "processed": 0, "checkpointed": 0, "positions_per_s": None, "eta_s": None}
        self.write(force=True)

    def write(self, *, force=False, **changes):
        self.row.update(changes)
        now = monotonic()
        if force or now - self.updated >= 2:
            self.row.update(updated_utc=utc_now().isoformat(), elapsed_s=now - self.start)
            try:
                atomic_write_json(self.path, self.row)
            except OSError:
                # Telemetry can retry on the next tick if a Windows reader holds the file open.
                return
            self.updated = now
