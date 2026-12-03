"""Durable, local operational settings for WP-15 workers."""

import math
from pathlib import Path

from cp4.common.io import atomic_write_json, exclusive_file_lock
from cp4.common.paths import DATA
from cp4.common.runrec import utc_now
from cp4.common.guard import HeavyWindowClosed, _read


DIRECTORY = DATA / "training_control"
MAX_WORKERS = 14
PROFILES = {
    "eco": {"cpu_workers": 2, "gpu_duty": 35, "position_rate": 1.0},
    "balanced": {"cpu_workers": 8, "gpu_duty": 70, "position_rate": None},
    "maximum": {"cpu_workers": MAX_WORKERS, "gpu_duty": 100, "position_rate": None},
}
DEFAULTS = {"intent": "run", "mode": "maximum", "revision": 0, "updated_utc": None, **PROFILES["maximum"]}
ACTIONS = {"start": "run", "resume": "run", "pause": "paused", "stop": "stopped"}


class RevisionConflict(ValueError):
    pass


class OperatorHold(HeavyWindowClosed):
    def __init__(self, intent):
        self.intent = intent
        super().__init__("Paused by the training dashboard" if intent == "paused" else "Safely stopped by the training dashboard")


class Settings:
    def __init__(self, directory=None):
        self.path = Path(directory or DIRECTORY) / "settings.json"

    def read(self):
        try:
            return _read(self.path)
        except FileNotFoundError:
            return DEFAULTS.copy()

    def update(self, request):
        revision = request.get("revision")
        if type(revision) is not int:
            raise ValueError("A valid settings revision is required")
        if "action" in request:
            if request["action"] not in ACTIONS or set(request) != {"revision", "action"}:
                raise ValueError("Unknown training command")
            changes = {"intent": ACTIONS[request["action"]]}
        else:
            mode = request.get("mode")
            if mode in PROFILES and set(request) == {"revision", "mode"}:
                changes = {"mode": mode, **PROFILES[mode]}
            elif mode == "custom" and set(request) == {"revision", "mode", "cpu_workers", "gpu_duty", "position_rate"}:
                cpu, gpu, speed = (request[key] for key in ("cpu_workers", "gpu_duty", "position_rate"))
                if (type(cpu) is not int or not 1 <= cpu <= MAX_WORKERS or type(gpu) is not int or not 5 <= gpu <= 100
                        or speed is not None and (type(speed) not in (int, float) or not math.isfinite(speed) or not .001 <= speed <= 10_000)):
                    raise ValueError("Use 1–14 CPU workers, 5–100% GPU duty and 0.001–10,000 positions/s")
                changes = {"mode": mode, "cpu_workers": cpu, "gpu_duty": gpu, "position_rate": speed}
            else:
                raise ValueError("Select a performance mode and valid resource settings")
        with exclusive_file_lock(self.path.with_suffix(".lock")):
            previous = self.read()
            if revision != previous["revision"]:
                raise RevisionConflict("The settings changed in another tab. Review the latest values and retry.")
            latest = {**previous, **changes, "revision": revision + 1, "updated_utc": utc_now().isoformat()}
            atomic_write_json(self.path, latest)
            return latest

    def check(self):
        intent = self.read()["intent"]
        if intent != "run":
            raise OperatorHold(intent)
