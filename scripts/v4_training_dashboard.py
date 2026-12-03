"""Serve read-only v4 run status on the local loopback interface."""

import argparse
import csv
import ctypes
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp4.common import guard
from cp4.common.paths import DATA, ROOT


ASSETS = ROOT / "cp4/dashboard"
RUNS = DATA / "runs"
STATUS_FIELDS = ("stage", "state", "dataset", "total", "processed", "checkpointed", "positions_per_s", "eta_s",
                 "updated_utc", "elapsed_s", "epoch", "epochs", "family", "seed", "metrics", "error")


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (key, ctypes.c_uint64) for key in ("physical", "available", "page", "page_available", "virtual",
                                         "virtual_available", "virtual_extended")]


class Hardware:
    def __init__(self):
        self.lock = Lock()
        self.updated = -60.0
        self.data = {}
        self.cpu_previous = None
        self.kernel = ctypes.WinDLL("kernel32") if os.name == "nt" else None

    def windows(self):
        memory = MemoryStatus()
        memory.length = ctypes.sizeof(memory)
        data = {}
        if self.kernel.GlobalMemoryStatusEx(ctypes.byref(memory)):
            data.update(ram_pct=memory.load, ram_used_mib=(memory.physical - memory.available) // 2**20,
                        ram_total_mib=memory.physical // 2**20)
        idle, kernel, user = (ctypes.c_uint64() for _ in range(3))
        if self.kernel.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            counts = idle.value, kernel.value + user.value
            if self.cpu_previous:
                d_idle, d_total = (new - old for new, old in zip(counts, self.cpu_previous))
                if d_total > 0:
                    data["cpu_pct"] = round(max(0, min(100, 100 * (1 - d_idle / d_total))), 1)
            self.cpu_previous = counts
        return data

    @staticmethod
    def gpu():
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                                     "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            name, usage, used, total, temperature = next(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
            numeric = {key: int(value) for key, value in zip(("gpu_pct", "vram_used_mib", "vram_total_mib", "gpu_c"),
                                                            (usage, used, total, temperature)) if value.isdecimal()}
            return {"gpu_name": name, **numeric}
        except (OSError, subprocess.TimeoutExpired, ValueError, StopIteration):
            return {}

    def snapshot(self):
        with self.lock:
            if monotonic() - self.updated >= 15:
                system = self.windows() if self.kernel else {}
                self.data = {**system, **self.gpu()}
                self.updated = monotonic()
            return self.data.copy()


def running_status(root):
    history = []
    now = datetime.now(timezone.utc)
    for path in root.glob("v4_*/[0-9]*/status.json"):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            stamp = datetime.fromisoformat(value["updated_utc"])
        except (OSError, ValueError, TypeError, KeyError):
            continue
        row = {key: value[key] for key in STATUS_FIELDS if key in value}
        if row.get("state") == "running" and (now - stamp).total_seconds() > 180:
            row.update(state="stale", positions_per_s=None, eta_s=None)
        history.append((stamp, row))
    history.sort(key=lambda item: (item[1].get("state") == "running", item[0]), reverse=True)
    return [row for _, row in history[:6]]


class Dashboard(BaseHTTPRequestHandler):
    server_version = "ChessPredictor/4"
    assets = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
              "/style.css": ("style.css", "text/css; charset=utf-8")}
    hardware = Hardware()

    def log_message(self, *_):
        pass

    def _response(self, *, include_body):
        if self.headers.get("Host") not in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}:
            self.send_error(400)
            return
        if self.path == "/api/status":
            deadline = guard.stop_deadline()
            content = json.dumps({"runs": running_status(RUNS), "hardware": self.hardware.snapshot(),
                                  "blackout": guard.in_blackout(), "stop_deadline": deadline.isoformat() if deadline else None},
                                 allow_nan=False).encode()
            content_type = "application/json"
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        elif self.path in self.assets:
            name, content_type = self.assets[self.path]
            content = (ASSETS / name).read_bytes()
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'")
        self.end_headers()
        if include_body:
            self.wfile.write(content)

    def do_GET(self):
        self._response(include_body=True)

    def do_HEAD(self):
        self._response(include_body=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Dashboard) as server:
        print(f"Local training dashboard http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
