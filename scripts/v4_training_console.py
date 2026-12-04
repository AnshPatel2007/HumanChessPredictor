"""Serve the local WP-15 training controls and live telemetry."""

import argparse
import ctypes
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
from threading import Lock
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp4.common import guard
from cp4.common.paths import DATA, ROOT
from scripts import v4_scale_population as scaling
from scripts.v4_training_dashboard import Hardware
from scripts.v4_training_settings import PROFILES, RevisionConflict, Settings


ASSETS = ROOT / "cp4/dashboard_control"
STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}


def document(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def tail(path, size=32_768):
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - size))
            offset = stream.tell()
            lines = stream.read(size).decode("utf-8", errors="replace").splitlines()
        return lines[1:] if offset else lines
    except OSError:
        return []


def alive(pid):
    if type(pid) is not int or pid < 1:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong))
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    process = kernel.OpenProcess(0x1000, False, pid)
    if not process:
        return False
    try:
        code = ctypes.c_ulong()
        return bool(kernel.GetExitCodeProcess(process, ctypes.byref(code))) and code.value == 259
    finally:
        kernel.CloseHandle(process)


class Telemetry(Hardware):
    def __init__(self):
        super().__init__()
        self.temperature = None
        self.checked = -float("inf")

    def snapshot(self):
        data = super().snapshot()
        if os.name == "nt" and monotonic() - self.checked > 60:
            self.checked = monotonic()
            try:
                command = ("Get-CimInstance -Namespace root/LibreHardwareMonitor -ClassName Sensor "
                           "-Filter \"SensorType='Temperature' AND (Name='CPU Package' OR Name='Core (Tctl/Tdie)')\" "
                           "-ErrorAction Stop | Select-Object -First 1 -ExpandProperty Value")
                result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                                        capture_output=True, text=True, timeout=2, creationflags=subprocess.CREATE_NO_WINDOW)
                value = float(result.stdout.strip())
                self.temperature = round(value, 1) if 0 <= value <= 130 else None
            except (OSError, ValueError, subprocess.SubprocessError):
                self.temperature = None
        return {**data, "cpu_c": self.temperature}


class Console:
    def __init__(self, data=DATA, *, settings=None, hardware=None, health=alive):
        self.data = Path(data)
        self.settings = settings or Settings()
        self.hardware = hardware or Telemetry()
        self.alive = health
        self.lock = Lock()
        self.started = None
        self.cached_model = None
        self.cached_evaluations = None

    def runs(self):
        base = self.data / "runs/v4_scale_population"
        rows = []
        for path in sorted(base.glob("*/run.json"), reverse=True)[:40]:
            metadata, status = document(path), document(path.with_name("status.json"))
            if metadata and status:
                rows.append((path.parent, metadata, status))
        return rows

    @staticmethod
    def file_time(path):
        try:
            return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
        except OSError:
            return None

    @staticmethod
    def newest(paths):
        available = []
        for path in paths:
            try:
                available.append((path.stat().st_mtime_ns, path))
            except OSError:
                continue
        return [path for _, path in sorted(available, reverse=True)]

    def model_history(self, worker):
        # Progress retains previous fields across stages. A stale model_id is not
        # proof that fitting is active during feature extraction.
        task = worker[2] if worker else {}
        fitting = task.get("stage") == "Population model training" and task.get("state") == "running"
        key = task.get("model_id") if fitting else None
        model_root = self.data / "models/population"
        if isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9-]+", key):
            directory = model_root / key
            report_path = directory / "result.json"
            report = document(report_path)
            path = report_path if report else directory / "managed_metrics.json"
            record = report or document(path)
            return {"model": key, "source": "Completed model" if report else "Current fitting model",
                    "rows": record.get("history", []), "updated": self.file_time(path),
                    "selected": record.get("selected"), "split": "POP-VAL (WP-15 tuning)",
                    "training_positions": report.get("training_positions"), "fitting": fitting}
        stamp = monotonic()
        if self.cached_model and stamp - self.cached_model[0] < 10:
            return self.cached_model[1]
        paths = self.newest(model_root.glob("*/result.json"))
        value = {"model": None, "source": None, "rows": [], "fitting": False}
        for path in paths:
            result = document(path)
            if not result.get("history"):
                continue
            value = {"model": result.get("model_id", path.parent.name), "source": "Last completed individual model",
                     "rows": result["history"], "updated": self.file_time(path), "selected": result.get("selected"),
                     "training_positions": result.get("training_positions"), "fitting": False}
            break
        self.cached_model = stamp, value
        return value

    def evaluations(self):
        # Read only small JSON reports, never model weights or prediction parquet.
        # Keep completed study metrics distinct from single-model epoch histories.
        stamp = monotonic()
        if self.cached_evaluations and stamp - self.cached_evaluations[0] < 10:
            return self.cached_evaluations[1]
        s1 = self.newest((self.data / "reports").glob("S1_*.json"))
        studies = self.newest((self.data / "wp15").glob("*/stage_*/studies/*/result.json"))
        stages = self.newest((self.data / "wp15").glob("*/stage_*/report.json"))
        paths = self.newest([*s1[:12], *studies[:20], *stages[:12]])
        history = []
        player_reports = []
        for path in paths:
            report = document(path)
            if not report:
                continue
            updated = self.file_time(path)
            source = path.relative_to(self.data).as_posix()
            if path.name.startswith("S1_") and isinstance(report.get("ensembles"), dict):
                entry = {"label": "S1 · " + str(report.get("winning_family", "ensemble")),
                         "type": "S1 development", "source": source, "updated": updated,
                         "positions": None, "gate": report.get("gate"), "splits": report["ensembles"],
                         "means": report.get("results", {}), "players": report.get("per_player", {})}
                if any(entry["players"].values()):
                    player_reports.append(entry)
            else:
                stage = path.name == "report.json"
                study = report.get("leader", {}) if stage else report
                scores = study.get("scores", {})
                if not scores:
                    continue
                entry = {"label": study.get("identity", {}).get("label", path.parent.name),
                         "type": "WP-15 stage leader" if stage else "WP-15 experimental study",
                         "source": source, "updated": updated, "positions": study.get("positions"),
                         "gate": report.get("gate") if stage else None,
                         "splits": {k: v.get("ensemble", {}) for k, v in scores.items()},
                         "means": {k: v.get("mean", {}) for k, v in scores.items()}, "players": {}}
            if entry["splits"]:
                history.append(entry)
        # Always retain the latest valid S1 player report even after many WP-15 studies.
        recent = history[:24]
        latest_s1 = next((entry for entry in history if entry["type"] == "S1 development"), None)
        if latest_s1 and latest_s1 not in recent:
            recent.append(latest_s1)
        value = {"history": recent, "latest_players": player_reports[0] if player_reports else None}
        self.cached_evaluations = stamp, value
        return value

    def milestones(self, plans):
        campaign = self.data / "wp15"
        output = []
        for count in plans:
            directory = next(campaign.glob(f"*/stage_{count:06}"), None)
            report = document(directory / "report.json") if directory else {}
            output.append({"positions": count, "gate": report.get("gate"), "admitted": bool(directory)})
        return output

    def status(self):
        rows = self.runs()
        current = [(path, meta, status) for path, meta, status in rows if self.alive(status.get("pid"))]
        worker = next((row for row in current if row[1]["config"].get("mode") == "worker"), None)
        queue = next((row for row in current if row[1]["config"].get("mode") == "queue"), None)
        last_worker = next((row for row in rows if row[1]["config"].get("mode") == "worker"), None)
        settings = self.settings.read()
        intent = settings["intent"]
        holding = intent != "run"
        coordinator_state = queue[2].get("state") if queue else None
        dispatching = coordinator_state == "dispatched"
        selected = worker or (last_worker if holding or dispatching else queue) or queue or (rows[0] if rows else None)
        task = selected[2].copy() if selected else {}
        pending = None
        if holding:
            if worker or dispatching:
                task["state"] = "pausing" if intent == "paused" else "stopping"
                pending = "checkpoint"
                if worker and not worker[2].get("control_supported"):
                    pending = "handoff"
            else:
                saved = task.get("checkpointed")
                if saved is not None:
                    task["processed"] = saved
                task.update(state=intent, pid=None, positions_per_s=None, eta_s=None, pacing_wait=False, error=None)
        elif worker and worker[2].get("control_supported") and worker[2].get("control_intent") in {"paused", "stopped"}:
            task["state"], pending = "resuming", "dispatch"
        elif worker and settings["revision"] and worker[2].get("control_revision") != settings["revision"]:
            pending = "apply" if worker[2].get("control_supported") else "handoff"
        elif not worker and (dispatching or coordinator_state in {"paused", "stopped"}):
            task.update(state="starting", pid=None, positions_per_s=None, eta_s=None, error=None)
            pending = "dispatch"
        terminal = next((row[2]["state"] for row in rows if row[1]["config"].get("mode") == "queue"
                         and row[2].get("state") in {"complete", "gate review"}), None)
        stage = self.milestones((50_000, 100_000, 200_000))
        number = next((item["positions"] for item in stage if item["admitted"] and not item["gate"]), None)
        dataset = re.fullmatch(r"WP15-classical-(\d+)", task.get("dataset") or "")
        if dataset and number is not None and task.get("total") and "extraction" in task.get("stage", ""):
            task["cohort"] = {"total": number, "processed": min(number, int(dataset[1]) + task["processed"])}
        logs = tail(selected[0] / "run.log")[-125:] if selected else []
        errors = [{"stage": item[2].get("stage"), "message": item[2]["error"]} for item in rows[:8]
                  if item[2].get("error") and item[2].get("state") == "failed"]
        blocked = scaling.unfinished_game()
        deadline = guard.stop_deadline()
        return {"task": task, "worker_active": bool(worker), "queue_active": bool(queue), "pending": pending,
                "terminal": terminal, "stage": stage, "settings": settings, "profiles": PROFILES, "errors": errors,
                "applied_mode": worker[2].get("applied_mode") if worker else None,
                "automatic_dispatch": bool(queue), "blackout_round": blocked["round"] if blocked else None,
                "deadline": deadline.isoformat() if deadline else None, "data_time": datetime.now(timezone.utc).isoformat(),
                "hardware": self.hardware.snapshot(), "metrics": self.model_history(worker), "evaluations": self.evaluations(), "logs": logs}

    def update(self, request):
        with self.lock:
            if request.get("action") not in {"start", "resume"}:
                return self.settings.update(request)
            rows = self.runs()
            queues = [row for row in rows if row[1]["config"].get("mode") == "queue"]
            if queues and queues[0][2].get("state") in {"complete", "gate review"}:
                raise RevisionConflict("This campaign reached a terminal research gate. The saved results remain available.")
            result = self.settings.update(request)
            if any(self.alive(row[2].get("pid")) for row in queues):
                return result
            if self.started is not None and self.started.poll() is None:
                return result
            config, _, campaign, _ = scaling.preflight()
            scaling.pinned_campaign(campaign)
            scaling.disk_floor(config, extra=512 * 2**20)
            directory = self.settings.path.parent
            directory.mkdir(parents=True, exist_ok=True)
            python = Path(sys.executable).with_name("python.exe") if os.name == "nt" else sys.executable
            with (directory / "launcher.log").open("ab") as log:
                self.started = subprocess.Popen([python, "-B", "-u", str(ROOT / "scripts/v4_scale_population.py")],
                                                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            return result


def serve(port, console):
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, status, body, kind="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'; form-action 'self'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def hosts(self):
            return {f"{name}:{self.server.server_port}" for name in ("localhost", "127.0.0.1")}

        def do_GET(self):
            if self.headers.get("Host") not in self.hosts():
                return self.respond(400, {"error": "Use the localhost console address."})
            try:
                if self.path == "/favicon.ico":
                    return self.respond(204, b"")
                if self.path == "/api/status":
                    return self.respond(200, {**console.status(), "control_token": token})
                if self.path in STATIC:
                    name, kind = STATIC[self.path]
                    return self.respond(200, (ASSETS / name).read_bytes(), kind)
                return self.respond(404, {"error": "Page unavailable."})
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                return self.respond(503, {"error": str(error)})

        def do_POST(self):
            if self.path != "/api/control":
                return self.respond(404, {"error": "Unknown control endpoint."})
            host = self.headers.get("Host")
            supplied = self.headers.get("X-Training-Control", "")
            valid = (host in self.hosts() and self.headers.get("Origin") == f"http://{host}"
                     and secrets.compare_digest(supplied.encode("utf-8"), token.encode("ascii")))
            if not valid:
                return self.respond(403, {"error": "Use the local training console for controls."})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 2048 or self.headers.get_content_type() != "application/json":
                    raise ValueError("A small JSON settings request is required.")
                request = json.loads(self.rfile.read(size))
                if not isinstance(request, dict):
                    raise ValueError("A settings object is required.")
                return self.respond(200, console.update(request))
            except RevisionConflict as error:
                return self.respond(409, {"error": str(error)})
            except (ValueError, TypeError) as error:
                return self.respond(400, {"error": str(error)})
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                return self.respond(503, {"error": str(error)})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8768)
    args = parser.parse_args()
    with serve(args.port, Console()) as server:
        if sys.stdout is not None:
            print(f"Training Control · http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
