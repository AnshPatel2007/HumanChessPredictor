"""Public feed verification and local process and dashboard adapters."""

from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Thread
from urllib.parse import urlsplit

from chess_dashboard_v3 import HTML, build_state
from cp4.common import guard
from cp4.common.paths import ROOT
from cp4.common.runrec import utc_now, utc_stamp
from live_spectator import snapshot
from scripts.v4_fetch_round import USER_AGENT, read_round


PREDICTOR = "live_spectator_unified.py"
TRAINER = "v4_scale_population.py"
BROADCAST = "https://lichess.org/broadcast/fide-world-chess-championship-2026"
PGN = "https://lichess.org/api/broadcast/round/{}.pgn"


def get_public(session, url):
    response = session.get(url, headers={"User-Agent": USER_AGENT, "Cache-Control": "no-cache"},
                           timeout=(6, 12), allow_redirects=False)
    if response.status_code != 200:
        raise RuntimeError(f"Public source returned HTTP {response.status_code}: {url}")
    return response.content


def verify_broadcast(raw, day, start):
    """Match the live broadcast's published start to the committed official schedule."""
    html = raw.decode("utf-8")
    identities = []
    for match in re.finditer(r'"rounds"\s*:\s*\[', html):
        rows, _ = json.JSONDecoder().raw_decode(html, match.end() - 1)
        identities.extend(row for row in rows if isinstance(row, dict) and row.get("id") == day["round_id"])
    if len(identities) != 1:
        raise ValueError(f"The public schedule does not identify Game {day['round']} uniquely")
    row = identities[0]
    number = day["round"]
    if (row.get("name") != f"Game {number}" or row.get("startsAt") != int(start.timestamp() * 1000)
            or row.get("url") != f"{BROADCAST}/game-{number}/{day['round_id']}"):
        raise ValueError(f"The public broadcast schedule disagrees for Game {number}")
    return row


def verify_pgn(raw, day):
    number, round_id = day["round"], day["round_id"]
    identity = read_round(raw, number, round_id)
    game = snapshot(raw, number)
    white, black = ("gukesh", "sindarov") if number % 2 == 0 else ("sindarov", "gukesh")
    if (game is None or (identity["white"], identity["black"]) != (white, black)
            or any(game[k] != identity[k] for k in ("white", "black", "result"))
            or len(game["moves"]) != identity["plies"]):
        raise ValueError(f"Official board, player FIDE IDs or colours disagree for Game {number}")
    return game


@dataclass(frozen=True)
class Process:
    pid: int
    parent: int
    started: datetime
    script: str
    args: tuple


def inventory():
    command = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object {"
               " [pscustomobject]@{pid=$_.ProcessId; parent=$_.ParentProcessId;"
               " started=$_.CreationDate.ToUniversalTime().ToString('o'); command=$_.CommandLine}"
               " } | ConvertTo-Json -Compress")
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                            cwd=ROOT, capture_output=True, text=True, check=True, timeout=8,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    rows = json.loads(result.stdout or "[]")
    output = []
    interpreters = {Path(exe).with_name("python.exe").resolve() for exe in (sys.executable, sys._base_executable)}
    for row in rows if isinstance(rows, list) else [rows]:
        words = [part.strip('"') for part in re.findall(r'"[^"]*"|[^\s"]+', row["command"] or "")]
        if not words or Path(words[0]).resolve() not in interpreters:
            continue
        for i, word in enumerate(words[1:], 1):
            path = Path(word)
            expected = ROOT / ("scripts" if path.name.startswith("v4_") else "") / path.name
            if path.suffix == ".py" and (ROOT / path).resolve() == expected:
                output.append(Process(row["pid"], row["parent"], datetime.fromisoformat(row["started"]),
                                      path.name, tuple(words[i + 1:])))
                break
    return output


def roots(processes):
    pids = {row.pid for row in processes}
    return [row for row in processes if row.parent not in pids]


def launch(script, args, logs):
    timestamp = utc_stamp(utc_now())
    logs.mkdir(parents=True, exist_ok=True)
    path = ROOT / ("scripts" if script.startswith("v4_") else "") / script
    with (logs / f"{path.stem}_{timestamp}.log").open("xb") as log:
        python = Path(sys.executable).with_name("python.exe") if os.name == "nt" else sys.executable
        return subprocess.Popen([python, "-B", "-u", str(path), *args], cwd=ROOT, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)


def terminate(process):
    """Terminate only the exact, re-identified spectator process and its engine children."""
    if process not in inventory() or process.script != PREDICTOR or "--live" not in process.args:
        raise ValueError("The stale predictor process identity could not be revalidated")
    subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"], cwd=ROOT, check=True, timeout=15,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)


def serve_dashboard(port, state, live_root):
    banner = """
<p id="supervisor" class="panel" role="status"></p>
<script>
async function showSupervisor() {
  const element = document.getElementById('supervisor');
  try {
    const response = await fetch('/api/supervisor', {cache: 'no-store'});
    if (!response.ok) throw Error('Status unavailable');
    const status = await response.json();
    const game = status.round ? 'Game ' + status.round + ' · ' : '';
    element.textContent = game + status.phase + ' · ' + status.message + (status.v4 ? ' · V4 ' + status.v4 : '');
  } catch (error) { element.textContent = 'Supervisor status unavailable'; }
}
showSupervisor(); setInterval(showSupervisor, 5000);
</script>
"""
    html = HTML.replace('<div id="banner"', banner + '<div id="banner"').encode()

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") not in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}:
                return self.send(400, b"{}")
            path = urlsplit(self.path).path
            try:
                if path == "/":
                    return self.send(200, html, "text/html; charset=utf-8")
                if path == "/api/runs":
                    return self.send(200, b'["current"]')
                status = guard._read(state) if state.exists() else {"phase": "starting", "message": "Loading schedule"}
                if path == "/api/supervisor":
                    return self.send(200, json.dumps(status).encode())
                if self.path != "/api/state?run=current":
                    return self.send(404, b"{}")
                name = status.get("session")
                empty = {"config": {"round": status.get("round"), "mode": "live"},
                         "context_config": {}, "players": {}, "positions": [], "skipped": [], "received": 0,
                         "notices": [], "malformed_lines": [], "report": None, "live_clock": None}
                if name and re.fullmatch(r"live_[0-9TZ_]+", name):
                    value = build_state(live_root / name / "events.jsonl")
                    if (value["config"].get("round"), value["config"].get("round_id")) != (status["round"], status["round_id"]):
                        raise ValueError("Pinned dashboard session conflicts with the verified round")
                else:
                    value = empty
                return self.send(200, json.dumps(value, allow_nan=False).encode())
            except (OSError, ValueError, KeyError):
                return self.send(503, b'{"error":"Verified journal temporarily unavailable"}')

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    return server
