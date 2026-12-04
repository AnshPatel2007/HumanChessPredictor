"""Run the ChessPredictor analysis workspace on the local laptop."""

import argparse
import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

from cp4.common.hashing import sha256_bytes
from cp4.common.paths import ROOT
from scripts.v4_studio_data import LiveGames, export_study, import_study, json_file, position, replay, take_move, view
from scripts.v4_studio_engine import Analyzer, Busy


ASSETS = ROOT / "cp4/analysis_studio"
STATIC = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/championship.jpg": ("championship.jpg", "image/jpeg"),
          "/pieces.svg": ("pieces.svg", "image/svg+xml"),
          "/maple.jpg": ("maple.jpg", "image/jpeg"),
          "/app.js": ("app.js", "text/javascript"), "/board.js": ("board.js", "text/javascript"),
          "/position-state.js": ("position-state.js", "text/javascript"),
          "/scorecard.js": ("scorecard.js", "text/javascript"), "/players.js": ("players.js", "text/javascript")}


def variation(payload):
    board = replay(payload["root"], payload["moves"])
    line = payload["line"]
    if not isinstance(line, list) or not 1 <= len(line) <= 16:
        raise ValueError("Choose up to 16 legal continuation moves.")
    return {"positions": [view(board, move=take_move(board, move)) for move in line]}


def parse_notation(payload):
    notation = payload["notation"]
    if not isinstance(notation, str) or not 1 <= len(notation) <= 12:
        raise ValueError("Enter a legal move in chess notation.")
    board = replay(payload["root"], payload["moves"])
    move = board.parse_san(notation.strip())
    if move not in board.legal_moves or board.outcome(claim_draw=False) is not None:
        raise ValueError("That move cannot be played from this position.")
    return {"uci": move.uci()}


def serve(port, live=None, engine=None, *, assets=ASSETS):
    live = live or LiveGames()
    engine = engine or Analyzer()
    operations = {"/api/move": position, "/api/import": lambda data: import_study(data["kind"], data["text"]),
                  "/api/export": lambda data: {"pgn": export_study(data)}, "/api/line": variation,
                  "/api/quick-eval": engine.quick, "/api/analyze": engine.query, "/api/parse-move": parse_notation}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, value, kind="application/json", etag=None):
            raw = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", kind if kind.startswith("image/") else f"{kind}; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'; form-action 'self'")
            self.send_header("Content-Length", str(len(raw)))
            if etag:
                self.send_header("ETag", etag)
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def valid_host(self):
            return self.headers.get("Host") in {f"{host}:{self.server.server_port}" for host in ("localhost", "127.0.0.1")}

        def do_GET(self):
            if not self.valid_host():
                return self.send(400, {"error": "Open the local workspace on loopback."})
            path = urlsplit(self.path).path
            try:
                if path == "/api/supervisor":
                    status = json_file(live.status)
                    return self.send(200, status or {"phase": "waiting", "message": "Waiting for the championship supervisor."})
                if path == "/api/live":
                    raw = json.dumps(live.get(), allow_nan=False).encode("utf-8")
                    etag = '"' + sha256_bytes(raw) + '"'
                    if self.headers.get("If-None-Match") == etag:
                        return self.send(304, b"", etag=etag)
                    return self.send(200, raw, etag=etag)
                if path == "/api/evidence":
                    from scripts.v4_studio_evidence import load_evidence

                    return self.send(200, load_evidence())
                if path in STATIC:
                    name, kind = STATIC[path]
                    return self.send(200, (assets / name).read_bytes(), kind)
                if path == "/favicon.ico":
                    return self.send(204, b"")
                return self.send(404, {"error": "Page unavailable."})
            except (OSError, ValueError, KeyError) as error:
                return self.send(503, {"error": str(error)})

        def do_POST(self):
            if not self.valid_host() or self.headers.get("Origin") != f"http://{self.headers.get('Host')}":
                return self.send(403, {"error": "Analysis requests must come from the local workspace."})
            if self.path not in operations:
                return self.send(404, {"error": "Analysis operation unavailable."})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 500_000 or self.headers.get_content_type() != "application/json":
                    raise ValueError("Submit a valid workspace request.")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Submit a workspace object.")
                value = operations[self.path](payload)
                return self.send(200, value)
            except Busy as error:
                return self.send(409, {"error": str(error)})
            except (KeyError, TypeError, ValueError, RecursionError) as error:
                return self.send(400, {"error": str(error)})
            except (OSError, RuntimeError) as error:
                return self.send(503, {"error": str(error)})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8769)
    parser.add_argument("--assets", type=Path, default=ASSETS, help="Serve a staged local UI for browser testing")
    args = parser.parse_args()
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)
    with serve(args.port, assets=args.assets.resolve()) as server:
        if sys.stdout is not None:
            print(f"Analysis Studio · http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
