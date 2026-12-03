"""On-demand analysis using the existing frozen predictor and Stockfish."""

from collections import OrderedDict
import ctypes
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock, Timer, current_thread
from types import SimpleNamespace

import chess.engine

from cp4.common import guard
from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.paths import DATA, ROOT
from cp4.common.runrec import utc_now
from scripts.v4_studio_data import PLAYER_NAMES, ReadOnlyRecord, lines_for, outcome_values, policy, position_key, replay


BUDGETS = (10_000, 50_000, 160_000)
QUICK_NODES = 2_000
LOW_PRIORITY = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)


class Busy(RuntimeError):
    pass


def available_device():
    if os.name != "nt":
        return "cpu"
    from scripts.v4_training_dashboard import Hardware, MemoryStatus
    from scripts.v4_training_console import alive, document

    data = MemoryStatus()
    data.length = ctypes.sizeof(data)
    if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(data)):
        raise RuntimeError("System memory availability could not be verified.")
    if data.available >= 1_750 * 2**20:
        return "cpu"
    deadline = guard.stop_deadline()
    if (data.page_available < 768 * 2**20 or guard.in_blackout()
            or deadline is not None and utc_now() + timedelta(minutes=2) >= deadline):
        raise RuntimeError("The human-move model is waiting for available memory. Stockfish analysis remains available.")
    for path in sorted((DATA / "runs/v4_scale_population").glob("*/status.json"), reverse=True)[:20]:
        status = document(path)
        config = document(path.with_name("run.json")).get("config", {})
        if config.get("mode") == "worker" and alive(status.get("pid")):
            stage = status.get("stage", "")
            updated = status.get("updated_utc")
            if ("engine extraction" not in stage or (status.get("eta_s") or 0) < 90 or not updated
                    or (utc_now() - datetime.fromisoformat(updated)).total_seconds() > 180):
                raise RuntimeError("V4 has priority for GPU memory. Stockfish analysis remains available.")
    gpu = Hardware.gpu()
    if (gpu.get("gpu_pct", 100) > 5 or (gpu.get("vram_total_mib", 0) - gpu.get("vram_used_mib", 0)) < 2_800):
        raise RuntimeError("The GPU is busy. Stockfish analysis remains available.")
    return "cuda"

class Analyzer:
    def __init__(self):
        self.lock = Lock()
        self.forecast_lock = Lock()
        self.engine = self.theta = self.config = self.outcome = self.timer = None
        self.engine_cache = OrderedDict()
        self.forecast_cache = OrderedDict()

    def release(self):
        if self.engine is not None:
            engine, self.engine = self.engine, None
            engine.close()

    def expire(self):
        with self.lock:
            if self.timer is current_thread():
                self.release()
                self.timer = None

    def keep_engine_warm(self):
        if self.timer is not None:
            self.timer.cancel()
        self.timer = Timer(65, self.expire)
        self.timer.daemon = True
        self.timer.start()

    def prepare_engine(self):
        from cp4.legacy.v1_model import load_frozen
        from test_stockfish import locate

        if self.theta is None:
            self.theta, self.config = load_frozen(ReadOnlyRecord())
        if self.engine is None:
            binary = locate(None)
            if sha256_file(binary) != self.config["stockfish_sha256"]:
                raise ValueError("The sandbox Stockfish binary differs from the verified V1 release.")
            self.engine = chess.engine.SimpleEngine.popen_uci(str(binary), timeout=12, creationflags=LOW_PRIORITY)
            self.engine.configure({"Threads": 1, "Hash": 32, "UCI_ShowWDL": True})
        return self.engine

    def human_policy(self, board, ratings):
        device = available_device()
        data = {"weights_sha256": self.config["dsc_weights_sha256"], "device": device, "root": board.root().fen(),
                "moves": [move.uci() for move in board.move_stack], "ratings": ratings}
        python = Path(sys._base_executable)
        if os.name == "nt":
            python = python.with_name("python.exe")
        packages = Path(sys.prefix) / "Lib/site-packages" if os.name == "nt" else (
            Path(sys.prefix) / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages")
        env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(ROOT), str(packages)))}
        try:
            result = subprocess.run([python, "-B", "-m", "scripts.v4_studio_policy"], cwd=ROOT, input=json.dumps(data),
                                    text=True, capture_output=True, env=env, timeout=32, creationflags=LOW_PRIORITY)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("The human-move model timed out for this position.") from error
        if result.returncode:
            raise RuntimeError("The frozen human-move model could not run on the available device.")
        policy = json.loads(result.stdout)
        if policy["fen"] != board.fen():
            raise ValueError("The human-move model evaluated a different position.")
        return policy["moves"], device

    def query(self, request):
        board = replay(request["root"], request["moves"])
        nodes, lines, with_model = request.get("nodes"), request.get("lines"), request.get("predict")
        profiles = request.get("profiles", {})
        if (nodes not in BUDGETS or type(lines) is not int or not 1 <= lines <= 5
                or type(with_model) is not bool or not isinstance(profiles, dict)
                or any(side not in {"white", "black"} or key not in PLAYER_NAMES for side, key in profiles.items())):
            raise ValueError("Invalid sandbox analysis settings.")
        ratings, clocks = {}, {chess.WHITE: None, chess.BLACK: None}
        for side, color in (("white", chess.WHITE), ("black", chess.BLACK)):
            elo = request.get("ratings", {}).get(side)
            clock = request.get("clocks", {}).get(side)
            if elo is not None:
                if type(elo) is not int or not 100 <= elo <= 3500:
                    raise ValueError("Enter a FIDE rating between 100 and 3500.")
                ratings[side + "_elo"] = elo
            if type(clock) in (int, float) and 0 <= clock <= 86_400:
                clocks[color] = clock
        result = self.engine_result(board, nodes, lines)
        if not with_model or board.outcome(claim_draw=False) is not None:
            return result
        forecast = sha256_obj([result["position_key"], profiles, ratings, clocks[chess.WHITE], clocks[chess.BLACK]])
        if not self.forecast_lock.acquire(blocking=False):
            raise Busy("The previous human forecast is still running.")
        try:
            if forecast not in self.forecast_cache:
                human = self.analyze_forecast(board, profiles, ratings, clocks)
                if human.get("model_error"):
                    return {**result, **human}
                self.forecast_cache[forecast] = human
                if len(self.forecast_cache) > 48:
                    self.forecast_cache.popitem(last=False)
            self.forecast_cache.move_to_end(forecast)
            return {**result, **self.forecast_cache[forecast]}
        finally:
            self.forecast_lock.release()

    def quick(self, request):
        board = replay(request["root"], request["moves"])
        return self.engine_result(board, QUICK_NODES, 1)

    def engine_result(self, board, nodes, lines):
        position = position_key(board)
        search = (position, nodes, lines)
        if not self.lock.acquire(blocking=False):
            raise Busy("Stockfish is finishing another search.")
        try:
            if search not in self.engine_cache:
                self.engine_cache[search] = self.analyze_engine(board, nodes, lines, position)
                if len(self.engine_cache) > 64:
                    self.engine_cache.popitem(last=False)
            self.engine_cache.move_to_end(search)
            return self.engine_cache[search]
        finally:
            self.keep_engine_warm()
            self.lock.release()

    def analyze_engine(self, board, nodes, count, position):
        from test_stockfish import analyze

        result = {"fen": board.fen(), "position_key": position, "engine": [], "v1": [], "dsc": [], "wdl": None,
                  "wdl_source": None, "source": "Sandbox analysis", "budget": nodes}
        if board.outcome(claim_draw=False) is not None:
            return result
        try:
            engine = self.prepare_engine()
            engine.configure({"Clear Hash": None})
            result["engine"] = lines_for(board, analyze(engine, board, nodes, count=count))
            if result["engine"] and result["engine"][0]["wdl"]:
                result.update(wdl=result["engine"][0]["wdl"], wdl_source="Stockfish WDL")
        except (chess.engine.EngineError, TimeoutError):
            self.release()
            raise RuntimeError("Stockfish could not finish this position. Try a smaller search budget.") from None
        return result

    def analyze_forecast(self, board, profiles, ratings, clocks):
        mover = profiles.get("white" if board.turn else "black")
        if mover is None:
            return {"model_error": "Choose the profile for the side to move to run the human-move model."}
        try:
            # DSC runs in its own process. Keep Stockfish available for the next board during inference.
            moves, device = self.human_policy(board, ratings)
            with self.lock:
                try:
                    return self.score_forecast(board, mover, profiles, ratings, clocks, moves, device)
                finally:
                    self.keep_engine_warm()
        except (OSError, ValueError, RuntimeError, chess.engine.EngineError, TimeoutError) as error:
            return {"model_error": str(error)}

    def score_forecast(self, board, mover, profiles, ratings, clocks, moves, device):
        from adaptive_predictor import prediction

        class PositionPolicy:
            def predict(self, position, **_kwargs):
                if position.fen() != board.fen() or position.move_stack != board.move_stack:
                    raise ValueError("The verified DSC policy has a different history.")
                return SimpleNamespace(moves=moves)

        engine = self.prepare_engine()
        engine.configure({"Clear Hash": None})
        legal, v1, dsc, _ = prediction(board, mover, clocks[board.turn], ratings, PositionPolicy(), engine, self.theta, self.config["nodes"])
        candidates = [{"uci": move.uci(), "v1": float(a), "dsc": float(b)} for move, a, b in zip(legal, v1, dsc, strict=True)]
        v1_policy, dsc_policy = policy(board, candidates, "v1"), policy(board, candidates, "dsc")
        if not v1_policy or not dsc_policy:
            raise ValueError("The forecast did not cover the legal moves for this position.")
        result = {"v1": v1_policy, "dsc": dsc_policy, "profile": PLAYER_NAMES[mover], "device": device}
        if set(profiles) == {"white", "black"} and profiles["white"] != profiles["black"]:
            try:
                from analyze_match_pressure import model_wdl
                from live_spectator_unified import load_weights

                if self.outcome is None:
                    _, self.outcome = load_weights()
                human, _ = model_wdl(engine, board, (profiles["white"], profiles["black"]), ratings, clocks, self.outcome)
                wdl = outcome_values(human.tolist())
                if wdl:
                    result.update(wdl=wdl, wdl_source="Human outcome model")
            except (ValueError, RuntimeError, chess.engine.EngineError, TimeoutError):
                pass
        return result
