"""Deterministic extraction for the archived V1 recipe."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import timedelta
import hashlib
import json
from pathlib import Path
from queue import Queue
from time import perf_counter

import chess.engine

from cp4.common import guard
from cp4.common.hashing import canonical_json, sha256_file, sha256_obj
from cp4.common.io import atomic_path, atomic_write_json, read_jsonl
from cp4.common.paths import DATA, ROOT
from cp4.common.runrec import utc_now
from cp4.common.seed import set_all
from test_human_model import probabilities, rating
from test_stockfish import analyze, locate
from train_personalizer_v1 import TARGETS, features, logbase

from .v1_cache import targets
from .v1_model import WEIGHTS_SHA256


ENGINE_SETTINGS = {"Threads": 1, "Hash": 256, "UCI_ShowWDL": True}
SEED = 20261202


@dataclass
class Position:
    board: chess.Board
    player: str
    clock: float | None
    played: str


def positions(game):
    board = chess.Board()
    last = {chess.WHITE: None, chess.BLACK: None}
    moves = game["moves_uci"]
    clocks = game["post_move_clock_seconds"]
    for played, clock in zip(moves, clocks, strict=True):
        player = game["white_id" if board.turn else "black_id"]
        move = board.parse_uci(played)
        if player in TARGETS:
            yield Position(board.copy(stack=True), player, last[board.turn], played)
        last[board.turn] = clock
        board.push(move)


class FreshSearch:
    def __init__(self, engine):
        self.engine = engine

    def analyse(self, board, limit, **options):
        return self.engine.analyse(board, limit, game=object(), **options)


def _search(engines, board, nodes):
    engine = engines.get()
    try:
        return analyze(engine, board, nodes, count=5)
    finally:
        engines.put(engine)


def _cp(info):
    if info["mate_in"] is not None:
        return 10000 if info["mate_in"] > 0 else -10000
    return info["centipawns"] or 0


def build_game(game, dsc, engines, executor, nodes):
    game_positions = list(positions(game))
    evaluations = [executor.submit(_search, engines, pos.board, nodes) for pos in game_positions]
    ratings = {f"{side}_elo": rating(game.get(f"{side}_elo")) for side in ("white", "black")}
    for pos, finished in zip(game_positions, evaluations, strict=True):
        board = pos.board
        legal = sorted(board.legal_moves, key=lambda move: move.uci())
        moves = [move.uci() for move in legal]
        # The history model uses every available prior board in this mode, including at ply zero.
        pred = dsc.predict(board, rating_system="fide", time_control="classical", venue="otb",
                           use_history=None, **ratings)
        prior = probabilities(pred.moves)
        if set(prior) != set(moves):
            raise ValueError("DSC did not predict the full legal set")
        base = logbase([prior[uci] for uci in moves])
        lines = finished.result()
        best = max(map(_cp, lines))
        sf = {line["uci"]: (rank, min(5.0, max(0.0, (best - _cp(line)) / 200)))
              for rank, line in enumerate(lines, 1)}
        ply = board.ply()
        x = [features(board, move, logp, sf, pos.player, pos.clock, ply) for move, logp in zip(legal, base, strict=True)]
        yield {"game_id": game["game_id"], "player": pos.player, "ply": ply, "moves": moves,
               "base": base.tolist(), "x": x, "label": moves.index(pos.played),
               "sf_top": lines[0]["uci"], "sf_order": [line["uci"] for line in lines]}


def _checkpoint(path, game, generate, resume, run):
    done = path.with_suffix(".done.json")
    expected = list(targets([game]))
    if path.exists() and done.exists() and resume:
        record = json.loads(done.read_text(encoding="utf-8"))
        if record == {"sha256": sha256_file(path), "positions": len(expected)}:
            return list(read_jsonl(path))
        run.log(f"Recomputing mismatched deterministic checkpoint {path.name}")
    rows = list(generate())
    actual = [(row["game_id"], row["ply"], row["player"], row["moves"][row["label"]]) for row in rows]
    if actual != expected:
        raise ValueError(f"Feature labels do not align for {game['game_id']}")
    with atomic_path(path) as temporary, temporary.open("wb") as stream:
        for row in rows:
            stream.write(canonical_json(row) + b"\n")
    atomic_write_json(done, {"sha256": sha256_file(path), "positions": len(rows)})
    return rows


def _fingerprint(rows):
    raw = hashlib.sha256()
    canonical = hashlib.sha256()
    for row in rows:
        raw.update(canonical_json(row) + b"\n")
        rounded = {**row, "base": [round(x, 6) for x in row["base"]],
                   "x": [[round(x, 6) for x in move] for move in row["x"]]}
        canonical.update(canonical_json(rounded) + b"\n")
    return {"raw": raw.hexdigest(), "canonical": canonical.hexdigest()}


def settings(config, games, run):
    engine = locate(None)
    checkpoint = Path.home() / ".cache/chessds-dsc/dsc-150m/dsc-150m-v1.safetensors"
    dsc_config = checkpoint.with_suffix(".json")
    for path, expected in ((engine, config["stockfish_sha256"]), (checkpoint, config["dsc_weights_sha256"])):
        digest = sha256_file(path)
        run.artifact(path, input=True, digest=digest)
        if digest != expected:
            raise ValueError(f"Legacy deterministic input hash mismatch: {path.name}")
    run.artifact(dsc_config, input=True)
    definition = {
        "weights": WEIGHTS_SHA256, "engine_sha256": config["stockfish_sha256"], "engine": ENGINE_SETTINGS,
        "new_game_per_position": True, "nodes": config["nodes"], "multipv": 5,
        "dsc_weights": config["dsc_weights_sha256"], "dsc_config": sha256_file(dsc_config),
        "dsc_precision": "fp32", "dsc_use_history": None, "torch": config["torch_version"], "seed": SEED,
        "legacy_input_sha256": config["input_sha256"],
        "games": {name: [g["game_id"] for g in records] for name, records in games.items()},
        "extractor_sha256": sha256_file(Path(__file__)), "chess": chess.__version__,
    }
    return engine, checkpoint, sha256_obj(definition), definition


def extract(config, games, run, *, workers, repeat, resume, override_window):
    from chessds_dsc import DSC
    import torch

    if workers > 1:
        guard.require_heavy_window(override_window=override_window)
    deadline = None if workers == 1 or override_window else guard.stop_deadline()
    engine_path, dsc_path, cfg_hash, definition = settings(config, games, run)
    base = DATA / "baselines/v1_det_checkpoints" / cfg_hash
    definition_path = base / "settings.json"
    if definition_path.exists() and not resume:
        raise FileExistsError(f"Deterministic checkpoint exists. Use --resume: {base.relative_to(ROOT)}")
    atomic_write_json(definition_path, definition)
    run.artifact(definition_path)
    set_all(SEED)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    if torch.__version__ != config["torch_version"] or not torch.cuda.is_available():
        raise RuntimeError("V1-DET needs the frozen Torch version and a CUDA device")
    dsc = DSC.load("dsc-150m", checkpoint_path=dsc_path, device="cuda", local_files_only=True)
    run.log(f"V1-DET uses {workers} independent one-thread engines. Checkpoint {base.relative_to(ROOT)}")
    for trial in range(1, repeat + 1):
        with ExitStack() as stack:
            engines = Queue()
            for _ in range(workers):
                engine = stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(engine_path), timeout=60))
                engine.configure(ENGINE_SETTINGS)
                engine.ping()
                engines.put(FreshSearch(engine))
            executor = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
            for split, records in games.items():
                started = perf_counter()
                rows = []
                for i, game in enumerate(records, 1):
                    if deadline is not None and utc_now() + timedelta(minutes=2) >= deadline:
                        raise guard.HeavyWindowClosed("Approaching the stop deadline. Completed games are checkpointed.")
                    path = base / f"repeat_{trial:02}" / split / f"{i:04}_{game['game_id']}.jsonl"
                    rows.extend(_checkpoint(path, game, lambda: build_game(game, dsc, engines, executor, config["nodes"]), resume, run))
                    if i % 10 == 0 or i == len(records):
                        seconds = perf_counter() - started
                        run.log(f"V1-DET repeat {trial}, {split}: {i}/{len(records)} games, {len(rows):,} positions, {seconds:.1f} s")
                yield trial, split, cfg_hash, _fingerprint(rows), rows
