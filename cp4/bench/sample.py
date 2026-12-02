"""Stratified, chronologically safe workload for the B0 benchmarks."""

from collections import defaultdict

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cp4.common.io import atomic_write_parquet
from cp4.common.paths import DATA
from cp4.data.ledger import ANCHOR, load_split
from cp4.legacy.v1_cache import load_games
from cp4.legacy.v1_model import load_frozen


BENCH = DATA / "bench"
SAMPLE = BENCH / "B0_sample.parquet"


def replay(history):
    board = chess.Board()
    for move in history:
        board.push_uci(move)
    return board


def _stratified(boards, size, rng, *, target_only):
    buckets = defaultdict(list)
    for game in boards:
        try:
            white, black = (int(game[f"{side}_elo"]) for side in ("white", "black"))
        except (TypeError, ValueError, OverflowError):
            continue
        if min(white, black) <= 0 or (not target_only and game["format"] != "classical"):
            continue
        board = chess.Board()
        for ply, move in enumerate(game["moves_uci"]):
            side = "white" if board.turn else "black"
            player = game.get(f"{side}_id")
            if board.legal_moves.count() > 1 and (not target_only or player in {"sindarov", "gukesh"}):
                buckets[min(ply // 20, 4)].append((game, ply, white, black))
            board.push_uci(move)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    picked = []
    while len(picked) < size:
        active = [buckets[key] for key in sorted(buckets) if buckets[key]]
        if not active:
            raise ValueError(f"Only {len(picked)} eligible positions for a requested sample of {size}")
        for bucket in active:
            picked.append(bucket.pop())
            if len(picked) == size:
                break
    return picked


def make_sample(size, seed, run):
    _, config = load_frozen(run)
    legacy = load_games(run, config)
    rng = np.random.default_rng(seed)
    hist, recent, wcc = size * 4 // 10, size * 3 // 10, size // 10
    pop = size - hist - recent - wcc
    mixes = [("HIST", legacy.historical, hist, True), ("RECENT", legacy.recent, recent, True),
             ("WCC-G1-6", legacy.wcc16, wcc, True)]
    if ANCHOR.exists():
        population = load_split("POP-VAL", "benchmark").to_dict(orient="records")
        mixes.append(("POP-VAL", population, pop, False))
    else:
        mixes[0] = ("HIST", legacy.historical, hist + pop, True)
        run.log("POP-VAL manifest is pending. The benchmark uses the approved HIST workload in its place.")
    records = []
    for group, games, count, target_only in mixes:
        for game, ply, w, b in _stratified(games, count, rng, target_only=target_only):
            moves = game["moves_uci"]
            records.append({"pos_id": f"{game['game_id']}:{ply}", "game_id": game["game_id"],
                            "group": group, "ply": ply, "history": list(moves[:ply]), "played": moves[ply],
                            "white_elo": w, "black_elo": b, "format": "classical"})
    if len({row["pos_id"] for row in records}) != size:
        raise ValueError("Benchmark positions must be unique across sample groups")
    rng.shuffle(records)
    atomic_write_parquet(SAMPLE, pa.Table.from_pylist(records), compression="zstd")
    run.artifact(SAMPLE)
    run.log(f"Wrote {len(records):,} positions to {SAMPLE.name}")


def load_sample(run, count=None):
    run.artifact(SAMPLE, input=True)
    rows = pq.read_table(SAMPLE).to_pylist()
    if count is not None and count > len(rows):
        raise ValueError(f"Benchmark sample contains {len(rows)} positions")
    return rows if count is None else rows[:count]
