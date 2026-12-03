"""Pair already-committed v3 predictions with the public-feed receipt journal."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import math

import chess


def timestamp(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("Journal timestamp lacks a timezone")
    return stamp.astimezone(timezone.utc)


def observations(events):
    result = []
    previous = None
    for seq, row in enumerate(events, 1):
        if row["seq"] != seq or row["time_origin"] != "receipt":
            raise ValueError("Feed journal sequence or receipt provenance is invalid")
        stamp = timestamp(row["ts_utc"])
        if previous is not None and stamp < previous:
            raise ValueError("Receipt timestamps moved backwards")
        previous = stamp
        if row["type"] == "observation":
            result.append((stamp, row["ply"], row["fen_sha1"]))
    return result


def final_positions(game):
    board = chess.Board()
    for played in game["moves"]:
        fen = board.fen()
        player = game["white" if board.turn else "black"]
        yield fen, hashlib.sha1(fen.encode("ascii")).hexdigest(), player, played, {m.uci() for m in board.legal_moves}
        board.push_uci(played)


def timing_status(stamp, ply, fen_sha1, seen):
    before = [(position, digest) for moment, position, digest in seen if moment <= stamp]
    if any(position > ply for position, _ in before):
        return "stale"
    if not before or before[-1] != (ply, fen_sha1):
        return "unverified_position"
    if not any(moment > stamp and position > ply for moment, position, _ in seen):
        return "unverified_reveal"
    return "eligible"


def score(events, receipt_events, game, *, known_receipts=()):
    seen = observations(receipt_events)
    official = list(final_positions(game))
    classifications = Counter()
    predictions = []
    for row in events:
        if row.get("type") != "prediction":
            continue
        ply = row["ply"]
        if not 0 <= ply < len(official):
            classifications["no_played_move"] += 1
            continue
        fen, fen_digest, player, played, legal = official[ply]
        if row["fen"] != fen or row["player"] != player:
            classifications["position_mismatch"] += 1
            continue
        commit = timestamp(row["utc"])
        if any(moment <= commit and position > ply for moment, position, _ in known_receipts):
            classifications["previously_received"] += 1
            continue
        status = timing_status(commit, ply, fen_digest, seen)
        if status != "eligible":
            classifications[status] += 1
            continue
        if len(legal) == 1:
            classifications["forced"] += 1
            continue
        policies = {entry["uci"]: entry["v1"] for entry in row["candidates"]}
        if (set(policies) != legal or len(policies) != len(row["candidates"])
                or any(not math.isfinite(p) or p < 0 for p in policies.values())
                or not math.isclose(sum(policies.values()), 1, abs_tol=1e-6)):
            classifications["invalid_distribution"] += 1
            continue
        ranked = sorted(policies, key=lambda move: (-policies[move], move))
        rank = ranked.index(played) + 1
        classifications["scored"] += 1
        predictions.append({"ply": ply, "player": player, "committed_at": commit.isoformat(), "active": row["active"],
                            "rank": rank, "hit": rank == 1, "log_loss": -math.log(max(policies[played], 1e-30)),
                            "predicted_uci": ranked[0], "played_uci": played})
    return predictions, classifications


def summarize(rows):
    n = len(rows)
    hits = sum(row["hit"] for row in rows)
    if not n:
        return {"n": 0, "hits": 0, "top1": None, "ll": None, "wilson_95": None}
    rate = hits / n
    z = 1.959963984540054
    denominator = 1 + z * z / n
    center = (rate + z * z / (2 * n)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / denominator
    return {"n": n, "hits": hits, "top1": rate, "ll": sum(row["log_loss"] for row in rows) / n,
            "wilson_95": [max(0.0, center - half), min(1.0, center + half)]}
