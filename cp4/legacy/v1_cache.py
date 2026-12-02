from collections import Counter
from dataclasses import dataclass
import json
import math

import chess
import pyarrow as pa

from backtest_personalizer_v1 import holdout_rows
from cp4.common.hashing import sha256_file
from cp4.common.io import read_jsonl
from cp4.common.paths import ROOT
from train_personalizer_v1 import NAMES, ROOT as LEGACY_SPLITS, TARGETS, select

from .v1_model import MODEL_DIR, score


BACKTEST = MODEL_DIR / "backtest"
AUDIT = ROOT / "data/audit/audit_records.jsonl"
CACHE_SHA256 = {
    "historical": "1e9a2943d12f0a144fd1f8702a0cf83ec5acd5fd4533d7a1be8052f589bf29e0",
    "recent": "3181ba037d4108b17cd6825044be6c71e5708f25cfacc2e4a49818bb0028eadd",
}
PREDICTION_SCHEMA = pa.schema([
    ("pos_id", pa.string()), ("game_id", pa.string()), ("ply", pa.int32()), ("player", pa.string()),
    ("model_id", pa.string()), ("feature_cfg_hash", pa.string()),
    ("played_uci", pa.string()), ("forced", pa.bool_()), ("known_armageddon", pa.bool_()),
    ("moves", pa.list_(pa.string())), ("probs", pa.list_(pa.float32())), ("distribution_complete", pa.bool_()),
    ("top1", pa.string()), ("p_top1", pa.float64()), ("rank_played", pa.int32()), ("hit", pa.bool_()),
    ("logp_played", pa.float64()), ("in_candidates", pa.bool_()), ("other_mass", pa.float32()),
    ("status", pa.string()), ("committed_at", pa.string()),
])


@dataclass
class LegacyGames:
    historical: list
    recent: list
    wcc16: list
    armageddon: set


def load_games(run, config):
    for name, expected in config["input_sha256"].items():
        path = ROOT / LEGACY_SPLITS / name
        digest = sha256_file(path)
        run.artifact(path, input=True, digest=digest)
        if digest != expected:
            raise ValueError(f"Frozen legacy split hash mismatch: {name}")
    historical, recent, _ = select()
    recent_ids = {g["game_id"] for g in recent}
    run.artifact(AUDIT, input=True)
    armageddon = {
        row["move_fingerprint"] for row in read_jsonl(AUDIT)
        if row.get("source") == "broadcast" and row.get("move_fingerprint") in recent_ids
        and "armageddon" in str(row["headers"].get("GameURL", "")).lower()
    }
    return LegacyGames(historical, recent, holdout_rows(), armageddon)


def targets(games):
    for game in games:
        for ply, uci in enumerate(game["moves_uci"]):
            player = game["white_id" if ply % 2 == 0 else "black_id"]
            if player in TARGETS:
                yield game["game_id"], ply, player, uci


def load_features(split, games, config, run):
    path = MODEL_DIR / f"{split}_features.jsonl"
    metadata = path.with_suffix(".meta.json")
    digest = sha256_file(path)
    run.artifact(path, input=True, digest=digest)
    run.artifact(metadata, input=True)
    if digest != CACHE_SHA256[split]:
        raise ValueError(f"Frozen legacy {split} cache hash mismatch")
    if json.loads(metadata.read_text(encoding="utf-8")) != {**config, "game_ids": [g["game_id"] for g in games]}:
        raise ValueError(f"Legacy {split} feature cache metadata mismatch")
    rows = list(read_jsonl(path))
    expected = set(targets(games))
    for row in rows:
        moves = row["moves"]
        label = row["label"]
        if (not 0 <= label < len(moves) or len(moves) != len(set(moves)) or
                len(moves) != len(row["x"]) or len(moves) != len(row["base"]) or
                any(len(features) != len(NAMES) for features in row["x"]) or
                not row["sf_order"] or row["sf_order"][0] != row["sf_top"] or not set(row["sf_order"]) <= set(moves)):
            raise ValueError(f"Invalid {split} cached position: {row['game_id']}:{row['ply']}")
        key = row["game_id"], row["ply"], row["player"], moves[label]
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate {split} position: {key}")
        expected.remove(key)
    if expected:
        raise ValueError(f"The legacy {split} feature cache omits {len(expected)} target positions")
    return rows


def _identity(game_id, ply, player, played, forced, armageddon):
    return {"pos_id": f"{game_id}:{ply}", "game_id": game_id, "ply": ply, "player": player,
            "played_uci": played, "forced": forced, "known_armageddon": game_id in armageddon, "status": "ok"}


def prediction_rows(features, theta, config_hash, armageddon, *, model_ids):
    sf_id, dsc_id, v1_id = model_ids
    tables = {name: [] for name in model_ids}
    for row in features:
        moves = row["moves"]
        played = moves[row["label"]]
        identity = _identity(row["game_id"], row["ply"], row["player"], played, len(moves) == 1, armageddon)
        sf = row["sf_order"]
        sf_rank = sf.index(played) + 1 if played in sf else None
        tables[sf_id].append({**identity, "model_id": sf_id, "feature_cfg_hash": config_hash, "moves": sf,
                              "distribution_complete": False, "top1": sf[0], "rank_played": sf_rank,
                              "hit": sf_rank == 1, "in_candidates": sf_rank is not None})
        for model_id, weights in ((dsc_id, None), (v1_id, theta)):
            ordered, probabilities, rank, logp = score(row, weights)
            tables[model_id].append({**identity, "model_id": model_id, "feature_cfg_hash": config_hash,
                                     "moves": moves, "probs": probabilities.tolist(), "distribution_complete": True,
                                     "top1": moves[ordered[0]], "p_top1": float(probabilities[ordered[0]]),
                                     "rank_played": rank, "hit": rank == 1, "logp_played": logp,
                                     "in_candidates": True, "other_mass": 0.0})
    return tables


def archived_wcc(games, config_hash, run):
    path = BACKTEST / "wcc_predictions.json"
    report = BACKTEST / "backtest_report.json"
    run.artifact(path, input=True)
    run.artifact(report, input=True)
    predictions = json.loads(path.read_text(encoding="utf-8"))
    lookup = {(entry["round"], entry["ply"]): entry for entry in predictions}
    if len(lookup) != len(predictions):
        raise ValueError("Duplicate WCC predictions")
    rows = []
    for game in games:
        board = chess.Board()
        for ply, uci in enumerate(game["moves_uci"]):
            row = lookup.pop((game["wcc_round"], ply))
            player = game["white_id" if board.turn else "black_id"]
            if (row["actual_uci"], row["player"], row["fen_before_move"]) != (uci, player, board.fen()):
                raise ValueError(f"WCC round {game['wcc_round']}, ply {ply} does not match the recorded prediction")
            legal = {move.uci() for move in board.legal_moves}
            top5 = [move["uci"] for move in row["top5"]]
            probs = [move["probability"] for move in row["top5"]]
            rank = row["actual_rank"]
            if len(top5) != min(5, len(legal)) or len(set(top5)) != len(top5) or not set(top5) <= legal:
                raise ValueError("Invalid archived WCC candidates")
            p = row["actual_probability"]
            if not 1 <= rank <= len(legal) or not 0 < p <= 1 or (rank <= 5 and (top5[rank - 1] != uci or probs[rank - 1] != p)):
                raise ValueError("Invalid archived WCC played-move rank or probability")
            rows.append({**_identity(game["game_id"], ply, player, uci, len(legal) == 1, set()),
                         "model_id": "v1_cached", "feature_cfg_hash": config_hash,
                         "moves": top5, "probs": probs, "distribution_complete": len(top5) == len(legal),
                         "top1": top5[0], "p_top1": probs[0], "rank_played": rank, "hit": rank == 1,
                         "logp_played": math.log(p), "in_candidates": True})
            board.push_uci(uci)
    if lookup:
        raise ValueError("Archived WCC predictions include extra positions")
    return rows, json.loads(report.read_text(encoding="utf-8"))["wcc_all"]


def subset(rows, *, include_forced=False, include_armageddon=False):
    return [row for row in rows if (include_forced or not row["forced"])
            and (include_armageddon or not row["known_armageddon"])]


def counts(rows):
    players = Counter(row["player"] for row in rows)
    return {"n": len(rows), "hits": sum(row["hit"] for row in rows),
            "games": len({row["game_id"] for row in rows}), "positions_by_player": dict(players)}
