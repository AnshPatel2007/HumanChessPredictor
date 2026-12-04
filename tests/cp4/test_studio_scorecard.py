import math

import chess
import pytest

from cp4.common.io import append_jsonl_fsync, atomic_write_json
from scripts import v4_studio_data as studio


def test_scorecard_joins_only_the_receipt_selected_forecast(tmp_path, monkeypatch):
    session = "live_20261203T140000_000000Z"
    log = tmp_path / session / "events.jsonl"
    status = tmp_path / "status.json"
    start = "2026-12-03T14:00:05+00:00"
    board = chess.Board()
    candidates = [
        {"uci": move.uci(),
         "v1": .6 if move.uci() == "e2e4" else .4 / 19,
         "dsc": .7 if move.uci() == "d2d4" else .2 if move.uci() == "e2e4" else .1 / 18}
        for move in board.legal_moves
    ]
    engine = [{"uci": uci, "pv_uci": [uci]} for uci in ("g1h3", "g1f3", "b1c3", "b1a3", "h2h3")]
    forecast = {"type": "prediction", "ply": 0, "player": "gukesh", "fen": board.fen(),
                "active": True, "candidates": candidates, "stockfish_top5": engine}
    stale = [{**row, "v1": .8 if row["uci"] == "d2d4" else .2 / 19} for row in candidates]
    events = [
        {"type": "config", "mode": "live", "round": 8, "round_id": "fixture"},
        {"type": "game_start", "white": "gukesh", "black": "sindarov"},
        {**forecast, "utc": start},
        {"type": "context_forecast", "ply": 0, "fen": board.fen(), "human_white_draw_black": [.2, .5, .3]},
        {**forecast, "utc": "2026-12-03T14:00:15+00:00", "candidates": stale},
        {"type": "context_forecast", "ply": 0, "fen": board.fen(), "human_white_draw_black": [.3, .3, .4]},
        {"type": "reveal", "ply": 0, "actual_uci": "e2e4"},
    ]
    claim = {"ply": 0, "player": "gukesh", "committed_at": start, "session": session,
             "rank": 1, "hit": True, "log_loss": -math.log(.6), "predicted_uci": "e2e4", "played_uci": "e2e4"}
    monkeypatch.setattr(studio.guard, "CHAMPIONSHIP", tmp_path)
    monkeypatch.setattr(studio.scorer, "strict_scores", lambda *_: {"classification": "strict-public-receipt", "predictions": [claim]})
    atomic_write_json(status, {"round": 8, "round_id": "fixture", "phase": "predicting", "session": session})
    for event in events:
        append_jsonl_fsync(log, event)
    game = studio.LiveGames(status, tmp_path, tmp_path).get()
    node = game["nodes"]["0"]
    entry, = game["scorecard"]["records"]
    assert node["analysis"]["recorded_at"] == start
    assert node["analysis"]["wdl"] == [.2, .5, .3]
    assert node["comparison"]["forecast_verified"]
    assert entry["position_key"] == node["position_key"]
    assert entry["played_probability"] == .6 and entry["phase"] == "opening"
    assert entry["predicted_san"] == "e4" and entry["actual_san"] == "e4"
    group = game["scorecard"]["groups"]["all"]
    assert group["matched"] == 1 and group["verified"]["top1"] == 1
    assert group["models"]["dsc"]["top1"] == 0 and group["models"]["dsc"]["top3"] == 1
    assert group["models"]["v1"]["ece"] == pytest.approx(.4)
    assert group["models"]["stockfish"]["top5"] == 0
    assert group["models"]["stockfish"]["log_loss"] is None
    assert game["scorecard"]["groups"]["sindarov"]["verified"]["n"] == 0

    claim["committed_at"] = "2026-12-03T14:00:10+00:00"
    without_original = studio.LiveGames(status, tmp_path, tmp_path).get()
    assert not without_original["nodes"]["0"]["comparison"]["forecast_verified"]
    assert "analysis" not in without_original["nodes"]["0"]
    assert without_original["scorecard"]["groups"]["all"]["verified"]["n"] == 1
    assert without_original["scorecard"]["groups"]["all"]["matched"] == 0
