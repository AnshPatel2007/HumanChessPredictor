import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import chess
import pytest

from cp4.common.io import append_jsonl_fsync, atomic_write_json
from scripts import v4_analysis_studio as http
from scripts import v4_studio_data as studio


def test_pgn_round_trip_preserves_alternative_lines_and_annotations():
    pgn = '[White "Gukesh D"]\n[Black "Javokhir Sindarov"]\n\n1. e4 {center} (1. d4 $1 d5 (1... Nf6)) e5 2. Nf3 *'
    tree = studio.import_study("pgn", pgn)
    assert len(tree["nodes"]) == 7 and len(tree["nodes"]["0"]["children"]) == 2
    restored = studio.import_study("pgn", studio.export_study(tree))
    assert restored["nodes"] == tree["nodes"]
    assert restored["headers"]["White"] == "Gukesh D"


def test_legal_moves_special_moves_and_branch_identity():
    initial = chess.STARTING_FEN
    result = http.variation({"root": initial, "moves": ["e2e4", "e7e5"], "line": ["g1f3", "b8c6"]})
    assert [item["move"]["san"] for item in result["positions"]] == ["Nf3", "Nc6"]
    with pytest.raises(ValueError):
        studio.position({"root": initial, "moves": ["0000"], "move": "e7e5"})
    with pytest.raises(ValueError):
        studio.position({"root": initial, "moves": [], "move": "e2e5"})
    promotion = studio.position({"root": "7k/P7/8/8/8/8/8/7K w - - 0 1", "moves": [], "move": "a7a8r"})
    assert promotion["move"]["san"].startswith("a8=R")
    assert promotion["fen"].startswith("R6k/")
    castle = studio.position({"root": "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "moves": [], "move": "e1g1"})
    assert castle["move"]["san"] == "O-O"


def test_engine_values_and_wdl_are_converted_from_the_mover_to_white():
    board = studio.replay(chess.STARTING_FEN, ["e2e4"])
    lines = studio.lines_for(board, [{"uci": "e7e5", "pv_uci": ["e7e5", "g1f3"], "centipawns": 80,
                                     "wdl_engine_per_mille": [450, 530, 20], "depth": 11}])
    assert lines[0]["centipawns"] == -80
    assert lines[0]["wdl"] == [.02, .53, .45]
    assert [move["san"] for move in lines[0]["pv"]] == ["e5", "Nf3"]
    mate = studio.lines_for(board, [{"uci": "e7e5", "pv_uci": ["e7e5"], "mate_in": 3}])
    assert mate[0]["mate"] == -3
    assert not studio.lines_for(board, [{"uci": "e2e4", "pv_uci": ["e2e4"]}])


def test_live_ignores_forecasts_whose_fen_differs_from_the_board(tmp_path, monkeypatch):
    status = tmp_path / "state.json"
    name = "live_20261203T140000_000000Z"
    log = tmp_path / name / "events.jsonl"
    atomic_write_json(status, {"phase": "predicting", "round": 8, "round_id": "K9grUNXr", "session": name})
    monkeypatch.setattr(studio.guard, "CHAMPIONSHIP", tmp_path)
    monkeypatch.setattr(studio.scorer, "strict_scores", lambda *_: {})
    append_jsonl_fsync(log, {"type": "config", "mode": "live", "round": 8, "round_id": "K9grUNXr"})
    append_jsonl_fsync(log, {"type": "game_start", "white": "gukesh", "black": "sindarov", "ratings": {}})
    append_jsonl_fsync(log, {"type": "skipped_already_received", "ply": 0, "actual_uci": "e2e4"})
    append_jsonl_fsync(log, {"type": "prediction", "ply": 1, "fen": chess.STARTING_FEN, "player": "sindarov"})
    live = studio.LiveGames(status, tmp_path, tmp_path).get()
    assert live["latest"] == "1" and "analysis" not in live["nodes"]["1"]
    assert live["nodes"]["0"]["played"]["san"] == "e4"
    assert not live["accuracy"]


def test_local_http_routes_authorize_board_changes_and_return_current_positions(tmp_path):
    live = studio.LiveGames(tmp_path / "status", tmp_path, tmp_path)
    with http.serve(0, live=live) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        origin = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(origin + "/api/live", timeout=3) as response:
                data = json.load(response)
                stamp = response.headers["ETag"]
            assert data["nodes"]["0"]["fen"] == chess.STARTING_FEN
            with pytest.raises(HTTPError) as unchanged:
                urlopen(Request(origin + "/api/live", headers={"If-None-Match": stamp}), timeout=3)
            assert unchanged.value.code == 304
            body = json.dumps({"root": chess.STARTING_FEN, "moves": [], "move": "e2e4"}).encode()
            with pytest.raises(HTTPError) as rejected:
                urlopen(Request(origin + "/api/move", body, {"Origin": "https://example.invalid",
                               "Content-Type": "application/json"}), timeout=3)
            assert rejected.value.code == 403
            with urlopen(Request(origin + "/api/move", body, {"Origin": origin, "Content-Type": "application/json"}), timeout=3) as response:
                moved = json.load(response)
            assert moved["move"]["san"] == "e4" and moved["turn"] == "b"
        finally:
            server.shutdown()
            thread.join(timeout=5)
