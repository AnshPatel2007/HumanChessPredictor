from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event, Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import chess
import pytest

from cp4.common.hashing import sha256_file
from cp4.common.io import append_jsonl_fsync, atomic_write_json
from cp4.common.journal import HashChainedJournal
from scripts import v4_analysis_studio as http
from scripts import v4_studio_data as studio
from scripts.v4_studio_engine import Analyzer, QUICK_NODES


def test_pgn_round_trip_preserves_alternative_lines_and_annotations():
    pgn = ('[White "Gukesh D"]\n[Black "Javokhir Sindarov"]\n\n'
           '{[%csl Yd4]} 1. e4 {center [%cal Ge2e4]} (1. d4 $1 d5 (1... Nf6)) e5 2. Nf3 *')
    tree = studio.import_study("pgn", pgn)
    assert len(tree["nodes"]) == 7 and len(tree["nodes"]["0"]["children"]) == 2
    assert tree["nodes"]["0"]["annotations"] == [{"from": "d4", "to": "d4", "color": "gold"}]
    move = tree["nodes"]["1"]
    assert move["annotations"] == [{"from": "e2", "to": "e4", "color": "green"}]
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


def test_manual_notation_uses_current_legal_position():
    opening = {"root": chess.STARTING_FEN, "moves": []}
    assert http.parse_notation({**opening, "notation": "Nf3"}) == {"uci": "g1f3"}
    assert http.parse_notation({**opening, "moves": ["e2e4"], "notation": "c5"}) == {"uci": "c7c5"}
    for notation in ("e5", "--"):
        with pytest.raises(ValueError):
            http.parse_notation({**opening, "notation": notation})


def test_position_key_includes_the_actual_move_history():
    moves = ["g1f3", "g8f6", "b1c3", "b8c6"]
    first = studio.replay(chess.STARTING_FEN, moves)
    transposed = studio.replay(chess.STARTING_FEN, moves[2:] + moves[:2])
    assert first.fen() == transposed.fen()
    assert studio.position_key(first) != studio.position_key(transposed)
    assert studio.view(first)["position_key"] == studio.position_key(first.copy())


def test_sandbox_caches_engine_and_human_forecasts_by_their_own_inputs(monkeypatch):
    analyzer = Analyzer()
    engine_calls, human_calls = [], []

    def search(board, nodes, lines, position):
        engine_calls.append((nodes, lines, position))
        return {"fen": board.fen(), "position_key": position, "engine": [nodes]}

    def human(board, profiles, ratings, clocks):
        human_calls.append((profiles, ratings, clocks))
        return {"v1": ["e4"]}

    monkeypatch.setattr(analyzer, "analyze_engine", search)
    monkeypatch.setattr(analyzer, "analyze_forecast", human)
    request = {"root": chess.STARTING_FEN, "moves": [], "nodes": 10_000, "lines": 3,
               "predict": False, "profiles": {"white": "gukesh", "black": "sindarov"}}
    try:
        result = analyzer.query(request)
        assert len(engine_calls) == 1 and not human_calls and "v1" not in result
        combined = analyzer.query({**request, "predict": True})
        assert combined == {**result, "v1": ["e4"]}
        assert combined["position_key"] == studio.position_key(chess.Board())
        deeper = analyzer.query({**request, "predict": True, "nodes": 160_000})
        assert deeper["engine"] == [160_000] and len(engine_calls) == 2 and len(human_calls) == 1
        analyzer.query({**request, "predict": True, "clocks": {"white": 120}})
        assert len(engine_calls) == 2 and len(human_calls) == 2
    finally:
        if analyzer.timer:
            analyzer.timer.cancel()


def test_quick_scores_current_history_while_the_previous_human_policy_runs(monkeypatch):
    analyzer = Analyzer()
    started, release = Event(), Event()

    def policy(board, ratings):
        started.set()
        assert release.wait(3)
        return [], "cpu"

    def search(board, nodes, count, position):
        return {"fen": board.fen(), "position_key": position, "budget": nodes, "lines": count}

    monkeypatch.setattr(analyzer, "human_policy", policy)
    monkeypatch.setattr(analyzer, "analyze_engine", search)
    monkeypatch.setattr(analyzer, "score_forecast", lambda *_: {"v1": ["e4"]})
    request = {"root": chess.STARTING_FEN, "moves": [], "nodes": 50_000, "lines": 3, "predict": True,
               "profiles": {"white": "gukesh", "black": "sindarov"}}
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            previous = pool.submit(analyzer.query, request)
            try:
                assert started.wait(2)
                quick = analyzer.quick({"root": request["root"], "moves": ["e2e4"]})
                expected = studio.replay(request["root"], ["e2e4"])
                assert quick == {"fen": expected.fen(), "position_key": studio.position_key(expected),
                                 "budget": QUICK_NODES, "lines": 1}
                assert not previous.done()
            finally:
                release.set()
            assert previous.result(timeout=3)["v1"] == ["e4"]
    finally:
        if analyzer.timer:
            analyzer.timer.cancel()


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


def test_restarted_live_clock_recovers_verified_pgn_tags_and_keeps_first_receipt(tmp_path, monkeypatch):
    session = "live_20261204T150000_000000Z"
    log = tmp_path / session / "events.jsonl"
    log.parent.mkdir()
    pg = log.parent / "snapshot_000001.pgn"
    pg.write_text('[Round "9"]\n[White "Javokhir Sindarov"]\n[WhiteFideId "14205483"]\n'
                  '[Black "Gukesh D"]\n[BlackFideId "46616543"]\n[Result "*"]\n\n'
                  '1. e4 {[%clk 1:59:50]} e5 {[%clk 1:58:11]} 2. Nf3 {[%clk 1:59:00]} *\n', encoding="utf-8")
    moves = ["e2e4", "e7e5", "g1f3"]
    board = chess.Board()
    for uci in moves:
        board.push_uci(uci)
    candidates = [{"uci": move.uci(), "v1": 1 / board.legal_moves.count(), "dsc": 1 / board.legal_moves.count()}
                  for move in board.legal_moves]
    state = {"phase": "predicting", "round": 9, "round_id": "game9", "session": session}
    status = tmp_path / "status.json"
    atomic_write_json(status, state)
    monkeypatch.setattr(studio.scorer, "strict_scores", lambda *_: {})
    snapshot_time = "2026-12-04T15:00:10+00:00"
    for event in (
        {"type": "config", "mode": "live", "round": 9, "round_id": "game9", "poll_seconds": 15},
        {"type": "snapshot", "file": pg.name, "received_utc": snapshot_time, "sha256": sha256_file(pg)},
        {"type": "game_start", "white": "sindarov", "black": "gukesh"},
        *({"type": "skipped_already_received", "ply": ply, "actual_uci": move} for ply, move in enumerate(moves)),
        {"type": "prediction", "ply": len(moves), "player": "gukesh", "fen": board.fen(),
         "candidates": candidates, "stockfish_top5": []},
    ):
        append_jsonl_fsync(log, event)
    first = "2026-12-04T14:55:00+00:00"
    HashChainedJournal(tmp_path / "round09_receipts.jsonl").append(
        {"round_id": "game9", "ts_utc": first, "moves": moves, "result": "*"})
    live = studio.LiveGames(status, tmp_path, tmp_path).get()
    assert live["nodes"]["3"]["clocks"] == {"white": 7140, "black": 7091}
    clock = live["live_clock"]
    assert clock["side"] == "black" and clock["position_key"] == live["nodes"]["3"]["position_key"]
    assert clock["anchor_epoch"] == studio.epoch(first) and clock["last_snapshot_epoch"] == studio.epoch(snapshot_time)
    assert live["scorecard"]["records"] == []
    atomic_write_json(status, {**state, "phase": "finishing"})
    assert studio.LiveGames(status, tmp_path, tmp_path).get()["live_clock"] is None


def test_local_http_routes_authorize_board_changes_and_return_current_positions(tmp_path):
    live = studio.LiveGames(tmp_path / "status", tmp_path, tmp_path)
    with http.serve(0, live=live) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        origin = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(origin + "/api/supervisor", timeout=3) as response:
                assert json.load(response)["phase"] == "waiting"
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
