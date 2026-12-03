from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import subprocess
import sys
from urllib.request import urlopen

import chess
import pytest

from cp4.common import guard
from cp4.common.hashing import sha256_bytes, sha256_file, sha256_obj
from cp4.common.io import append_jsonl_fsync, atomic_write_json
from cp4.common.runrec import utc_stamp
from cp4.features import runtime
from scripts import v4_championship as app
from scripts import v4_scale_population as scaling


def pgn(number, moves="", result="*"):
    white, black = (("Gukesh D", "46616543"), ("Sindarov, Javokhir", "14205483"))
    if number % 2:
        white, black = black, white
    return (f'[Event "Championship fixture"]\n[Round "{number}.1"]\n[White "{white[0]}"]\n'
            f'[WhiteFideId "{white[1]}"]\n[Black "{black[0]}"]\n[BlackFideId "{black[1]}"]\n'
            f'[Result "{result}"]\n\n{moves} {result}\n').encode()


class ReceiptFixture:
    def __init__(self, feed):
        self.feed = feed
        self.seq = 0

    def observe(self, at, moves):
        self.seq += 1
        board = chess.Board()
        for uci in moves:
            board.push_uci(uci)
        append_jsonl_fsync(self.feed, {"type": "observation", "seq": self.seq, "ts_utc": at.isoformat(),
                                      "time_origin": "receipt", "ply": board.ply(),
                                      "fen_sha1": hashlib.sha1(board.fen().encode("ascii")).hexdigest()})
        os.utime(self.feed, (at.timestamp(), at.timestamp()))


def prediction(at, moves, best):
    board = chess.Board()
    for uci in moves:
        board.push_uci(uci)
    keys = [move.uci() for move in board.legal_moves]
    return {"type": "prediction", "utc": at.isoformat(), "ply": len(moves), "fen": board.fen(), "active": True,
            "player": "gukesh" if board.turn else "sindarov", "stockfish_top5": [{"uci": best}],
            "candidates": [{"uci": key, "san": board.san(chess.Move.from_uci(key)),
                            "v1": .7 if key == best else .3 / (len(keys) - 1)} for key in keys]}


class Log:
    def __init__(self):
        self.messages = []

    def log(self, message):
        self.messages.append(message)

    def artifact(self, *_args, **_kwargs):
        pass


def test_supervisor_preflight_cutoff_play_crash_archive_and_resume(tmp_path, monkeypatch):
    config = guard._read(guard.SCHEDULE)
    day = config["game_days"][0]
    start = app.start_time(config, day)
    now = [start - timedelta(minutes=75)]
    clock = lambda: now[0]
    monkeypatch.setattr(guard, "utc_now", clock)
    monkeypatch.setattr(runtime, "utc_now", clock)
    store, live, feed = (tmp_path / name for name in ("championship", "live", "feed"))
    monkeypatch.setattr(guard, "CHAMPIONSHIP", store)
    monkeypatch.setattr(guard, "DATA", tmp_path)
    monkeypatch.setattr(guard, "MATCH_STATE", tmp_path / "match_state.json")
    monkeypatch.setattr(guard, "LIVE_RUNS", live)
    monkeypatch.setattr(app, "STATE", store)
    monkeypatch.setattr(app, "DATA", tmp_path)
    monkeypatch.setattr(app.Championship, "record_completion", lambda *_: None)
    monkeypatch.setattr(app.archive, "RAW", tmp_path / "raw")
    monkeypatch.setattr(app.archive, "MATCH_LOCK", tmp_path / "archive.lock")
    monkeypatch.setattr(app.scorer, "CONFIGS", tmp_path)
    monkeypatch.setattr(app.scorer, "DATA", tmp_path)
    monkeypatch.setattr(app.scorer, "LIVE_RUNS", live)
    monkeypatch.setattr(app.scorer, "FEED", feed)
    atomic_write_json(store / "enabled.json", {"fixture": True})
    old_pgn = app.archive.RAW / "round07.pgn"
    old_pgn.parent.mkdir()
    old_pgn.write_bytes(pgn(7, "1. e4", "1/2-1/2"))
    before = {"before_round": {"7": {"gukesh": 2.0, "sindarov": 4.0}}, "results": {}, "sources": {}}
    monkeypatch.setattr(app.archive, "starting_state", lambda _: json.loads(json.dumps(before)))
    state = json.loads(json.dumps(before))
    old_day = config["completed_rounds_at_handoff"][-1]
    app.archive.record_result(state, 7, app.local.verify_pgn(old_pgn.read_bytes(), old_day),
                              {"pgn": str(old_pgn), "sha256": sha256_file(old_pgn),
                               "url": app.local.PGN.format(old_day["round_id"])})
    atomic_write_json(guard.MATCH_STATE, state)
    score_before = state["before_round"]["8"]
    record = {"round_id": day["round_id"], "score_before": score_before,
              "pipeline": {"weights_sha256": "fixture-weights", "code": {app.local.PREDICTOR: "fixture-code"}}}
    record["pipeline_sha256"] = sha256_obj(record["pipeline"])
    monkeypatch.setattr(app, "verify_freeze", lambda *args: (record, "fixture-commit", True))
    monkeypatch.setattr(app.scorer, "eligible_freeze", lambda *_args: (record, "fixture-commit"))
    broadcast = f"{app.local.BROADCAST}/game-8/{day['round_id']}"
    metadata = {"rounds": [{"id": day["round_id"], "name": "Game 8", "url": broadcast,
                            "startsAt": int(start.timestamp() * 1_000)}]}
    current_pgn = [pgn(8)]
    monkeypatch.setattr(app.local, "get_public", lambda _, url: json.dumps(metadata).encode() if url == broadcast else current_pgn[0])
    queue = app.local.Process(101, 0, now[0], app.local.TRAINER, ())
    worker = app.local.Process(102, 101, now[0], app.local.TRAINER, ("--worker-pin", "fixture"))
    children = []
    active = [queue, worker]
    spawned = []
    monkeypatch.setattr(app.local, "inventory", lambda: active[:])

    def spawn(script, args, _):
        assert script == app.local.PREDICTOR
        child = subprocess.Popen([sys.executable, "-B", "-c", "import time; time.sleep(30)"])
        children.append(child)
        process = app.local.Process(child.pid, 0, now[0], script, args)
        active.append(process)
        spawned.append(process)
        return child

    monkeypatch.setattr(app.local, "launch", spawn)
    supervisor = app.Championship(Log(), object(), clock=clock)

    def tick(at):
        now[0] = at
        return supervisor.tick(config, at)

    def open_session(at, slug):
        path = live / f"live_{utc_stamp(at)}" / "events.jsonl"
        sidecar = ReceiptFixture(feed / f"{slug}.jsonl")
        append_jsonl_fsync(path, {"type": "config", "mode": "live", "round": 8, "round_id": day["round_id"],
                                 "weights_sha256": "fixture-weights"})
        append_jsonl_fsync(path, {"type": "context_config", "script_sha256": "fixture-code", "score_before": [2.5, 4.5],
                                 "feed_journal": str(sidecar.feed)})
        append_jsonl_fsync(path, {"type": "game_start", "white": "gukesh", "black": "sindarov"})
        return path, sidecar

    def stop_child():
        active.remove(spawned[-1])
        children[-1].terminate()
        children[-1].wait(timeout=5)

    dashboard = app.local.serve_dashboard(0, supervisor.status, live)
    try:
        assert tick(now[0])["phase"] == "preflight passed"
        window = scaling.ScaleWindow({"minimum_free_gib": 0})
        cutoff = start - timedelta(minutes=45)
        now[0] = cutoff
        with pytest.raises(guard.HeavyWindowClosed):
            window.check()
        checkpoint = tmp_path / "latest.json"
        atomic_write_json(checkpoint, {"completed_epoch": 6})
        assert tick(start - timedelta(minutes=35))["phase"] == "waiting for V4 checkpoints"
        assert not spawned
        active.remove(worker)
        assert tick(now[0])["phase"] == "starting predictor" and spawned[0].started < start
        assert len(spawned) == 1
        first, first_feed = open_session(now[0], "first")
        first_feed.observe(start, [])
        append_jsonl_fsync(first, prediction(start + timedelta(seconds=1), [], "e2e4"))
        assert tick(start + timedelta(seconds=2))["phase"] == "predicting"
        address = f"http://127.0.0.1:{dashboard.server_port}"
        with urlopen(address + "/api/state?run=current", timeout=2) as response:
            view = json.load(response)
        assert view["config"]["round_id"] == day["round_id"] and view["positions"][0]["ply"] == 0
        active.append(app.local.Process(104, 0, now[0], app.local.PREDICTOR,
                                       app.process_args({**day, "round_id": "conflict"}, score_before)))
        monkeypatch.setattr(app.local, "terminate", lambda _: None)
        assert tick(start + timedelta(seconds=3))["phase"] == "blocked"
        active.pop()
        first_feed.observe(start + timedelta(seconds=12), ["e2e4", "e7e5"])
        stop_child()
        current_pgn[0] = pgn(8, "1. e4 e5")
        restarted_at = start + timedelta(seconds=15)
        assert tick(restarted_at)["phase"] == "starting predictor"
        second, second_feed = open_session(restarted_at, "second")
        second_feed.observe(restarted_at, ["e2e4"])
        append_jsonl_fsync(second, prediction(restarted_at + timedelta(seconds=1), ["e2e4"], "e7e5"))
        second_feed.observe(restarted_at + timedelta(seconds=2), ["e2e4", "e7e5"])
        append_jsonl_fsync(second, prediction(restarted_at + timedelta(seconds=3), ["e2e4", "e7e5"], "g1f3"))
        assert tick(restarted_at + timedelta(seconds=4))["phase"] == "predicting"
        final_at = start + timedelta(minutes=4)
        current_pgn[0] = pgn(8, "1. e4 e5 2. Nf3", "1/2-1/2")
        second_feed.observe(final_at, ["e2e4", "e7e5", "g1f3"])
        assert tick(final_at)["phase"] == "finishing"
        assert guard.in_blackout(final_at) and scaling.unfinished_game(final_at) == day
        atomic_write_json(second.parent / "live_report.json",
                          {"status": "finished", "context_extension": {"observed_final_result": "1/2-1/2"}})
        stop_child()
        assert tick(final_at + timedelta(seconds=2))["phase"] == "game completed"
        result = guard._read(tmp_path / "reports/v3_live_round08.json")
        assert [row["ply"] for row in result["predictions"]] == [0, 2]
        assert result["prediction_counts"]["previously_received"] == 1 and result["metrics"]["hits"] == 2
        assert guard._read(guard.MATCH_STATE)["before_round"]["9"] == {"gukesh": 3.0, "sindarov": 5.0}
        assert not guard.in_blackout(now[0]) and scaling.unfinished_game(now[0]) is None
        scaling.ScaleWindow({"minimum_free_gib": 0}).check()
        assert guard._read(checkpoint) == {"completed_epoch": 6}
        assert len(spawned) == 2
    finally:
        dashboard.shutdown()
        dashboard.server_close()
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)
