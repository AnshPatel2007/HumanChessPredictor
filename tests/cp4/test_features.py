from concurrent.futures import Future
from datetime import date
from types import SimpleNamespace

import chess
import numpy as np
import pytest

from cp4.data.ledger import SealedSplitAccess, open_batches
from cp4.features import assemble, candidates, featurize, positions, runtime, store
from cp4.features import engine as engine_work
from cp4.features.repertoire import Repertoire


SETTINGS = {"dsc_topk": 1, "dsc_min_p": .25, "k_max": 3}


def test_clock_and_samples_use_only_observed_prefix():
    schedule = [{"moves": 40, "seconds": 7200, "increment": 0}, {"moves": None, "seconds": 1800, "increment": 30}]
    clock = positions.ClockHistory(schedule)
    for ply in range(78):
        clock.observe(ply, 7190 - (ply // 2) * 10)
    current = clock.before(78)
    assert current["moves_to_control"] == 1
    assert current["clock_mover_s"] == 6810
    clock.observe(78, 8600)
    clock.observe(79, 8600)
    assert clock.before(80)["moves_to_control"] is None
    assert clock.before(80)["own_think_s"] == 10
    clock.observe(80, 8631)
    assert clock.before(82)["own_think_s"] == 0
    clock.observe(82, 9500)
    assert clock.before(83)["clock_missing"]
    assert current["clock_missing"] is False


def test_repertoire_excludes_same_day_future_and_uncertain_dates():
    def row(day, move, *, uncertain=False, fmt="classical", player="p", event="e"):
        return dict(epd="epd", date=date.fromisoformat(day), player=player, move=move, format=fmt,
                    elite=True, event=event, uncertain=uncertain)

    book = Repertoire([row("2026-03-01", "a", uncertain=True), row("2026-03-02", "b", uncertain=True),
                       row("2026-03-29", "c", fmt="rapid"), row("2026-03-31", "d"), row("2026-04-01", "e"),
                       row("2026-03-30", "f", player="other", event="another")])
    own, elite, match = book.counts("epd", "p", "e", date(2026, 3, 31))
    assert own == match == {"a": 1, "c": .5}
    assert elite == {"a": 1, "c": .5, "f": 1}


def test_candidate_union_and_other_target_alignment():
    row = {"history": [], "ply": 0, "white_elo": 2600, "black_elo": 2650, "format": "classical", "date": "2026-08-19",
           "player": "p", "event_key": "e", "split": "POP-VAL", "game_id": "g", "pos_id": "g:0", "forced": False,
           "in_dsc_window": True, "target": None, "played": "d2d4", "match_games_left": None, "match_score_diff": None,
           **positions.ClockHistory(None).before(0)}
    legal = sorted(move.uci() for move in chess.Board().legal_moves)
    p = {move: .6 if move == "e2e4" else .4 / 19 for move in legal}
    raw = {"moves": legal, "logp": np.log([p[move] for move in legal]).tolist(), "root": [], "shallow": [],
           "cand": [], "cand_moves": ["e2e4"], "failed": False}
    assert candidates.candidate_moves(raw, SETTINGS, root=[{"move": "b1c3"}]) == ["b1c3", "e2e4"]
    arrays = {name: np.zeros(shape, dtype=dtype) for name, (dtype, shape) in assemble.sizes(1, 3, 20).items()}
    a = assemble.encode_row(arrays, 0, row, raw, Repertoire([]), SETTINGS, "shared_dsc_only", "full")
    assert arrays["y"][0] == 3
    assert a["legal_moves"][arrays["y_legal"][0]] == "d2d4"
    assert np.exp(arrays["other_logmass"][0]) == pytest.approx(.4)
    original = arrays["X"].copy()
    row["played"] = "e2e4"
    assemble.encode_row(arrays, 0, row, raw, Repertoire([]), SETTINGS, "shared_dsc_only", "full")
    assert np.array_equal(arrays["X"], original)
    assert arrays["y"][0] == 0
    raw["cand_moves"] = legal
    assert featurize.inputs(row, raw, Repertoire([]), SETTINGS, "shared_dsc_only", "full")[5] == -np.inf


def test_forced_sample_flag_and_checkpoint_integrity(tmp_path):
    board = chess.Board("8/8/8/8/8/1kq5/8/K7 w - - 0 1")
    assert board.legal_moves.count() == 1 and not positions.has_choice(board)
    path = tmp_path / "policy.parquet"
    sample = [{"pos_id": "g:0", "moves": ["e2e4"], "logp": [0.0], "wdl": [.2, .5, .3]}]
    assert store.verified(path, {"input": "a"}) is None
    store.write_rows(path, sample, store.POLICY_SCHEMA, {"input": "a"})
    assert store.read_rows(path, {"input": "a"})[0]["moves"] == ["e2e4"]
    with pytest.raises(ValueError, match="inputs changed"):
        store.read_rows(path, {"input": "b"})
    with path.open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="hash"):
        store.read_rows(path, {"input": "a"})


def test_feature_loader_never_exposes_sealed_moves():
    for split in ("POP-TEST-A", "TGT-TEST", "POSTWIN-RESERVE", "WCC-PROSPECTIVE"):
        with pytest.raises(SealedSplitAccess):
            next(open_batches(split, ["moves_uci"]))


def test_expired_position_restarts_only_its_engine(monkeypatch, tmp_path):
    launched = []

    class Engine:
        options = {}

        def __init__(self):
            self.returncode = Future()
            self.closed = False

        def configure(self, _):
            pass

        def ping(self):
            pass

        def close(self):
            self.closed = True
            self.returncode.set_result(0)

    def spawn(*_, **__):
        new = Engine()
        launched.append(new)
        return new

    def search(process, *_):
        if process is launched[0]:
            raise TimeoutError("first position exceeded UCI timeout")
        return [{"move": "e2e4", "nodes": 20}]

    monkeypatch.setattr(engine_work.chess.engine.SimpleEngine, "popen_uci", spawn)
    monkeypatch.setattr(engine_work, "search", search)
    monkeypatch.setattr(engine_work, "_one_candidate", lambda _, board, move, nodes: {"move": move, "nodes": nodes})
    work = engine_work.Worker(tmp_path / "fixture.exe", {"task_timeout_s": 120, "threads": 1, "hash_mb": 64,
                                                         "shallow_depth": 6, "shallow_multipv": 5,
                                                         "candidate_settings": SETTINGS})
    moves = sorted(move.uci() for move in chess.Board().legal_moves)
    prior = {"moves": moves, "logp": [-.1 if move == "e2e4" else -5 for move in moves]}
    recipe = {"root_nodes": 50, "root_multipv": 1, "candidate_nodes": 30}
    actual = work.analyze({"pos_id": "g:0", "history": []}, prior, recipe, "shared_dsc_only", None)
    assert len(launched) == 2 and launched[0].closed and not launched[1].closed
    assert not actual["failed"] and actual["cand_moves"] == ["e2e4"]
    work.close()
    assert launched[1].closed


def test_busy_dashboard_file_cannot_interrupt_training(monkeypatch, tmp_path):
    def blocked(*_):
        raise PermissionError("status file is open for reading")

    with monkeypatch.context() as patch:
        patch.setattr(runtime, "atomic_write_json", blocked)
        progress = runtime.Progress(SimpleNamespace(path=tmp_path), "training", total=100)
        progress.write(force=True, processed=75)
        assert progress.row["processed"] == 75
    progress.write(force=True, checkpointed=75)
    assert '"checkpointed": 75' in progress.path.read_text(encoding="utf-8")
