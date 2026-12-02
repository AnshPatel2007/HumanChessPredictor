from datetime import datetime, timedelta, timezone
import hashlib

import chess
import pytest

from cp4.eval.v3_live import score, summarize
from cp4.legacy.v3_freeze import scheduled_round


BASE = datetime(2026, 12, 3, 14, tzinfo=timezone.utc)
GAME = {'white': 'gukesh', 'black': 'sindarov', 'moves': ['e2e4', 'e7e5']}


def observation(board, seq, when):
    return {'type': 'observation', 'seq': seq, 'ts_utc': (BASE + timedelta(seconds=when)).isoformat(),
            'time_origin': 'receipt', 'ply': board.ply(), 'fen_sha1': hashlib.sha1(board.fen().encode()).hexdigest()}


def prediction(board, when):
    moves = [move.uci() for move in board.legal_moves]
    return {'type': 'prediction', 'utc': (BASE + timedelta(seconds=when)).isoformat(),
            'fen': board.fen(), 'ply': board.ply(), 'player': 'gukesh', 'active': True,
            'candidates': [{'uci': move, 'v1': .5 if move == 'e2e4' else .5/(len(moves)-1)} for move in moves]}


def test_strict_game_scores_only_the_commit_before_next_receipt():
    initial = chess.Board()
    reply = initial.copy()
    reply.push_uci('e2e4')
    feed = [observation(initial, 1, 0), observation(reply, 2, 10)]
    forecasts = [prediction(initial, 5), prediction(initial, 10), prediction(initial, 11)]
    rows, status = score(forecasts, feed, GAME)
    assert status == {'scored': 1, 'stale': 2}
    assert len(rows) == 1 and rows[0]['hit'] and rows[0]['ply'] == 0
    assert summarize(rows)['wilson_95'] == pytest.approx([0.2065493144, 1])


def test_strict_scoring_rejects_missing_and_invalid_receipt_evidence():
    board = chess.Board()
    priors = [prediction(board, 5)]
    assert score(priors, [], GAME)[1] == {'unverified_position': 1}
    current = observation(board, 1, 0)
    assert score(priors, [current], GAME)[1] == {'unverified_reveal': 1}
    with pytest.raises(ValueError):
        score(priors, [{**current, 'seq': 2}], GAME)


def test_round_eight_freeze_uses_verified_time_and_broadcast():
    entry, start = scheduled_round(8)
    assert entry['round_id'] == 'K9grUNXr' and start == BASE
