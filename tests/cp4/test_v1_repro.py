import json

import chess
import numpy as np

from backtest_personalizer_v1 import rank
from cp4.eval.bootstrap import paired_mean_delta
from cp4.legacy.v1_det import FreshSearch, positions
from cp4.legacy.v1_model import MODEL_DIR, WEIGHTS, score


def test_twenty_cached_positions_match_legacy_predictions():
    theta = np.array(json.loads(WEIGHTS.read_bytes())['theta'])
    with (MODEL_DIR / 'recent_features.jsonl').open(encoding='utf-8') as stream:
        selected = [json.loads(line) for i, line in enumerate(stream) if i % 260 == 0][:20]
    assert len(selected) == 20
    for row in selected:
        legacy_rank, legacy_p, legacy_top, legacy_policy, legacy_order = rank(row, theta)
        order, policy, played_rank, logp = score(row, theta)
        assert legacy_rank == played_rank and legacy_top == order[0]
        np.testing.assert_array_equal(order, legacy_order)
        np.testing.assert_array_equal(policy, legacy_policy)
        assert abs(np.exp(logp) - legacy_p) < 1e-15


def test_position_generation_excludes_current_clock_and_keeps_full_history():
    game = {'white_id': 'gukesh', 'black_id': 'sindarov', 'moves_uci': ['e2e4', 'e7e5', 'g1f3'],
            'post_move_clock_seconds': [7000, 7100, 6990]}
    first, reply, next_own = positions(game)
    assert first.board.ply() == 0 and first.clock is None
    assert reply.board.ply() == 1 and reply.clock is None
    assert [move.uci() for move in next_own.board.move_stack] == ['e2e4', 'e7e5']
    assert next_own.clock == 7000 and next_own.played == 'g1f3'


def test_engine_facade_requests_a_new_game_on_every_search():
    calls = []

    class Engine:
        def analyse(self, board, limit, **kwargs):
            calls.append((board, limit, kwargs))
            return []

    engine = FreshSearch(Engine())
    board = chess.Board()
    limit = chess.engine.Limit(nodes=50_000)
    for _ in range(2):
        engine.analyse(board, limit, multipv=5)
    assert calls[0][2]['game'] is not calls[1][2]['game']
    assert all(b is board and budget is limit and args['multipv'] == 5 for b, budget, args in calls)


def test_bootstrap_pools_positions_within_sampled_games():
    result = paired_mean_delta([1, 0, 0], ['long', 'long', 'short'], resamples=1000, seed=40)
    assert result['delta'] == 1 / 3
    assert result['clusters'] == 2
    assert result['ci95'] == [0.0, 0.5]
