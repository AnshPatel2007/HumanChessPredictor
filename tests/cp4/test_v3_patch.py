from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import chess
import pytest

import chess_dashboard_v3 as dashboard
import live_spectator_unified as unified
from analyze_match_pressure import before_round
from backtest_personalizer_v1 import holdout_rows


def test_explicit_round_seven_matches_preserved_standings():
    _, _, state = unified.wrapper_args(['--live', '--round', '7', '--score-gukesh', '2', '--score-sindarov', '4'])
    assert state == before_round(holdout_rows(), 7) == (4, 8, 8)


@pytest.mark.parametrize('scores', [[], ['--score-gukesh', '2.5'],
                                   ['--score-gukesh', '2.25', '--score-sindarov', '4.75'],
                                   ['--score-gukesh', '-0.5', '--score-sindarov', '7.5'],
                                   ['--score-gukesh', '2.5', '--score-sindarov', '4'],
                                   ['--score-gukesh', 'nan', '--score-sindarov', '4.5'],
                                   ['--score-gukesh', 'inf', '--score-sindarov', '4.5']])
def test_invalid_scores_exit_with_cli_status(scores):
    with pytest.raises(SystemExit) as error:
        unified.wrapper_args(['--live', '--round', '8', '--round-id', 'K9grUNXr', *scores])
    assert error.value.code == 2


def test_round_14_is_classical_and_round_15_is_rejected():
    options = ['--live', '--round-id', 'MDkKXuQD', '--score-gukesh', '6', '--score-sindarov', '7']
    assert unified.wrapper_args(['--round', '14', *options])[2] == (12, 14, 1)
    with pytest.raises(SystemExit) as error:
        unified.wrapper_args(['--round', '15', *options])
    assert error.value.code == 2


def test_later_round_requires_round_id():
    with pytest.raises(SystemExit) as error:
        unified.wrapper_args(['--live', '--round', '8', '--score-gukesh', '2.5', '--score-sindarov', '4.5'])
    assert error.value.code == 2


def test_wrapper_delegates_check_feed_without_starting_live(monkeypatch):
    argv = [unified.__file__, '--live', '--round', '8', '--round-id', 'K9grUNXr',
            '--score-gukesh=2.5', '--score-sindarov', '4.5', '--check-feed']
    filtered = argv[:1] + argv[2:6] + ['--check-feed']
    monkeypatch.setattr(unified.sys, 'argv', argv)
    monkeypatch.setattr(unified.live, 'main', lambda: unified.sys.argv.copy())
    original_fetch = unified.live.fetch
    assert unified.main() == filtered
    assert unified.sys.argv is argv
    assert unified.live.fetch is original_fetch


def sample_game():
    return (b'[Event "Live fixture"]\n[White "Gukesh D"]\n[Black "Sindarov, Javokhir"]\n'
            b'[WhiteFideId "46616543"]\n[BlackFideId "14205483"]\n[WhiteElo "2710"]\n'
            b'[BlackElo "2782"]\n[Round "8.1"]\n[Result "*"]\n\n'
            b'1. e4 {[%clk 1:59:00]} e5 {[%clk 1:58:00]} *\n')


def test_feed_sidecar_logs_internal_errors_gap_and_unique_observation(tmp_path, monkeypatch):
    monotonic = [0.0]
    now = datetime(2026, 12, 3, 14, tzinfo=timezone.utc)
    monkeypatch.setattr(unified.live.time, 'sleep', lambda seconds: monotonic.__setitem__(0, monotonic[0] + seconds))
    path = tmp_path / 'feed.jsonl'
    journal = unified.FeedJournal(path, 8, 15,
                                 now=lambda: now + timedelta(seconds=monotonic[0]),
                                 monotonic=lambda: monotonic[0])
    raw = sample_game()

    def get(url, **kwargs):
        assert kwargs['headers']['User-Agent'] == unified.USER_AGENT
        result = next(responses)
        monotonic[0] += 0.4
        if isinstance(result, Exception):
            raise result
        return result

    success = SimpleNamespace(status_code=200, headers={}, content=raw, raise_for_status=lambda: None)
    limited = SimpleNamespace(status_code=429, headers={'Retry-After': '60'}, content=b'limited')
    responses = iter([OSError('x' * 600), limited, success, success])
    fetch = unified.observed_fetch(unified.live.fetch, journal)
    session = SimpleNamespace(get=get)
    assert fetch(session, 'K9grUNXr') is raw
    assert fetch(session, 'K9grUNXr') is raw
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row['type'] for row in rows] == ['fetch_error', 'fetch_error', 'gap', 'fetch_ok', 'observation', 'fetch_ok']
    assert [row['seq'] for row in rows] == list(range(1, 7))
    assert all(row['time_origin'] == 'receipt' for row in rows)
    assert len(rows[0]['error']) == 500
    assert rows[1]['http_status'] == 429
    assert rows[2]['gap_s'] == pytest.approx(60.4)
    assert rows[3]['bytes'] == len(raw) and rows[3]['duration_s'] == pytest.approx(.4)
    assert rows[4]['ts_utc'] == rows[3]['ts_utc']
    assert rows[4]['ply'] == 2 and rows[4]['last_san'] == 'e5'
    assert rows[4]['clk_white'] == 7140 and rows[4]['clk_black'] == 7080
    board = chess.Board()
    board.push_san('e4'); board.push_san('e5')
    assert rows[4]['fen_sha1'] == unified.hashlib.sha1(board.fen().encode('ascii')).hexdigest()


def test_sidecar_failure_never_changes_fetch_return_or_exception(tmp_path, monkeypatch, capsys):
    journal = unified.FeedJournal(tmp_path / 'feed.jsonl', 8, 15)

    def fail(*args, **kwargs):
        raise OSError('sidecar disk fixture')

    monkeypatch.setattr(journal, 'append', fail)
    raw = sample_game()
    response = SimpleNamespace(status_code=200, content=raw)
    session = SimpleNamespace(get=lambda *_args, **_kwargs: response)
    assert unified.observed_fetch(lambda s, _r: s.get('url').content, journal)(session, 'K9grUNXr') is raw
    assert 'sidecar disk fixture' in capsys.readouterr().err

    failure = RuntimeError('original failure')

    def broken_get(*args, **kwargs):
        raise failure

    session.get = broken_get
    with pytest.raises(RuntimeError) as error:
        unified.observed_fetch(lambda s, _r: s.get('url'), journal)(session, 'K9grUNXr')
    assert error.value is failure


def test_dashboard_prefers_newest_live_run_and_keeps_explicit_selection(tmp_path):
    names = ['live_20261201T140000_000000Z', 'live_20261202T140000_000000Z',
             'simulation_20261203T140000_000000Z']
    journals = [tmp_path / name / 'events.jsonl' for name in names]
    for journal in journals:
        journal.parent.mkdir()
        journal.touch()
    assert list(dashboard.journal_runs(tmp_path)) == [names[1], names[0], names[2]]
    assert dashboard.journal_runs(tmp_path, journals[2]) == {names[2]: journals[2]}
    for journal in journals[:2]:
        journal.unlink()
    assert list(dashboard.journal_runs(tmp_path)) == names[2:]
