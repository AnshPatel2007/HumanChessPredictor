from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest

from cp4.common import guard
from cp4.common.hashing import canonical_json, sha256_file, sha256_obj
from cp4.common.io import atomic_path, atomic_write_json, atomic_write_parquet, atomic_write_text, read_jsonl
from cp4.common.journal import HashChainedJournal, InvalidJournal
from cp4.common import runrec
from cp4.common.runrec import RunRecord


def test_atomic_replace_and_recovery(tmp_path):
    path = tmp_path / 'subdir' / 'output.txt'
    atomic_write_text(path, 'Café\n')
    with pytest.raises(RuntimeError):
        with atomic_path(path) as temporary:
            temporary.write_bytes(b'uncommitted')
            raise RuntimeError('fixture')
    assert path.read_bytes() == 'Café\n'.encode('utf-8')
    assert list(path.parent.iterdir()) == [path]
    atomic_write_json(path, {'completed': True})
    assert json.loads(path.read_bytes()) == {'completed': True}


def test_atomic_parquet(tmp_path):
    import pyarrow as arrow
    import pyarrow.parquet as parquet

    path = tmp_path / 'features.parquet'
    data = arrow.table({'pos_id': ['a:1', 'b:2'], 'prob': [0.1, 0.2]})
    atomic_write_parquet(path, data)
    assert parquet.read_table(path).equals(data)


def test_canonical_json_stability_and_nonfinite_rejection():
    left, right = {'z': ['é', 1.5], 'a': 3}, {'a': 3, 'z': ['é', 1.5]}
    assert canonical_json(left) == '{"a":3,"z":["é",1.5]}'.encode()
    assert sha256_obj(left) == sha256_obj(right)
    with pytest.raises(ValueError):
        canonical_json({'x': float('nan')})


def test_journal_tamper_and_torn_tail(tmp_path):
    path = tmp_path / 'events.jsonl'
    journal = HashChainedJournal(path)
    first = journal.append({'event': 'start'})
    second = journal.append({'event': 'end'})
    assert first['prev_sha256'] is None and first['seq'] == 1
    assert second['seq'] == 2 and second['prev_sha256'] == first['sha256']
    assert journal.verify(path) == (True, None)
    original = path.read_bytes()
    path.write_bytes(original.replace(b'"start"', b'"wrong"'))
    assert journal.verify(path) == (False, 1)
    with pytest.raises(InvalidJournal):
        journal.append({'event': 'never'})
    path.write_bytes(original[:-1])
    assert journal.verify(path) == (False, 2)


def test_journal_concurrent_writers_share_the_chain(tmp_path):
    path = tmp_path / 'events.jsonl'

    def append(n):
        return HashChainedJournal(path).append({'event': n})

    with ThreadPoolExecutor(max_workers=3) as executor:
        rows = list(executor.map(append, range(6)))
    assert {row['seq'] for row in rows} == set(range(1, 7))
    assert HashChainedJournal.verify(path) == (True, None)


@pytest.fixture
def schedule(tmp_path, monkeypatch):
    path = tmp_path / 'schedule.json'
    path.write_bytes(guard.SCHEDULE.read_bytes())
    state = tmp_path / 'match_state.json'
    live_runs = tmp_path / 'live'
    overrides = tmp_path / 'overrides.jsonl'
    monkeypatch.setattr(guard, 'SCHEDULE', path)
    monkeypatch.setattr(guard, 'MATCH_STATE', state)
    monkeypatch.setattr(guard, 'LIVE_RUNS', live_runs)
    monkeypatch.setattr(guard, 'OVERRIDE_LOG', overrides)
    monkeypatch.setattr(guard, 'CHAMPIONSHIP', tmp_path / 'championship')
    return state, live_runs, overrides


def test_guard_game_day_deadline_and_override(schedule):
    _, _, overrides = schedule
    day_start = datetime(2026, 12, 3, 13, 30, tzinfo=timezone.utc)
    assert guard.is_game_day(day_start)
    assert guard.stop_deadline(day_start) == day_start - timedelta(minutes=15)
    assert not guard.in_blackout(day_start - timedelta(seconds=1))
    assert guard.in_blackout(day_start)
    with pytest.raises(guard.HeavyWindowClosed):
        guard.require_heavy_window(day_start)
    guard.require_heavy_window(day_start, override_window='Test exception')
    assert list(read_jsonl(overrides)) == [{'utc': day_start.isoformat(), 'reason': 'Test exception'}]
    rest = day_start + timedelta(days=2)
    assert not guard.is_game_day(rest) and not guard.in_blackout(rest)
    assert guard.stop_deadline(rest) == rest + timedelta(days=1, minutes=-15)


def test_guard_requires_both_matching_final_report_and_result(schedule):
    state, live_runs, _ = schedule
    game_time = datetime(2026, 12, 3, 16, tzinfo=timezone.utc)
    report = live_runs / 'live_test' / 'live_report.json'
    result = '1/2-1/2'
    atomic_write_json(state, {'results': {'8': {'result': result}}})
    assert guard.in_blackout(game_time)
    atomic_write_json(report, {'status': 'finished', 'context_extension': {'observed_final_result': result}})
    config = {'type': 'config', 'mode': 'live', 'round_id': 'WrongOne', 'round': 8}
    atomic_write_text(report.with_name('events.jsonl'), json.dumps(config) + '\n')
    assert guard.in_blackout(game_time)
    atomic_write_text(report.with_name('events.jsonl'), json.dumps({**config, 'round_id': 'K9grUNXr'}) + '\n')
    assert not guard.in_blackout(game_time)


def test_clinch_cancels_future_classical_games_and_tiebreak(schedule):
    state, _, _ = schedule
    atomic_write_json(state, {'before_round': {'13': {'gukesh': 4.5, 'sindarov': 7.5}}})
    for day in (10, 11, 12):
        noon = datetime(2026, 12, day, 18, tzinfo=timezone.utc)
        assert not guard.is_game_day(noon) and guard.stop_deadline(noon) is None


def test_run_record_captures_failure_artifact_and_log(tmp_path):
    artifact = tmp_path / 'result.json'
    atomic_write_json(artifact, {'kept': True})
    with pytest.raises(RuntimeError, match='fixture failure'):
        with RunRecord(Path(__file__), {'case': 'fixture'}, root=tmp_path) as run:
            run.artifact(artifact)
            run.log('Kept partial output')
            raise RuntimeError('fixture failure')
    result = json.loads((run.path / 'run.json').read_bytes())
    assert result['status'] == 'failed' and result['end_utc']
    assert result['output_sha256'] == {'result.json': sha256_file(artifact)}
    assert 'Kept partial output' in (run.path / 'run.log').read_text(encoding='utf-8')


def test_run_records_with_the_same_timestamp_remain_distinct(tmp_path, monkeypatch):
    monkeypatch.setattr(runrec, 'utc_now', lambda: datetime(2026, 12, 2, 18, tzinfo=timezone.utc))
    with RunRecord(Path(__file__), {'trial': 1}, root=tmp_path) as a:
        with RunRecord(Path(__file__), {'trial': 2}, root=tmp_path) as b:
            assert a.path != b.path
    assert json.loads((a.path / 'run.json').read_bytes())['config'] == {'trial': 1}
    assert json.loads((b.path / 'run.json').read_bytes())['config'] == {'trial': 2}
