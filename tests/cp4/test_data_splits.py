from datetime import date
import hashlib

import pyarrow as pa
import pytest

from cp4.common.hashing import sha256_file
from cp4.common.io import atomic_write_json, atomic_write_parquet, atomic_write_text, read_jsonl
from cp4.data import ledger
from cp4.data.splits import assign_split, hash_bucket


def target_row(day, uncertain=False):
    return {'game_id': 'g1', 'white_target': 'gukesh', 'black_target': None,
            'white_identity': 'fide_id', 'black_identity': 'none', 'date_best': day,
            'date_uncertain': uncertain, 'broadcast_slug': 'test', 'round_number': 0,
            'format': 'classical', 'result': '1-0', 'quarantine_reason': None}


def test_partition_hash_and_target_guard_band():
    key = 'test tournament|2026'
    assert hash_bucket(key) == int(hashlib.sha256(f'cp4-split-v1|{key}'.encode()).hexdigest()[:8], 16) % 100
    assert assign_split(target_row(date(2026, 1, 6), True), set()) == 'BUFFER'
    assert assign_split(target_row(date(2026, 2, 6)), set()) == 'TGT-TEST'
    assert assign_split(target_row(date(2026, 2, 6)), {'g1'}) == 'TGT-DEV-C'
    assert assign_split(target_row(date(2026, 12, 1)), set()) == 'EXCLUDED'


def test_population_split_uses_event_month_and_late_guard_band():
    row = {**target_row(date(2026, 8, 9)), 'white_target': None, 'white_elo': 2450, 'black_elo': 2440,
           'venue': 'otb', 'dump_month': '2026-08', 'event_month': '2026-07', 'pgn_date': date(2026, 8, 9),
           'event_key': 'test|2026'}
    assert assign_split(row, set()) == 'POP-VAL'
    assert assign_split({**row, 'pgn_date': date(2026, 6, 5)}, set()) == 'BUFFER'


def test_sealed_loader_only_exposes_metadata_and_chains_access(tmp_path, monkeypatch):
    path = tmp_path / 'sealed' / 'part-000.parquet'
    manifest = tmp_path / 'manifest.json'
    anchor = tmp_path / 'split.sha256'
    journal = tmp_path / 'access.jsonl'
    monkeypatch.setattr(ledger, 'ROOT', tmp_path)
    monkeypatch.setattr(ledger, 'MANIFEST', manifest)
    monkeypatch.setattr(ledger, 'ANCHOR', anchor)
    monkeypatch.setattr(ledger, 'ACCESS_LOG', journal)
    row = {name: 'meta' for name in ledger.SEALED_METADATA}
    row.update(moves_uci=['e2e4'], clocks_s=[600], result='1-0')
    atomic_write_parquet(path, pa.Table.from_pylist([row]))
    atomic_write_json(manifest, {'splits': {'TGT-TEST': {'path': 'sealed/part-000.parquet', 'sha256': sha256_file(path)}}})
    atomic_write_text(anchor, sha256_file(manifest) + '\n')
    with pytest.raises(ledger.SealedSplitAccess):
        ledger.load_split('TGT-TEST', 'training')
    with pytest.raises(ledger.SealedSplitAccess):
        ledger.load_split('TGT-TEST', 'features', confirmatory=True, prereg=tmp_path/'unrecorded.json')
    assert ledger.load_split('TGT-TEST', 'features').columns.tolist() == ledger.SEALED_METADATA
    assert [r['purpose'] for r in read_jsonl(journal)] == ['feature_metadata']


def test_sealed_reservation_is_single_use_across_lineages(tmp_path, monkeypatch):
    journal = tmp_path / 'access.jsonl'
    monkeypatch.setattr(ledger, 'ACCESS_LOG', journal)
    specs = {'TGT-TEST': {'sha256': 'target', 'games': 21}, 'POP-TEST-A': {'sha256': 'a', 'games': 1},
             'POP-TEST-B': {'sha256': 'b', 'games': 1}}
    monkeypatch.setattr(ledger, 'read_manifest', lambda: {'splits': specs})
    ledger.reserve_sealed_usage(['TGT-TEST', 'POP-TEST-A'], model_id='one', lineage='a', prereg_sha='first')
    with pytest.raises(ledger.SealedSplitAccess):
        ledger.reserve_sealed_usage(['TGT-TEST', 'POP-TEST-B'], model_id='two', lineage='b', prereg_sha='second')
    ledger.reserve_sealed_usage(['POP-TEST-B'], model_id='two', lineage='b', prereg_sha='third')
    rows = list(read_jsonl(journal))
    assert len(rows) == 2 and rows[0]['split_sha256s'] == {'TGT-TEST': 'target', 'POP-TEST-A': 'a'}
    assert rows[1]['split_sha256s'] == {'POP-TEST-B': 'b'}
