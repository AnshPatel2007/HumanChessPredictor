"""Collect target games from official monthly Lichess broadcast exports.
Run from ChessPredictor root with existing venv. Retains raw compressed archives.
No automatic training approval, date verification or deduplication.
"""
from __future__ import annotations
import hashlib
import io
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BASE = 'https://database.lichess.org/broadcast/'
ROOT = Path('data/raw/broadcasts/2025-12_2026-10_archive')
MONTHS = ['2025-12'] + [f'2026-{m:02d}' for m in range(1, 11)]
LICENSE = 'CC BY-SA 4.0 (https://database.lichess.org/#broadcasts)'


def parse_checksums(text):
    result = {}
    for line in text.splitlines():
        m = re.fullmatch(r'([0-9a-fA-F]{64})\s+\*?(lichess_db_broadcast_\d{4}-\d{2}\.pgn\.zst)', line.strip())
        if m:
            key, value = m[2], m[1].lower()
            if key in result and result[key] != value:
                raise ValueError(f'Conflicting checksum: {key}')
            result[key] = value
    return result


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def download(session, name, expected, path):
    if path.exists() and sha256(path) == expected:
        return
    temp = path.with_suffix('.part')
    with session.get(BASE + name, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with temp.open('wb') as f:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    f.write(chunk)
    if sha256(temp) != expected:
        raise ValueError(f'SHA256 mismatch for {name}; retry later')
    temp.replace(path)


def self_test():
    name = 'lichess_db_broadcast_2026-01.pgn.zst'
    h = 'a' * 64
    assert parse_checksums(f'{h}  {name}\n') == {name:h}
    assert parse_checksums(f'{h} *{name}\ninvalid') == {name:h}
    assert len(MONTHS) == 11 and MONTHS[0] == '2025-12' and MONTHS[-1] == '2026-10'


def main():
    import requests
    import zstandard as zstd
    from collect_twic import scan
    self_test()
    ROOT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers['User-Agent'] = 'ChessPredictorResearch/0.1'
    try:
        r = session.get(BASE + 'sha256sums.txt', timeout=60)
        r.raise_for_status()
        checksums = parse_checksums(r.text)
        if not checksums:
            raise RuntimeError('No recognizable official broadcast checksums')
        (ROOT / 'sha256sums.txt').write_text(r.text, encoding='utf-8')
        files, failed, stats = [], [], Counter()
        total = matched = clocks = 0
        pending = ROOT / 'target_rows.jsonl.part'
        with pending.open('w', encoding='utf-8') as out:
            for month in MONTHS:
                name = f'lichess_db_broadcast_{month}.pgn.zst'
                path = ROOT / name
                try:
                    expected = checksums.get(name)
                    if expected is None:
                        raise ValueError('Month missing from official checksum list')
                    download(session, name, expected, path)
                    # Only one month is loaded at a time. Reuse tested PGN header scanner.
                    with path.open('rb') as f, zstd.ZstdDecompressor().stream_reader(f) as reader:
                        with io.TextIOWrapper(reader, encoding='utf-8-sig', errors='strict') as text:
                            data = text.read()
                    staged = io.StringIO(); counts = Counter()
                    n, k = scan(data, {'source':'Lichess official broadcast archive',
                        'month':month, 'url':BASE+name, 'sha256':expected, 'license':LICENSE}, staged, counts)
                    del data
                    rows = staged.getvalue()
                    clock_rows = sum('[%clk' in json.loads(line)['pgn'] for line in rows.splitlines())
                    out.write(rows)
                    total += n; matched += k; clocks += clock_rows; stats.update(counts)
                    files.append({'month':month, 'url':BASE+name, 'sha256':expected,
                                  'games_scanned':n, 'target_rows':k, 'rows_with_clock_comments':clock_rows})
                    print(f'{month}: {n:,} scanned; {k} matches; {clock_rows} with clock comments', flush=True)
                except Exception as exc:
                    failed.append({'month':month,'error':str(exc)})
                    print(f'{month}: FAILED: {exc}', flush=True)
        pending.replace(ROOT / 'target_rows.jsonl')
        report = {'source':'Lichess official broadcast archive','license':LICENSE,
                  'retrieved_utc':datetime.now(timezone.utc).isoformat(), 'months_requested':MONTHS,
                  'games_scanned':total, 'target_rows':matched, 'rows_with_clock_comments':clocks,
                  'players':dict(stats), 'files':files,'failed':failed,
                  'warning':'Raw candidates only. Archive month does not establish actual game date. Validate variants, dates, identity, duplicates and clocks before training.'}
        (ROOT / 'manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if k!='files'}, indent=2))
        print('Output:', ROOT)
        if failed:
            raise SystemExit('Some months failed. Re-run to retry; verified cached archives will be reused.')
    finally:
        session.close()


if __name__ == '__main__':
    main()
