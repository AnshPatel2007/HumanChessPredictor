"""Phase 2A: acquire and extract target-player rows from Lichess's public dataset.
Run from the ChessPredictor project root. Raw files are retained for reproducibility.
No training or deduplication is performed here.
"""
from __future__ import annotations
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

REPO = 'Lichess/tournament-chess-games'
ROOT = Path('data') / 'raw' / 'lichess'
PLAYERS = {
    'gukesh': ('46616543', {'gukesh', 'gukesh d', 'd gukesh', 'gukesh dommaraju', 'dommaraju gukesh', 'dommaraju d gukesh'}),
    'sindarov': ('14205483', {'sindarov javokhir', 'javokhir sindarov', 'sindarov j', 'j sindarov', 'sindarov javohir', 'javohir sindarov', 'sindarov javokhirbek', 'javokhirbek sindarov'}),
}


def normalize(value):
    value = unicodedata.normalize('NFKD', str(value or '')).casefold()
    value = ''.join(c for c in value if not unicodedata.combining(c))
    return ' '.join(re.findall(r'[a-z0-9]+', value))


def fide_id(value):
    match = re.search(r'(\d+)(?:/)?$', str(value or '').strip())
    return match.group(1) if match else None


def identify(name, value):
    fid = fide_id(value)
    for player, (target_id, aliases) in PLAYERS.items():
        if fid == target_id:
            return player, 'fide_id'
        if not fid and normalize(name) in aliases:
            return player, 'name_only'
    return None, None


def self_test():
    assert identify('Gukesh, D', None) == ('gukesh', 'name_only')
    assert identify('Other name', 'https://ratings.fide.com/profile/46616543') == ('gukesh', 'fide_id')
    assert identify('Sindarov, Javokhir', 14205483) == ('sindarov', 'fide_id')
    assert identify('Sindarov, Javokhir', '12345') == (None, None)
    assert identify('Sindarov, Another', None) == (None, None)
    assert identify('Dommaraju Gukesh', None) == ('gukesh', 'name_only')
    print('Identity-matching tests passed.')


def main():
    import requests
    import pyarrow.parquet as pq
    from tqdm import tqdm
    ROOT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers['User-Agent'] = 'ChessPredictorResearch/0.1'
    response = session.get(f'https://huggingface.co/api/datasets/{REPO}', timeout=60)
    response.raise_for_status()
    metadata = response.json()
    revision = metadata['sha']
    files = sorted(s['rfilename'] for s in metadata['siblings'] if s['rfilename'].startswith('data/') and s['rfilename'].endswith('.parquet'))
    if not files:
        raise RuntimeError('No Parquet files found; check dataset layout before continuing.')
    snapshot = ROOT / revision
    snapshot.mkdir(exist_ok=True)
    print(f'Dataset revision: {revision}\nParquet files: {len(files)}')
    records = snapshot / 'target_rows.jsonl'
    partial = records.with_suffix('.jsonl.part')
    stats = {p: {'rows': 0, 'with_clock_comments': 0, 'name_only': 0, 'dates': Counter(), 'variants': Counter(), 'results': Counter()} for p in PLAYERS}
    source_files = []
    scanned = matched = 0
    with partial.open('w', encoding='utf-8') as out:
        for i, remote in enumerate(files, 1):
            local = snapshot / remote
            local.parent.mkdir(parents=True, exist_ok=True)
            url = f'https://huggingface.co/datasets/{REPO}/resolve/{revision}/{quote(remote, safe="/")}'
            if not local.exists():
                temp = local.with_suffix('.parquet.part')
                with session.get(url, stream=True, timeout=(30, 180)) as r:
                    r.raise_for_status()
                    total = int(r.headers.get('Content-Length', 0)) or None
                    with temp.open('wb') as f, tqdm(total=total, unit='B', unit_scale=True, desc=f'Download {i}/{len(files)}') as bar:
                        for chunk in r.iter_content(1024 * 1024):
                            if chunk:
                                f.write(chunk)
                                bar.update(len(chunk))
                    if total and temp.stat().st_size != total:
                        raise IOError(f'Incomplete download: {remote}')
                temp.replace(local)
            print(f'[{i}/{len(files)}] Scanning {remote}')
            pf = pq.ParquetFile(local)
            required = {'White', 'Black', 'WhiteFideId', 'BlackFideId', 'movetext', 'UTCDate'}
            missing = required - set(pf.schema_arrow.names)
            if missing:
                raise RuntimeError(f'Missing columns in {remote}: {missing}')
            digest = hashlib.sha256()
            with local.open('rb') as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b''):
                    digest.update(chunk)
            file_rows = file_matches = 0
            for batch in pf.iter_batches(batch_size=2048):
                for row in batch.to_pylist():
                    row_index = file_rows
                    file_rows += 1
                    found = {}
                    for side in ('White', 'Black'):
                        player, method = identify(row[side], row[side + 'FideId'])
                        if player:
                            found[player] = {'color': side.lower(), 'match_method': method}
                    if not found:
                        continue
                    file_matches += 1
                    row['_source'] = {'dataset': REPO, 'revision': revision, 'file': remote, 'row_index': row_index}
                    row['_players'] = found
                    out.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
                    for player, info in found.items():
                        s = stats[player]
                        s['rows'] += 1
                        s['with_clock_comments'] += int('[%clk' in (row.get('movetext') or ''))
                        s['name_only'] += int(info['match_method'] == 'name_only')
                        s['dates'][str(row.get('UTCDate') or 'unknown')] += 1
                        s['variants'][str(row.get('Variant') or 'unknown')] += 1
                        s['results'][str(row.get('Result') or 'unknown')] += 1
            scanned += file_rows
            matched += file_matches
            source_files.append({'file': remote, 'sha256': digest.hexdigest(), 'rows': file_rows, 'matched_rows': file_matches})
            print(f'  Rows: {file_rows:,}; target rows: {file_matches:,}')
    partial.replace(records)
    summary = {}
    for player, s in stats.items():
        dates = sorted(d for d in s['dates'] if re.fullmatch(r'\d{4}-\d{2}-\d{2}', d))
        years = Counter()
        for date, count in s['dates'].items():
            years[date[:4] if date in dates else 'unknown'] += count
        summary[player] = {'rows': s['rows'], 'with_clock_comments': s['with_clock_comments'], 'name_only': s['name_only'], 'earliest_date': dates[0] if dates else None, 'latest_date': dates[-1] if dates else None, 'rows_by_year': dict(sorted(years.items())), 'variants': dict(s['variants']), 'results': dict(s['results'])}
    manifest = {'dataset': REPO, 'revision': revision, 'retrieved_utc': datetime.now(timezone.utc).isoformat(), 'license': 'CC BY-SA 4.0 (dataset card)', 'rows_scanned': scanned, 'target_rows': matched, 'players': summary, 'files': source_files, 'warning': 'Raw candidate rows, not deduplicated or validated PGNs. Name-only identities require review. Dates and completed-game status must be verified before training.'}
    (snapshot / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (ROOT / 'latest_snapshot.txt').write_text(revision + '\n', encoding='utf-8')
    print('\nSUMMARY (raw rows, not unique games):')
    print(json.dumps(summary, indent=2))
    print(f'\nScanned {scanned:,} rows; extracted {matched:,} target rows.')
    print(f'Output: {records}\nManifest: {snapshot / "manifest.json"}')


if __name__ == '__main__':
    self_test()
    if '--self-test' not in sys.argv:
        main()
