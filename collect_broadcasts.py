"""Collect historical Lichess broadcast PGNs, with clocks when available.
Run in ChessPredictor with its existing virtual environment.
This is a targeted supplement, not an exhaustive broadcast crawl.
"""
from __future__ import annotations
import hashlib
import io
import json
import re
import time
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
import requests
from collect_lichess import identify

BASE = 'https://lichess.org'
ROOT = Path('data/raw/broadcasts/2026_priority')
CUTOFF = date(2026, 12, 1)
SEEDS = {
    'world_championship': 'b0ACq4LF',
    'tata_steel_masters': 'FRGTkE8Z',
    'candidates_open': 'uLCZwqAK',
    'norway_chess_open': 'iDiHg5m7',
    'prague_masters': 'A2GfgC2l',
    'sinquefield_cup': 'YaTYmjqS',
    'olympiad_open_top_boards': 'DfnuMSan',
}


def get(session, path, **params):
    # One request at a time; do not bypass rate limits.
    for attempt in range(3):
        try:
            r = session.get(BASE + path, params=params, timeout=(20, 180))
            if r.status_code == 429:
                wait = r.headers.get('Retry-After', '60')
                time.sleep(max(60, int(wait) if wait.isdigit() else 60))
                continue
            if r.status_code >= 500 and attempt < 2:
                time.sleep(3 * (attempt + 1))
                continue
            r.raise_for_status()
            return r
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))
    raise RuntimeError('Request failed after retries; respect the API rate limit.')


def parse_date(headers):
    # No inference from a year or event name: require a complete game date.
    for key in ('Date', 'UTCDate'):
        value = str(headers.get(key, '')).replace('.', '-')
        try:
            return date.fromisoformat(value)
        except ValueError:
            continue
    return None


def player_matches(headers):
    out = {}
    for side in ('White', 'Black'):
        player, method = identify(headers.get(side), headers.get(side+'FideId'))
        if player:
            out[player] = {'color': side.lower(), 'match_method': method}
    return out


def main():
    import chess.pgn
    ROOT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers['User-Agent'] = 'ChessPredictorResearch/0.1'
    records, issues, failures = [], [], []
    for name, seed in SEEDS.items():
        try:
            meta = get(session, f'/api/broadcast/-/-/{seed}').json()
            tid = meta['tour']['id']
            if not re.fullmatch(r'[A-Za-z0-9]{8}', tid):
                raise ValueError('Invalid tournament ID from API')
            (ROOT / f'{name}.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
            path = f'/api/broadcast/{tid}.pgn'
            # Refresh each run: broadcast archives may receive corrections.
            response = get(session, path, clocks='true', comments='true')
            raw = response.content
            if b'[White ' not in raw or b'[Black ' not in raw:
                raise ValueError('Response does not appear to contain PGN games')
            (ROOT / f'{name}.pgn').write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            stream = io.StringIO(raw.decode('utf-8-sig', errors='strict'))
            counts = Counter()
            local = []
            while (game := chess.pgn.read_game(stream)) is not None:
                counts['scanned'] += 1
                h = dict(game.headers)
                players = player_matches(h)
                if not players:
                    continue
                counts['target_candidates'] += 1
                d = parse_date(h)
                if not d or d > CUTOFF or h.get('Result') not in ('1-0','0-1','1/2-1/2'):
                    counts['unknown_future_or_incomplete'] += 1
                    continue
                if game.errors or not list(game.mainline_moves()):
                    counts['invalid_or_empty'] += 1
                    continue
                clocks = sum(n.clock() is not None for n in game.mainline())
                plies = sum(1 for _ in game.mainline())
                pgn = game.accept(chess.pgn.StringExporter(headers=True, variations=False, comments=True))
                local.append({'headers': h, 'pgn': pgn, '_players': players,
                    '_source': {'source': 'Lichess Broadcast', 'tournament_id': tid,
                    'seed_round_id': seed, 'url': response.url, 'sha256': digest,
                    'game_index': counts['scanned'] - 1},
                    '_clock_plies': clocks, '_total_plies': plies})
                counts['accepted'] += 1
                counts['with_clocks'] += bool(clocks)
            records.extend(local)
            issues.append({'event':name, 'tournament_id':tid, 'seed_round_id':seed, 'sha256':digest, **counts})
            print(f'{name}: {counts["accepted"]} completed target records, {counts["with_clocks"]} with clocks', flush=True)
        except Exception as exc:
            failures.append({'event':name, 'seed_round_id':seed, 'error':str(exc)})
            print(f'{name}: FAILED: {exc}', flush=True)
        time.sleep(1)
    summary = {'source':'Lichess Broadcast API', 'cutoff':CUTOFF.isoformat(),
        'retrieved_utc':datetime.now(timezone.utc).isoformat(),
        'target_rows':len(records), 'rows_with_clocks':sum(r['_clock_plies']>0 for r in records),
        'players':dict(Counter(p for r in records for p in r['_players'])),
        'events':issues, 'failed':failures,
        'warning':'Raw records; duplicates, variants, date conflicts and clock quality still require review.'}
    out = ROOT / 'target_rows.jsonl'
    tmp = out.with_suffix('.jsonl.part')
    with tmp.open('w',encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r,ensure_ascii=False)+'\n')
    tmp.replace(out)
    (ROOT/'manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print(f'Output: {ROOT}')
    if failures:
        print('Some events failed; check manifest before using the results.')
    if not records:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
