"""Collect Jan 2020-Nov 2025 official Lichess broadcasts; no model changes.
Run from ChessPredictor root. Reuses the existing archive and TWIC PGN helpers.
Completed months are cached, checked and reused. Only publish target_rows.jsonl
when all 71 months succeeded. Candidate records are NOT deduplicated/training-ready.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import collect_broadcast_archive as arc

ROOT = Path('data/raw/broadcasts/2020-01_2025-11_archive')
MONTHS = [f'{y}-{m:02d}' for y in range(2020, 2026) for m in range(1,13) if (y,m)<=(2025,11)]


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def name_for(month):
    return f'lichess_db_broadcast_{month}.pgn.zst'


def summarize_rows(rows):
    players = Counter(); identities = Counter(); clock = controls = standard = 0
    n = 0
    for line in rows.splitlines():
        if not line.strip(): continue
        r = json.loads(line); h = r['headers']; n += 1
        clock += '[%clk' in r['pgn']
        controls += str(h.get('TimeControl') or '').strip() not in ('','?','-')
        standard += str(h.get('Variant','Standard')).lower() in ('standard','chess','') and not h.get('FEN') and h.get('SetUp')!='1'
        for p, match in r['_players'].items():
            players[p] += 1; identities[match['match_method']] += 1
    return {'target_rows':n,'rows_with_clock_comments':clock,'rows_with_time_control_tag':controls,
            'standard_header_candidates':standard,'players':dict(players),'identity_memberships':dict(identities)}


def cached_result(rows_path, meta_path, expected, parser_hashes):
    if not rows_path.is_file() or not meta_path.is_file(): return None
    try:
        m=json.loads(meta_path.read_text(encoding='utf-8'))
        if (m['archive_sha256']==expected and m['parser_hashes']==parser_hashes
                and m['rows_sha256']==arc.sha256(rows_path)):
            return m
    except (OSError,ValueError,KeyError,TypeError): pass
    return None


def self_test():
    import tempfile
    assert len(MONTHS)==71 and MONTHS[0]=='2020-01' and MONTHS[-1]=='2025-11'
    row={'headers':{'TimeControl':'40/7200:1800+30'},'pgn':'1. e4 {[%clk 1:59:00]} *',
         '_players':{'gukesh':{'match_method':'fide_id'}}}
    s=summarize_rows(json.dumps(row)+'\n')
    assert s['target_rows']==1 and s['rows_with_clock_comments']==1 and s['players']=={'gukesh':1}
    with tempfile.TemporaryDirectory() as t:
        rp=Path(t)/'rows.jsonl'; mp=Path(t)/'meta.json'; rp.write_text(json.dumps(row),encoding='utf-8')
        m={'archive_sha256':'a'*64,'parser_hashes':{'x':'1'},'rows_sha256':arc.sha256(rp)}
        atomic_json(mp,m); assert cached_result(rp,mp,'a'*64,{'x':'1'})==m
        assert cached_result(rp,mp,'b'*64,{'x':'1'}) is None
        rp.write_text('changed',encoding='utf-8'); assert cached_result(rp,mp,'a'*64,{'x':'1'}) is None
    print('Archive range, metadata and cache integrity self-tests passed',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    self_test()
    if args.self_test:return
    import requests
    import zstandard as zstd
    import collect_twic as twic
    import collect_lichess as lichess
    import chess
    ROOT.mkdir(parents=True,exist_ok=True); cache=ROOT/'monthly_cache'; cache.mkdir(exist_ok=True)
    parser_hashes={Path(p).name:arc.sha256(Path(p)) for p in (__file__,arc.__file__,twic.__file__,lichess.__file__)}
    parser_hashes['chess_version']=chess.__version__
    files=[]; failed=[]
    with requests.Session() as session:
        session.headers['User-Agent']='ChessPredictorResearch/0.2 (historical research)'
        resp=session.get(arc.BASE+'sha256sums.txt',timeout=60);resp.raise_for_status()
        checksums=arc.parse_checksums(resp.text)
        missing=[m for m in MONTHS if name_for(m) not in checksums]
        if missing: raise RuntimeError(f'Official checksum list missing months: {missing}')
        (ROOT/'sha256sums.txt').write_text(resp.text,encoding='utf-8')
        for i,month in enumerate(MONTHS,1):
            name=name_for(month); expected=checksums[name]; path=ROOT/name
            rp=cache/f'{month}.jsonl'; mp=cache/f'{month}.json'
            try:
                # Check official archive bytes even for a cached extraction.
                arc.download(session,name,expected,path)
                m=cached_result(rp,mp,expected,parser_hashes)
                if m is not None:
                    print(f'[{i}/71] {month}: cached; {m["target_rows"]} matches',flush=True)
                else:
                    with path.open('rb') as f,zstd.ZstdDecompressor().stream_reader(f) as reader:
                        with io.TextIOWrapper(reader,encoding='utf-8-sig',errors='strict') as text:
                            data=text.read()
                    staged=io.StringIO(); stats=Counter()
                    n,k=twic.scan(data,{'source':'Lichess official broadcast archive','month':month,
                        'url':arc.BASE+name,'sha256':expected,'license':arc.LICENSE},staged,stats)
                    del data
                    rows=staged.getvalue(); totals=summarize_rows(rows)
                    if totals['target_rows']!=k or totals['players']!=dict(stats): raise ValueError('Scanner count mismatch')
                    tmp=rp.with_suffix('.part'); tmp.write_text(rows,encoding='utf-8');tmp.replace(rp)
                    m={'month':month,'url':arc.BASE+name,'archive_sha256':expected,'archive_bytes':path.stat().st_size,
                        'games_scanned':n,'parser_hashes':parser_hashes,'rows_sha256':arc.sha256(rp),**totals}
                    atomic_json(mp,m)
                    print(f'[{i}/71] {month}: {n:,} scanned; {k} matches; {totals["rows_with_clock_comments"]} clock-tagged',flush=True)
                files.append(m)
            except Exception as e:
                failed.append({'month':month,'error':str(e)})
                print(f'[{i}/71] {month}: FAILED: {e}',flush=True)
                time.sleep(2)
    totals=Counter(); players=Counter(); identities=Counter()
    for m in files:
        for k in ('games_scanned','target_rows','rows_with_clock_comments','rows_with_time_control_tag','standard_header_candidates','archive_bytes'):
            totals[k]+=m[k]
        players.update(m['players']); identities.update(m['identity_memberships'])
    report={'source':'Lichess official broadcast archive','license':arc.LICENSE,'retrieved_utc':datetime.now(timezone.utc).isoformat(),
            'months_requested':MONTHS,'months_complete':len(files),**dict(totals),'players':dict(players),'identity_memberships':dict(identities),
            'failed':failed,'files':files,'warning':'Raw candidate records only. Earlier Lichess dataset overlaps. No distinct game counts, date validation, training eligibility or model updates yet.'}
    if failed:
        report['status']='incomplete';atomic_json(ROOT/'manifest.json',report)
        raise SystemExit(f'{len(failed)} months failed. Re-run same command. Completed months are reused; no new combined output published.')
    output=ROOT/'target_rows.jsonl'; tmp=output.with_suffix('.part')
    with tmp.open('wb') as f:
        for m in files:
            rp=cache/f'{m["month"]}.jsonl'
            if arc.sha256(rp)!=m['rows_sha256']:raise RuntimeError('Monthly cache changed: '+m['month'])
            f.write(rp.read_bytes())
    tmp.replace(output);report['target_rows_sha256']=arc.sha256(output);report['status']='complete'
    atomic_json(ROOT/'manifest.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('files','months_requested')},indent=2))
    print('Output:',ROOT)

if __name__=='__main__':main()
