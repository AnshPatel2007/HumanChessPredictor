"""TWIC recent-game collection for private research. Retains original ZIPs.
Run in ChessPredictor root with its venv. No training or deduplication.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import time
from urllib.parse import urljoin, urlparse
import zipfile
import requests
from bs4 import BeautifulSoup
import chess.pgn
from collect_lichess import identify, normalize, PLAYERS

ARCHIVE = 'https://theweekinchess.com/twic'
ROOT = Path('data/raw/twic')

def discover(html, base=ARCHIVE):
    links = {}
    for a in BeautifulSoup(html, 'html.parser').find_all('a', href=True):
        url = urljoin(base, a['href'])
        p = urlparse(url)
        m = re.search(r'/twic(\d+)g\.zip$', p.path, re.I)
        if m and p.scheme == 'https' and p.hostname in ('theweekinchess.com','www.theweekinchess.com'):
            links[int(m.group(1))] = url
    return links

def match(headers):
    out = {}
    for side in ('White','Black'):
        name = headers.get(side, '')
        fid = headers.get(side+'FideId') or headers.get(side+'FIDEId')
        clean = re.sub(r'\s*\((?:IND|UZB)\)\s*$', '', name, flags=re.I)
        p, method = identify(clean, fid)
        # Retain spelling variants for review rather than silently accepting them.
        n = normalize(clean).split()
        if not p and not fid:
            if 'gukesh' in n: p, method = 'gukesh', 'alias_review'
            elif 'sindarov' in n and any(x in n for x in ('javokhir','javohir','javokhirbek','j')): p, method = 'sindarov','alias_review'
        if p: out[p] = {'color':side.lower(), 'match_method':method}
    return out

def scan(text, source, output, stats):
    f = io.StringIO(text)
    seen = count = 0
    while True:
        start = f.tell()
        h = chess.pgn.read_headers(f)
        if h is None: break
        end = f.tell()
        seen += 1
        players = match(h)
        if not players: continue
        f.seek(start)
        # Keep exact source PGN text, including comments and variant metadata.
        raw = f.read(end-start)
        f.seek(end)
        rec = {'headers':dict(h), 'pgn':raw, '_players':players, '_source':{**source,'game_index':seen-1}}
        output.write(json.dumps(rec,ensure_ascii=False)+'\n')
        count += 1
        for p in players: stats[p]+=1
    return seen,count

def download(session,url,path):
    if path.exists() and zipfile.is_zipfile(path): return
    temp=path.with_suffix('.part')
    with session.get(url,stream=True,timeout=(20,120)) as r:
        r.raise_for_status()
        with temp.open('wb') as f:
            for block in r.iter_content(1024*1024):
                if block: f.write(block)
    if not zipfile.is_zipfile(temp): raise ValueError('Response is not a ZIP archive')
    temp.replace(path)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--first',type=int,default=1617)
    parser.add_argument('--last',type=int,default=1673)
    a=parser.parse_args()
    if a.first>a.last: parser.error('--first must not exceed --last')
    root=ROOT/f'{a.first}-{a.last}'; root.mkdir(parents=True,exist_ok=True)
    s=requests.Session(); s.headers['User-Agent']='ChessPredictorResearch/0.1 (personal research)'
    r=s.get(ARCHIVE,timeout=60); r.raise_for_status(); links=discover(r.text,r.url)
    if not links: raise RuntimeError('No published PGN ZIP links found. Check archive page.')
    stats=Counter(); issues=[]; failed=[]; total=matched=0
    with (root/'target_rows.jsonl.part').open('w',encoding='utf-8') as out:
        for issue in range(a.last,a.first-1,-1):
            url=links.get(issue)
            if not url:
                failed.append({'issue':issue,'error':'Not linked on archive page'}); continue
            path=root/f'twic{issue}g.zip'
            try:
                download(s,url,path)
                digest=hashlib.sha256(path.read_bytes()).hexdigest()
                n=k=0
                # Stage records per issue, so partial parsing never pollutes output.
                staged=io.StringIO(); local_stats=Counter()
                with zipfile.ZipFile(path) as z:
                    names=[x for x in z.namelist() if x.lower().endswith('.pgn')]
                    if not names: raise ValueError('No PGN files in archive')
                    for name in names:
                        data=z.read(name)
                        try: txt=data.decode('utf-8-sig')
                        except UnicodeDecodeError: txt=data.decode('cp1252',errors='replace')
                        m,t=scan(txt,{'source':'TWIC','issue':issue,'url':url,'member':name,'sha256':digest},staged,local_stats)
                        n+=m;k+=t
                out.write(staged.getvalue()); stats.update(local_stats); total+=n; matched+=k
                issues.append({'issue':issue,'url':url,'sha256':digest,'games_scanned':n,'target_rows':k})
                print(f'TWIC {issue}: {n:,} scanned, {k} matches',flush=True)
            except Exception as e:
                failed.append({'issue':issue,'error':str(e)}); print(f'TWIC {issue}: FAILED: {e}',flush=True)
            time.sleep(1)
    (root/'target_rows.jsonl.part').replace(root/'target_rows.jsonl')
    report={'source':'TWIC','usage':'personal use only; do not redistribute','retrieved_utc':datetime.now(timezone.utc).isoformat(),'games_scanned':total,'target_rows':matched,'players':dict(stats),'issues':issues,'failed':failed,'warning':'Raw candidate records, not unique or validated games.'}
    (root/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='issues'},indent=2)); print('Output:',root)
    if failed: raise SystemExit('Some issues failed; see manifest. Re-run to retry.')

if __name__=='__main__': main()
