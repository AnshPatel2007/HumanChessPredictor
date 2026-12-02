"""Audit downloaded target-player records without modifying raw data or training.
Run from project root. Requires python-chess, already installed in project venv.
"""
from __future__ import annotations
import collections
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import re
import chess
import chess.pgn
from collect_lichess import identify, normalize, fide_id

ROOT = Path('data/raw')
OUT = Path('data/audit')
CUTOFF = '2026-12-01'
WCC_DATES = {1:'2026-11-24',2:'2026-11-25',3:'2026-11-26',4:'2026-11-28',5:'2026-11-29',6:'2026-11-30'}
WCC_SOURCE = 'https://worldchampionship.fide.com/'

def date(s):
    try: return dt.date.fromisoformat(str(s).replace('.','-')).isoformat()
    except (ValueError,TypeError): return None

def side_id(h, side):
    p, _ = identify(h.get(side),h.get(side+'FideId') or h.get(side+'FIDEId'))
    if p: return p
    f = fide_id(h.get(side+'FideId') or h.get(side+'FIDEId'))
    return 'fide:'+f if f else 'name:'+normalize(h.get(side))

def wcc(h):
    return normalize(h.get('Event')) in {'wch 2026','fide world chess championship match'} and {side_id(h,'White'),side_id(h,'Black')} == {'gukesh','sindarov'} and (str(h.get('Date','')).startswith('2026') or str(h.get('UTCDate','')).startswith('2026'))

def record(raw, path, line):
    h = raw.get('headers') or {k:v for k,v in raw.items() if not k.startswith('_') and k!='movetext' and v is not None}
    h = {k:str(v) for k,v in h.items() if v is not None}
    source = 'broadcast' if 'broadcasts' in path.parts else 'twic' if 'twic' in path.parts else 'lichess_dataset'
    flags=[]
    result=h.get('Result','*')
    original_date=date(h.get('Date')) or date(h.get('UTCDate'))
    verified_date=original_date
    match_round=None
    if wcc(h):
        m=re.match(r'^(\d+)',h.get('Round',''))
        match_round=int(m.group(1)) if m else None
        if match_round in WCC_DATES:
            verified_date=WCC_DATES[match_round]
            if original_date!=verified_date: flags.append('wcc_date_corrected')
        else: flags.append('unverified_wcc_round')
    if not verified_date: flags.append('missing_date')
    if verified_date and verified_date>CUTOFF: flags.append('after_cutoff')
    if result not in ('1-0','0-1','1/2-1/2'): flags.append('incomplete_result')
    variant=normalize(h.get('Variant','Standard'))
    if variant not in ('standard','chess',''): flags.append('nonstandard_variant')
    if h.get('FEN') or h.get('SetUp')=='1': flags.append('custom_start')
    event_text=' '.join(h.get(k,'') for k in ('Event','BroadcastName','StudyName','ChapterName'))
    if re.search(r'freestyle|chess\s*960|fischer\s*random|fischerandom',event_text,re.I): flags.append('variant_event_review')
    if re.search(r'armageddon',event_text,re.I): flags.append('armageddon_review')
    if not h.get('TimeControl') or h.get('TimeControl') in ('?','-'): flags.append('missing_time_control')
    if source=='twic': flags.append('training_permission_unverified')
    if any(x.get('match_method')!='fide_id' for x in raw.get('_players',{}).values()): flags.append('identity_review')
    moves=[]; clocks=[]; errors=[]; initial=None
    # For the flattened dataset, preserve variant/start headers when reconstructing PGN.
    pgn=raw.get('pgn')
    if not pgn:
        keys=('Event','Site','Date','Round','White','Black','Result','Variant','FEN','SetUp')
        # Skip no-value headers; strip line breaks to avoid invalid PGN.
        def esc(s): return s.replace('\\','\\\\').replace('"','\\"').replace('\r',' ').replace('\n',' ')
        pgn='\n'.join(f'[{k} "{esc(h[k])}"]' for k in keys if k in h)+'\n\n'+str(raw.get('movetext') or '')+'\n\n'
    if 'nonstandard_variant' not in flags and 'custom_start' not in flags and 'variant_event_review' not in flags:
        try:
            game=chess.pgn.read_game(io.StringIO(pgn))
            if game is None: raise ValueError('empty PGN')
            errors.extend(str(e) for e in game.errors)
            board=game.board(); initial=board.fen()
            for node in game.mainline():
                if node.move not in board.legal_moves: raise ValueError('illegal move')
                moves.append(node.move.uci()); clocks.append(node.clock()); board.push(node.move)
            if initial!=chess.Board().fen(): flags.append('custom_start')
            if not moves: flags.append('empty_moves')
            if errors: flags.append('pgn_parse_errors')
        except Exception as e:
            errors.append(str(e)); flags.append('pgn_parse_errors')
    else: flags.append('not_parsed_nonstandard')
    if moves and not errors:
        # Move-sequence fingerprint only: does not by itself prove two records are the same game.
        fingerprint=hashlib.sha256((str(initial)+'|'+' '.join(moves)).encode()).hexdigest()
    else: fingerprint=None
    return {'source':source,'path':str(path),'line':line,'headers':h,'players':raw.get('_players',{}),'white_id':side_id(h,'White'),'black_id':side_id(h,'Black'),'original_date':original_date,'candidate_date':verified_date,'verified_date_source':WCC_SOURCE if match_round in WCC_DATES else None,'wcc_round':match_round,'result':result,'flags':sorted(set(flags)),'errors':errors,'plies':len(moves),'clock_plies':sum(x is not None for x in clocks),'move_fingerprint':fingerprint,'moves_uci':moves,'post_move_clock_seconds':clocks,'provenance':raw.get('_source',{})}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=sorted(ROOT.rglob('target_rows.jsonl'))
    if not paths: raise SystemExit('No target_rows.jsonl files under data/raw. Run from project root.')
    records=[]
    for p in paths:
        print('Auditing',p,flush=True)
        with p.open(encoding='utf-8-sig') as f:
            for n,line in enumerate(f,1):
                if line.strip(): records.append(record(json.loads(line),p,n))
    buckets=collections.defaultdict(list)
    for i,r in enumerate(records):
        if r['move_fingerprint']: buckets[r['move_fingerprint']].append(i)
    groups=[]
    for fingerprint, ids in buckets.items():
        if len(ids)<2: continue
        rr=[records[i] for i in ids]
        # Do not automatically merge: exact moves can recur in distinct games.
        groups.append({'fingerprint':fingerprint,'records':[{'source':r['source'],'path':r['path'],'line':r['line'],'white':r['headers'].get('White'),'black':r['headers'].get('Black'),'event':r['headers'].get('Event'),'round':r['headers'].get('Round'),'date':r['candidate_date'],'result':r['result'],'clock_plies':r['clock_plies']} for r in rr], 'date_conflict':len({r['candidate_date'] for r in rr if r['candidate_date']})>1,'result_conflict':len({r['result'] for r in rr})>1})
    report={'total_records':len(records),'by_source':dict(collections.Counter(r['source'] for r in records)),'flags':dict(collections.Counter(f for r in records for f in r['flags'])),'parsed_nonempty_without_errors':sum(bool(r['moves_uci']) and not r['errors'] for r in records),'clock_plies':sum(r['clock_plies'] for r in records),'exact_move_sequence_candidate_groups':len(groups),'records_in_candidate_groups':sum(len(g['records']) for g in groups),'groups_with_date_conflicts':sum(g['date_conflict'] for g in groups),'groups_with_result_conflicts':sum(g['result_conflict'] for g in groups),'wcc_records':[{'round':r['wcc_round'],'source':r['source'],'original_date':r['original_date'],'candidate_date':r['candidate_date'],'plies':r['plies'],'clock_plies':r['clock_plies'],'flags':r['flags']} for r in records if r['wcc_round']], 'warning':'Audit only. No automatic deduplication, training authorization, time-control inference, or approved training dataset. Dates outside verified WCC schedule are source candidates, not verified dates. Post-move clocks must never be used as pre-move input for that same move.'}
    for name, data in [('audit_records.jsonl',records),('duplicate_candidates.jsonl',groups)]:
        with (OUT/name).open('w',encoding='utf-8') as f:
            for row in data: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    (OUT/'audit_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2)); print('Output:',OUT)
if __name__=='__main__': main()
