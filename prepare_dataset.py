"""Prepare a conservative first-pass dataset and event review from audit records.
Run from ChessPredictor project root, after running audit_games.py again.
No model training, source changes, or claims of verified event dates.
"""
from __future__ import annotations
import collections as C
import csv, json, re, hashlib
from pathlib import Path
from urllib.parse import urlsplit

AUDIT=Path('data/audit/audit_records.jsonl')
OUT=Path('data/prepared/v1_review')
CUTOFF='2026-12-01'
FIDE={'gukesh':'46616543','sindarov':'14205483'}
BAD={'nonstandard_variant','custom_start','variant_event_review','armageddon_review','not_parsed_nonstandard','pgn_parse_errors','empty_moves','incomplete_result','after_cutoff','unverified_wcc_round'}

def source(r):
    p=r.get('provenance',{})
    if r['source']=='lichess_dataset': return 'lichess_dataset'
    if p.get('source')=='Lichess official broadcast archive': return 'lichess_archive'
    if r['source']=='twic': return 'twic'
    return 'broadcast_api'

def url_id(r):
    h=r['headers']; u=h.get('GameURL') or h.get('Site','')
    try:
        p=urlsplit(u); parts=p.path.strip('/').split('/')
        if p.hostname=='lichess.org' and len(parts)>=5 and parts[0]=='broadcast' and re.fullmatch(r'[A-Za-z0-9]{8}',parts[-1]): return parts[-1]
    except ValueError: pass
    return None

def identity_ok(r):
    h=r['headers']; found=False
    for side in ('White','Black'):
        player=r[side.lower()+'_id']
        if player in FIDE:
            found=True
            if str(h.get(side+'FideId') or h.get(side+'FIDEId') or '')!=FIDE[player]: return False
    return found

def time_class(h):
    # Deliberately only classify explicit, unambiguous time controls.
    # PGN numeric values below 180 are ambiguous in these sources (minutes vs seconds).
    t=str(h.get('TimeControl') or '').strip().lower()
    if not t or t in ('?','-','none'): return 'unknown'
    if re.search(r'armageddon',t): return 'armageddon'
    if re.search(r'\b(?:90|100|120)\s*(?:minutes?\b|min\b|mins\b|\')',t): return 'classical_candidate'
    if re.match(r'^\d+/(?:5400|6000|7200)(?:\D|$)',t): return 'classical_candidate'
    if re.fullmatch(r'(?:5400|6000|7200)(?:\+\d+)?',t): return 'classical_candidate'
    # A single explicitly labelled minute control can distinguish fast games.
    m=re.match(r'^(\d+)\s*(?:minutes?\b|mins?\b|\')\s*(?:\+|$)',t)
    if m:
        n=int(m[1]); return 'fast_candidate' if n<60 else 'unknown'
    # Numeric broadcast shorthand 3+2, 10+5 etc. is not standard PGN seconds.
    # Both reasonable interpretations are non-classical in this range.
    m=re.fullmatch(r'(\d+)\s*\+\s*(\d+)',t)
    if m and int(m[1])<=30 and int(m[2])<=30: return 'fast_candidate'
    return 'unknown'

def ref(r): return {'path':r['path'],'line':r['line'],'source':source(r),'date':r.get('candidate_date'),'url':url_id(r)}

def write_jsonl(p,rows):
    with p.open('w',encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')

def prepare(records):
    # Group exact sequences conservatively, even if identities differ, to avoid train/test overlap.
    groups=C.defaultdict(list); url_fps=C.defaultdict(set)
    for r in records:
        fp=r.get('move_fingerprint'); uid=url_id(r)
        if fp: groups[fp].append(r)
        if fp and uid: url_fps[uid].add(fp)
    conflicting_urls={u for u,fps in url_fps.items() if len(fps)>1}
    eligible=[]; wcc=[]; review=[]; rejected=C.Counter()
    for fp,g in groups.items():
        if any(r.get('wcc_round') for r in g):
            # Championship moves are held out entirely from initial training.
            options=[r for r in g if r['source']=='broadcast' and r.get('wcc_round') in range(1,7) and identity_ok(r) and not BAD.intersection(r['flags']) and not r['errors'] and r['clock_plies']>0]
            if options:
                best=max(options,key=lambda r:r['clock_plies']); wcc.append(dict(best,review_group=fp))
            else: rejected['wcc_requires_review']+=1
            continue
        # TWIC and live API copies are kept for review, not initial model training.
        candidates=[r for r in g if source(r) in ('lichess_dataset','lichess_archive') and not BAD.intersection(r['flags']) and not r['errors'] and identity_ok(r) and r.get('candidate_date') and r['candidate_date']<=CUTOFF and r['plies']>0]
        reasons=[]
        if not candidates: reasons.append('no_eligible_open_archive_copy')
        if len({(r['white_id'],r['black_id']) for r in g})>1: reasons.append('identity_conflict')
        if len({r['result'] for r in g})>1: reasons.append('result_conflict')
        if any(url_id(r) in conflicting_urls for r in g): reasons.append('same_url_different_moves')
        dates={r['candidate_date'] for r in g if r.get('candidate_date')}
        if len(dates)>1: reasons.append('date_conflict')
        if reasons:
            rejected.update(reasons); review.append({'fingerprint':fp,'reasons':reasons,'records':[ref(r) for r in g]}); continue
        best=max(candidates,key=lambda r:(r['clock_plies'],time_class(r['headers'])!='unknown',source(r)=='lichess_archive'))
        classes={time_class(r['headers']) for r in candidates}-{ 'unknown' }
        tc=next(iter(classes)) if len(classes)==1 else 'unknown'
        if len(classes)>1: review.append({'fingerprint':fp,'reasons':['time_control_conflict'],'records':[ref(r) for r in g]})
        # Export only neutral raw moves and available clocks, not future annotation text or opening labels.
        h=best['headers']; eligible.append({'game_id':fp,'source':source(best),'source_date':best['candidate_date'],'date_status':'source_reported_not_verified','white_id':best['white_id'],'black_id':best['black_id'],'white':h.get('White'),'black':h.get('Black'),'white_elo':h.get('WhiteElo'),'black_elo':h.get('BlackElo'),'event':h.get('Event'),'round':h.get('Round'),'time_control_raw':h.get('TimeControl'),'time_class_candidate':tc,'moves_uci':best['moves_uci'],'post_move_clock_seconds':best['post_move_clock_seconds'],'result':best['result'],'source_ref':ref(best),'source_provenance':best.get('provenance',{}),'duplicate_copy_count':len(g)})
    return eligible,wcc,review,rejected,groups

def main():
    if not AUDIT.exists(): raise SystemExit('Run python audit_games.py first.')
    records=[json.loads(l) for l in AUDIT.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    if not any(source(r)=='lichess_archive' for r in records): raise SystemExit('New monthly archive missing from audit; run python audit_games.py again.')
    OUT.mkdir(parents=True,exist_ok=True)
    games,wcc,review,rejected,groups=prepare(records)
    write_jsonl(OUT/'candidate_games.jsonl',games)
    write_jsonl(OUT/'wcc_holdout.jsonl',sorted(wcc,key=lambda r:r['wcc_round']))
    write_jsonl(OUT/'duplicate_and_metadata_review.jsonl',review)
    # All event metadata, including excluded and name-only records, for later review.
    events=C.defaultdict(list)
    for r in records:
        h=r['headers']; events[(str(r.get('candidate_date') or 'unknown')[:4],h.get('Event') or '?')].append(r)
    with (OUT/'event_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f); writer.writerow(['year','event','raw_records','sources','min_source_date','max_source_date','distinct_source_dates','time_controls','raw_rounds','flags','format_verified','date_verified','review_notes'])
        for (year,event),rr in sorted(events.items()):
            dates=sorted({r['candidate_date'] for r in rr if r.get('candidate_date')}); h=[r['headers'] for r in rr]
            writer.writerow([year,event,len(rr),'; '.join(sorted({source(r) for r in rr})),dates[0] if dates else '',dates[-1] if dates else '',len(dates),json.dumps(dict(C.Counter(str(x.get('TimeControl') or 'unknown') for x in h)),ensure_ascii=False),'; '.join(sorted({str(x.get('Round') or '?') for x in h})),json.dumps(dict(C.Counter(flag for r in rr for flag in r['flags'])),ensure_ascii=False),'','',''])
    report={'audit_records':len(records),'by_source':dict(C.Counter(source(r) for r in records)),'fingerprint_groups':len(groups),'records_without_fingerprint':sum(not r.get('move_fingerprint') for r in records),'provisional_unique_open_archive_games':len(games),'candidate_by_year':dict(sorted(C.Counter(r['source_date'][:4] for r in games).items())),'candidate_by_time_class':dict(C.Counter(r['time_class_candidate'] for r in games)),'candidate_by_player':dict(C.Counter(p for r in games for p in (r['white_id'],r['black_id']) if p in FIDE)),'candidate_by_player_and_time_class':{p:dict(C.Counter(r['time_class_candidate'] for r in games if p in (r['white_id'],r['black_id']))) for p in FIDE},'candidate_by_player_and_year':{p:dict(sorted(C.Counter(r['source_date'][:4] for r in games if p in (r['white_id'],r['black_id'])).items())) for p in FIDE},'candidate_clock_plies':sum(sum(x is not None for x in r['post_move_clock_seconds']) for r in games),'wcc_holdout_rounds':sorted(r['wcc_round'] for r in wcc),'review_groups':len(review),'rejected_group_reasons':dict(rejected),'event_review_rows':len(events),'warnings':['Provisional candidates only: no verified date or format claims, no train/test split yet.','Unknown time controls must not be treated as classical.','TWIC and standalone broadcast API data excluded from training candidates.','All WCC games held out from initial training.','Post-move clocks and final outcomes are labels/history only, not same-move features.','Exact move sequence dedup may group distinct games; conflicting metadata is quarantined.','Different or truncated move sequences from the same real game may remain unless a common URL exposes them.']}
    (OUT/'preparation_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2)); print('Output:',OUT)

if __name__=='__main__': main()
