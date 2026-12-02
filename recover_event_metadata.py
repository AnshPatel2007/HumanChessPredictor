"""Conservative event-format metadata overlay. Does not train or alter V2.
Only already-eligible, ID-confirmed games in specifically reviewed main-round
broadcasts are promoted. Published event rules are not individual game dates.
"""
from pathlib import Path
import json, hashlib, re, collections, datetime
from urllib.parse import urlparse

OLD=Path('data/prepared/v2_review')
INV=Path('data/prepared/v3_inventory')
OUT=Path('data/prepared/v3_event_recovery')
# (year, exact event, broadcast slug, round limit, control, event interval, evidence URLs)
# A None control deliberately recovers only the format, not the clock schedule.
RULES=[
(2025,'FIDE Grand Swiss 2025','fide-grand-swiss-2025--open',11,'40/6000+30:20/3000+30:900+30','2025-09-03','2025-09-15',['https://www.fide.com/fide-world-championship-cycle-2025-2026/']),
(2023,'Qatar Masters','qatar-masters-2023',9,'40/5400+30:1800+30','2023-10-11','2023-10-20',['https://chessbase.in/news/Qatar-Masters-2023-Round-9-report']),
(2024,'Tata Steel Masters 2024','tata-steel-masters-2024',13,'40/6000+30:3000+30','2024-01-13','2024-01-28',['https://en.chessbase.com/newsroom/post/tata-steel-chess-2024-live?page=0']),
(2025,'Tata Steel Chess Tournament 2025 Masters','tata-steel-chess-2025--masters',13,None,'2025-01-18','2025-02-02',['https://en.chessbase.com/post/tata-steel-chess-2025-live','https://tatasteelchess.com/app/uploads/Tournament-rules-1.pdf']),
(2024,'Superbet Chess Classic Romania','superbet-romania-chess-classic-2024',9,'7200+30','2024-06-26','2024-07-05',['https://www.theluft.org/tournaments/superbet-romania-chess-classic-2024/','https://www.chess.com/news/view/2024-superbet-chess-classic-romania-round-1']),
(2025,'Superbet Chess Classic Romania','gct-2025-superbet-classic-romania',9,'40/5400+30:1800+30','2025-05-07','2025-05-16',['https://www.chess.com/news/view/2025-gct-superbet-chess-classic-romania-round-1']),
(2023,'World Cup 2023 Open','fide-world-cup-2023-open-section',8,'40/5400+30:1800+30','2023-07-29','2023-08-25',['https://www.fide.com/fide-world-championship-cycle-2023-2024/']),
(2023,'23rd Dubai Open | A','dubai-open-2023-group-a',9,'5400+30','2023-05-27','2023-06-04',['https://www.chessdom.com/23rd-dubai-open-a-participants/']),
(2023,'Menorca Open','menorca-open-2023',9,'5400+30','2023-04-11','2023-04-16',['https://en.chessbase.com/post/menorca-open-2023-preview']),
(2023,'Abu Dhabi Festival | Masters','2023-abu-dhabi-chess-festival--masters',9,'5400+30','2023-08-14','2023-08-25',['https://doc.fide.com/docs/CALENDAR/2023/Regulations_ADCF_29.pdf']),
(2025,'Norway Chess 2025','norway-chess-2025--open',10,'40/7200:0+10','2025-05-26','2025-06-06',['https://en.chessbase.com/newsroom/post/norway-chess-2025-live?page=0']),
]
EXPECTED={'candidate_games.jsonl':'a5797ed3990723b3320e19c22636a1f127085affd6b3d37b58b5a503ef171749','classical_historical.jsonl':'482e2f12ee108e0eec0c50e9ef173e0e23cafe24f1c8385f2b833464056e595b','classical_recent_validation.jsonl':'1117173c7e43f9a95aa30f1c559f9f8afbc1955a15a982f59f592ffa5e469acf','wcc_holdout.jsonl':'dc497f46aaed52a36f5c1bb23c1db6c4fc3bb2bf6d78e0eb746ea4c29b3499c8'}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def semantic(rows):return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig') as f:return [json.loads(l) for l in f if l.strip()]
def write(p,rows):
    with p.open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def scope(d,rule):
    y,event,slug,n,tc,lo,hi,urls=rule
    if not(d['reported_year']==str(y) and d['event']==event and d['target_id_confirmed'] and d['previously_eligible'] and d['format_status']=='unknown' and not d['review_reason'] and not d['time_controls']):return False
    if not d['game_urls']:return False
    for url in d['game_urls']:
        p=urlparse(url); parts=p.path.strip('/').split('/')
        if p.scheme!='https' or p.netloc!='lichess.org' or len(parts)!=5 or parts[:2]!=['broadcast',slug]:return False
        pat=r'round-(\d+)-game-[12]' if event=='World Cup 2023 Open' else r'round-(\d+)'
        m=re.fullmatch(pat,parts[2]);
        if not m or not 1<=int(m[1])<=n:return False
        if not all(re.fullmatch(r'[A-Za-z0-9]{8}',x) for x in parts[3:]):return False
        # Main round identifiers must be consistent for events whose PGN rounds
        # use the same numbering. Norway and World Cup use different PGN numbers.
        if event not in ('Norway Chess 2025','World Cup 2023 Open'):
            r=re.fullmatch(r'(\d+)(?:\.\d+)?',str(d['round']))
            if not r or int(r[1])!=int(m[1]):return False
        if event=='Norway Chess 2025':
            r=re.fullmatch(r'(\d+)(?:\.\d+)?',str(d['round']))
            if not r or int(r[1])!=2*int(m[1])-1:return False
    return True

def collision(a,b):
    x,y=a['moves_uci'],b['moves_uci']; n=min(len(x),len(y));return n>=12 and x[:n]==y[:n] or x==y

def promote(g,d,r):
    require(g['game_id']==d['game_id'] and g['source'] in ('lichess_archive','lichess_dataset') and g['time_class']=='unknown' and g['split_candidate']=='historical_train_candidate','Candidate mismatch: '+g['game_id'])
    require(not g.get('time_control_raw') or str(g['time_control_raw']).strip() in ('?','-','None'),'Existing time-control evidence: '+g['game_id'])
    require((g['white_id'],g['black_id'])==(d['white_id'],d['black_id']),'Identity mismatch: '+g['game_id'])
    require(g['date_max_source_reported']<='2025-11-30' and r[6]<='2025-11-30','Split mismatch')
    out=dict(g);out['time_class']='classical';out['time_class_evidence']=['published_event_rules_and_main_round_broadcast']
    out['metadata_recovery']={'original_time_control_raw':g.get('time_control_raw'),'original_time_class':g['time_class'],'event_date_interval':[r[5],r[6]],'event_date_interval_is_not_game_date':True,'source_reported_date_outside_event':any(not r[5]<=v<=r[6] for v in d['date_candidates']),'rule_source_urls':r[7],'broadcast_game_urls':d['game_urls'],'control_status':'published_event_schedule' if r[4] else 'conflicting_schedule_unresolved'}
    if r[4]:out['time_control_raw']=r[4]
    return out

def self_test():
    r=RULES[0]; d={'reported_year':'2025','event':r[1],'target_id_confirmed':True,'previously_eligible':True,'format_status':'unknown','review_reason':None,'time_controls':[],'round':'1.2','game_urls':['https://lichess.org/broadcast/'+r[2]+'/round-1/12345678/ABCDEFGH']}
    assert scope(d,r);assert not scope(dict(d,game_urls=[d['game_urls'][0].replace('round-1','tiebreak')]),r);assert not scope(dict(d,target_id_confirmed=False),r);assert not scope(dict(d,time_controls=['3+2']),r)
    assert collision({'moves_uci':['a']*12},{'moves_uci':['a']*13});assert not collision({'moves_uci':['a']*12},{'moves_uci':['b']*12})
    print('Event scope and duplicate safeguards self-tests passed')

def main():
    self_test()
    for name,h in EXPECTED.items():require(digest(OLD/name)==h,'Frozen V2 changed: '+name)
    ds=read(INV/'game_metadata_review.jsonl');require(semantic(ds)==INVENTORY_SEMANTIC,'Inventory differs from reviewed upload')
    base=read(OLD/'candidate_games.jsonl');hist=read(OLD/'classical_historical.jsonl');recent=read(OLD/'classical_recent_validation.jsonl');wcc=read(OLD/'wcc_holdout.jsonl');byid={g['game_id']:g for g in base}
    require(len(byid)==len(base)==1118 and len(hist)==141 and len(recent)==107 and len(wcc)==6,'Frozen counts changed')
    proposals=[]
    for d in ds:
        matches=[r for r in RULES if scope(d,r)]
        require(len(matches)<=1,'Ambiguous rule')
        if matches:proposals.append(promote(byid[d['game_id']],d,matches[0]))
    require(len(proposals)==EXPECTED_PROPOSALS,'Unexpected reviewed count')
    added=[];skipped=[]
    # Preserve every original training and validation row; only reject new collisions.
    for g in sorted(proposals,key=lambda g:(-len(g['moves_uci']),g['game_id'])):
        hit=next((h for h in hist+recent+wcc+added if collision(g,h)),None)
        if hit:skipped.append({'game_id':g['game_id'],'reason':'complete_or_prefix_overlap','other_id':hit.get('game_id',hit.get('move_fingerprint'))});continue
        added.append(g)
    OUT.mkdir(parents=True,exist_ok=True)
    upgraded={g['game_id']:g for g in added}
    write(OUT/'candidate_games.jsonl',[upgraded.get(g['game_id'],g) for g in base]);write(OUT/'classical_historical.jsonl',hist+added);write(OUT/'classical_recent_validation.jsonl',recent);write(OUT/'recovered_games.jsonl',added);write(OUT/'overlap_exclusions.jsonl',skipped)
    # Use original holdout bytes unchanged, not reserialized.
    (OUT/'wcc_holdout.jsonl').write_bytes((OLD/'wcc_holdout.jsonl').read_bytes())
    for name,h in EXPECTED.items():require(digest(OLD/name)==h,'Frozen V2 changed: '+name)
    report={'reviewed_proposals':len(proposals),'added_historical_classical':len(added),'historical_classical_total':len(hist)+len(added),'recent_classical_unchanged':len(recent),'overlap_exclusions':len(skipped),'recovered_by_event':dict(collections.Counter(g['event']+' / '+g['date_min_source_reported'][:4] for g in added)),'recovered_with_schedule':sum(g['metadata_recovery']['control_status']=='published_event_schedule' for g in added),'recovered_with_unresolved_schedule':sum(g['metadata_recovery']['control_status']!='published_event_schedule' for g in added),'source_dates_outside_event_interval':sum(g['metadata_recovery']['source_reported_date_outside_event'] for g in added),'historical_by_player':{p:sum(p in (g['white_id'],g['black_id']) for g in hist+added) for p in ('gukesh','sindarov')},'frozen_input_sha256':EXPECTED,'output_sha256':{p.name:digest(p) for p in OUT.glob('*.jsonl')},'warnings':['Event-level format and time control verified, not every individual game or exact day. Original reported dates retained; use only coarse chronology.','Tata Steel 2025 clock schedule intentionally unresolved due to conflicting descriptions.','Norway Chess 2025 has no additional time grant at move 40, only increment starting move 41.','No name-only identity promotion, no TWIC training copies, no training or modification of existing weights.','Prefix screening is conservative; not a complete proof of deduplication.']}
    (OUT/'recovery_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2));print('Output:',OUT)

INVENTORY_SEMANTIC='d02af2fa77afa18c8a852ee7abfd152d38d5812ddc6ac48bd481e5bcf89fe0a7'
EXPECTED_PROPOSALS=133
if __name__=='__main__':main()
