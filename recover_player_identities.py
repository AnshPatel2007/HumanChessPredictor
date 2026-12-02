"""Tournament-roster + round-result corroboration, not a blanket name whitelist.
Read-only inputs. Train nothing. Keep source-reported dates and raw IDs intact.
"""
from pathlib import Path
import collections as C, hashlib, json, re
from urllib.parse import urlparse
import recover_event_metadata as prev

BASE=Path('data/prepared/v3_event_recovery')
INV=Path('data/prepared/v3_inventory')
OUT=Path('data/prepared/v3_identity_recovery')
FIDE={'gukesh':'46616543','sindarov':'14205483'}
NAMES={'gukesh':'Gukesh D','sindarov':'Sindarov, Javokhir'}
G,S=NAMES.values()
M='Tata Steel Chess 2023 Masters'; T='Tata Steel Chess 2023 Challengers'; H='5th Sharjah Masters'
DATES=['14','15','16','17','19','20','21','22','24','25']
# Official Masters schedule and published Challengers round results.
MASTERS=[(G,'Ding, Liren','0-1'),('Giri, Anish',G,'1-0'),(G,'Abdusattorov, Nodirbek','1/2-1/2'),('Van Foreest, Jorden',G,'1/2-1/2'),(G,'Rapport, Richard','1/2-1/2'),('Caruana, Fabiano',G,'1-0'),(G,'So, Wesley','0-1'),(G,'Maghsoodloo, Parham','1-0'),('Carlsen, Magnus',G,'1/2-1/2'),(G,'Praggnanandhaa R','1-0')]
CHALLENGERS=[('Donchenko, Alexander',S,'1/2-1/2'),('Ivic, Velimir',S,'1/2-1/2'),(S,'Vaishali, Rameshbabu','1-0'),('Adhiban, B.',S,'1/2-1/2'),(S,'Pechac, Jergus','1-0'),('Supi, Luis Paulo',S,'1/2-1/2'),(S,'Roebers, Eline','1-0'),('Yilmaz, Mustafa',S,'1-0'),(S,'Mishra, Abhimanyu','1-0'),("L'Ami, Erwin",S,'1/2-1/2')]
# Only round entries whose white, black and result were independently checked.
SHARJAH=[(1,G,'Sanal, Vahap','1-0'),(1,'Saeed, Ishaq',S,'0-1'),(2,S,G,'1-0'),(3,G,'Suleymanli, Aydin','1-0'),(3,'Idani, Pouya',S,'1/2-1/2'),(4,'Indjic, Aleksandar',G,'1/2-1/2'),(5,G,'Sethuraman, S.P.','1/2-1/2'),(5,'Petrosyan, Manuel',S,'1-0'),(7,G,'Yilmaz, Mustafa','1/2-1/2'),(7,'Fedoseev, Vladimir',S,'0-1'),(8,'Idani, Pouya',G,'1/2-1/2'),(8,S,'Sargsyan, Shant','1/2-1/2'),(9,G,'Abasov, Nijat','1-0'),(9,'Sarana, Alexey',S,'1/2-1/2')]
ROSTERS={M:'https://s3.chess-results.com/tnr719076.aspx?SNode=S0&lan=1',T:'https://s1.chess-results.com/tnr719079.aspx?SNode=S0&lan=-379',H:'https://s4.chess-results.com/tnrWZ.aspx?lan=1&tno=617267'}
ROUND_URLS={1:'https://s3.chess-results.com/test/partiesuche.aspx?art=4&lan=4&rd=1&tnr=617267',4:'https://s2.chess-results.com/Test/partiesuche.aspx?art=4&lan=28&rd=4&tnr=617267'}
SLUG={M:'tata-steel-masters-2023',T:'tata-steel-challengers-2023',H:'sharjah-masters-2022'}
TC={M:'40/6000+30:20/3000+30:900+30',T:'40/6000+30:20/3000+30:900+30',H:'5400+30'}
TIME_URL={M:'https://en.chessbase.com/post/tata-steel-chess-2023-live',T:'https://en.chessbase.com/post/tata-steel-chess-2023-live',H:'https://theweekinchess.com/html/twic1438.html'}
EXPECTED={'candidate_games.jsonl':'7b4865232711b07b647770bc77e64ffb9a46732cb0a8558612de43eda92507e5','classical_historical.jsonl':'cc4f4264633f05ddaf9ea0c494bbd0df5102cf137db3fc281dfc3318b2c01927','classical_recent_validation.jsonl':prev.EXPECTED['classical_recent_validation.jsonl'],'wcc_holdout.jsonl':prev.EXPECTED['wcc_holdout.jsonl']}

def evidence():
    out=[]
    for e,entries in ((M,MASTERS),(T,CHALLENGERS)):
        for i,(w,b,r) in enumerate(entries,1):
            day='18' if e==T and i==5 else DATES[i-1]
            url='https://history.tatasteelchess.com/archive/tournament?group=1&id=93&type=schedule' if e==M else 'https://theweekinchess.com/chessnews/events/85th-tata-steel-2023'
            out.append(dict(event=e,round=i,white=w,black=b,result=r,verified_date='2023-01-'+day,round_source=url))
    for i,w,b,r in SHARJAH:
        out.append(dict(event=H,round=i,white=w,black=b,result=r,verified_date=None,round_source=ROUND_URLS.get(i,f'https://chess-results.com/test/partiesuche.aspx?art=4&lan=24&rd={i}&tnr=617267')))
    return out

def scope(d,e):
    if not (d['event']==e['event'] and d['reported_year']==('2022' if e['event']==H else '2023') and d['white']==e['white'] and d['black']==e['black'] and d['review_reason']=='no_valid_open_copy_with_numeric_or_url_fide_id' and not d['target_id_confirmed'] and not d['previously_eligible']):return False
    m=re.fullmatch(r'(\d+)(?:\.\d+)?',str(d['round']))
    if not m or int(m[1])!=e['round'] or not d['game_urls']:return False
    for u in d['game_urls']:
        p=urlparse(u); s=p.path.strip('/').split('/')
        if p.scheme!='https' or p.netloc!='lichess.org' or len(s)!=5 or s[:3]!=['broadcast',SLUG[e['event']],f"round-{e['round']}"] or not all(re.fullmatch('[A-Za-z0-9]{8}',a) for a in s[3:]):return False
    return True

def select_inventory(ds):
    out={}
    for e in evidence():
        hits=[d for d in ds if scope(d,e)]
        prev.require(len(hits)==1,'Missing/ambiguous reviewed match: '+str(e))
        d=hits[0];prev.require(d['game_id'] not in out,'Duplicate evidence')
        out[d['game_id']]=(d,e)
    return out

def self_test():
    es=evidence();assert len(es)==34
    assert next(e for e in es if e['event']==T and e['round']==10)['verified_date']=='2023-01-25'
    e=es[0];d={'event':M,'reported_year':'2023','white':G,'black':e['black'],'review_reason':'no_valid_open_copy_with_numeric_or_url_fide_id','target_id_confirmed':False,'previously_eligible':False,'round':'1.3','game_urls':['https://lichess.org/broadcast/tata-steel-masters-2023/round-1/ABCDEFGH/abcdefgh']}
    assert scope(d,e) and not scope(dict(d,round='2'),e) and not scope(dict(d,white='Other'),e)
    print('Identity evidence and exact round scope self-tests passed')

def main():
    import chess
    import prepare_dataset_v2 as prep
    from prepare_dataset import BAD, source, url_id, ref
    self_test()
    for n,h in EXPECTED.items():prev.require(prev.digest(BASE/n)==h,'Input changed: '+n)
    ds=prev.read(INV/'game_metadata_review.jsonl');prev.require(prev.semantic(ds)==prev.INVENTORY_SEMANTIC,'Inventory changed')
    selected=select_inventory(ds)
    raw_report=json.loads((INV/'expanded_report.json').read_text(encoding='utf-8-sig'))
    for p,h in raw_report['raw_sha256'].items():prev.require(prev.digest(Path(p))==h,'Raw source changed: '+p)
    rows=prev.read(INV/'audit_records.jsonl');prev.require(len(rows)==4520,'Audit count changed')
    groups=C.defaultdict(list);urls=C.defaultdict(set)
    for r in rows:
        if r['move_fingerprint']:
            groups[r['move_fingerprint']].append(r)
            if url_id(r):urls[url_id(r)].add(r['move_fingerprint'])
    base=prev.read(BASE/'candidate_games.jsonl');hist=prev.read(BASE/'classical_historical.jsonl');recent=prev.read(BASE/'classical_recent_validation.jsonl');wcc=prev.read(BASE/'wcc_holdout.jsonl')
    prev.require((len(base),len(hist),len(recent),len(wcc))==(1118,274,107,6),'Dataset counts changed')
    added=[];skipped=[]
    for fp,(d,e) in sorted(selected.items()):
        try:
            copies=[r for r in groups[fp] if source(r) in prep.OPEN and not BAD.intersection(r['flags']) and not r['errors'] and r['plies']>0]
            prev.require(bool(copies),'No legal open copy')
            prev.require(not any(r.get('wcc_round') for r in groups[fp]),'Championship overlap')
            prev.require(prep.compatible_players(copies),'Identity conflict')
            for r in copies:
                h=r['headers'];prev.require((h.get('Event'),h.get('White'),h.get('Black'),r['result'])==(e['event'],e['white'],e['black'],e['result']),'Pairing or result mismatch')
                prev.require(url_id(r) and len(urls[url_id(r)])==1 and url_id(r) in {u.split('/')[-1] for u in d['game_urls']},'URL ambiguity')
                prev.require(prep.classify(r)[0] in ('unknown','classical'),'Fast format conflict')
                control=h.get('TimeControl');prev.require(not control or control in ('?','-','None',TC[e['event']]),'Conflicting control')
                for side in ('White','Black'):
                    target=next((p for p,n in NAMES.items() if n==h[side]),None)
                    if target:
                        prev.require(r[side.lower()+'_id']==target,'Target alias mismatch')
                        raw_id=h.get(side+'FideId') or h.get(side+'FIDEId');prev.require(not raw_id or prep.canonical_id(raw_id)==FIDE[target],'Conflicting FIDE ID')
            best=max(copies,key=lambda r:(r['clock_plies'],source(r)=='lichess_archive'));h=best['headers'];moves=best['moves_uci'];board=chess.Board()
            for m in moves:board.push_uci(m)
            prev.require(hashlib.sha256((chess.Board().fen()+'|'+' '.join(moves)).encode()).hexdigest()==fp,'Fingerprint mismatch')
            dates=sorted({r['candidate_date'] for r in copies if r['candidate_date']});prev.require(dates and all(v[:4]==d['reported_year'] for v in dates),'Date outside reviewed year')
            g={'game_id':fp,'source':source(best),'date_min_source_reported':dates[0],'date_max_source_reported':dates[-1],'date_status':'round_date_verified_separately' if e['verified_date'] else 'event_interval_only','split_candidate':'historical_train_candidate','time_class':'classical','time_class_evidence':['published_event_time_control_and_round_pairing'],'event':e['event'],'round':str(e['round']),'white_id':best['white_id'],'black_id':best['black_id'],'white':h['White'],'black':h['Black'],'white_elo':h.get('WhiteElo'),'black_elo':h.get('BlackElo'),'time_control_raw':TC[e['event']],'moves_uci':moves,'post_move_clock_seconds':best['post_move_clock_seconds'],'result':best['result'],'source_ref':ref(best),'source_provenance':best.get('provenance',{}),'open_copies':[ref(r) for r in copies],'identity_recovery':{'method':'published_fide_id_roster_and_round_pairing_color_result','target_fide_ids':{p:FIDE[p] for p in (best['white_id'],best['black_id']) if p in FIDE},'roster_source':ROSTERS[e['event']],'round_source':e['round_source'],'time_control_source':TIME_URL[e['event']],'verified_round_date':e['verified_date'],'original_reported_dates':dates,'date_disagreement':bool(e['verified_date'] and any(x!=e['verified_date'] for x in dates)),'broadcast_game_urls':d['game_urls'],'original_time_control_raw':h.get('TimeControl')}}
            prev.require(fp not in {x['game_id'] for x in base},'Already in candidate dataset')
            prev.require(not any(prev.collision(g,x) for x in base+hist+recent+wcc+added),'Complete or prefix overlap')
            added.append(g)
        except (RuntimeError,ValueError,KeyError) as exc:skipped.append({'game_id':fp,'reason':str(exc)})
    OUT.mkdir(parents=True,exist_ok=True)
    prev.write(OUT/'candidate_games.jsonl',base+added);prev.write(OUT/'classical_historical.jsonl',hist+added)
    for n in ('classical_recent_validation.jsonl','wcc_holdout.jsonl'):(OUT/n).write_bytes((BASE/n).read_bytes())
    prev.write(OUT/'identity_recovered_games.jsonl',added);prev.write(OUT/'identity_exclusions.jsonl',skipped)
    for n,h in EXPECTED.items():prev.require(prev.digest(BASE/n)==h,'Input changed during run')
    report={'reviewed_pairings':len(selected),'added':len(added),'excluded':skipped,'historical_total':len(hist)+len(added),'recent_unchanged':len(recent),'added_by_event':dict(C.Counter(g['event'] for g in added)),'historical_by_player':{p:sum(p in (g['white_id'],g['black_id']) for g in hist+added) for p in FIDE},'verified_round_dates':sum(bool(g['identity_recovery']['verified_round_date']) for g in added),'source_date_disagreements':sum(g['identity_recovery']['date_disagreement'] for g in added),'output_sha256':{p.name:prev.digest(p) for p in OUT.glob('*.jsonl')},'warnings':['Independent roster and pairing evidence corroborates identity, not every move or clock. No raw header rewritten.','Sharjah exact dates not independently verified. Tata verified round dates stored separately.','Only Lichess open-source move sequences retained. Other sources supply factual metadata only.','Conservative complete/prefix screening; no training or changes to frozen models.']}
    (OUT/'identity_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2));print('Output:',OUT)

if __name__=='__main__':main()
