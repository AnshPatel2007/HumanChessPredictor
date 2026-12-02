"""Read-only audit of expanded historical collection; outputs isolated from frozen V2.
Run in ChessPredictor project root with existing venv. Does not train or update models.
"""
from __future__ import annotations
import collections as C
import csv
import hashlib
import json
from pathlib import Path

RAW=Path('data/raw')
NEW=RAW/'broadcasts/2020-01_2025-11_archive/target_rows.jsonl'
OLD=Path('data/prepared/v2_review')
OUT=Path('data/prepared/v3_inventory')
EXPECTED='dd560218ae57d77ac2a5747b42dbd58520ad6bf7f25731d8bc76a979571cb655'

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return [json.loads(l) for l in f if l.strip()]
def write(p,rows):
    with p.open('w',encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
def counts(xs): return dict(C.Counter(xs))
def compare(old,new):
    a={r['game_id']:r for r in old}; b={r['game_id']:r for r in new}
    if len(a)!=len(old) or len(b)!=len(new): raise ValueError('Duplicate candidate ID')
    same=a.keys()&b.keys()
    return {'old':len(a),'expanded':len(b),'retained':len(same),'added':len(b.keys()-a.keys()),'no_longer_eligible':len(a.keys()-b.keys()),'retained_with_more_clock_plies':sum(sum(x is not None for x in b[k]['post_move_clock_seconds'])>sum(x is not None for x in a[k]['post_move_clock_seconds']) for k in same),'retained_with_changed_date_range':sum(any(a[k].get(f)!=b[k].get(f) for f in ('date_min_source_reported','date_max_source_reported')) for k in same)}
def self_test():
    a={'game_id':'a','post_move_clock_seconds':[None]}; b={'game_id':'b','post_move_clock_seconds':[1]}
    c=dict(a,post_move_clock_seconds=[10]); r=compare([a],[b,c]); assert r['added']==1 and r['retained']==1 and r['retained_with_more_clock_plies']==1
    assert compare([a],[b])['no_longer_eligible']==1
    print('Candidate comparison self-tests passed')

def main():
    import audit_games as audit
    import prepare_dataset_v2 as prep
    from prepare_dataset import source, url_id, BAD, FIDE, ref
    self_test(); prep.self_test()
    if not NEW.is_file() or digest(NEW)!=EXPECTED: raise RuntimeError('Expanded archive missing or checksum differs from uploaded file')
    files=['candidate_games.jsonl','classical_historical.jsonl','classical_recent_validation.jsonl','wcc_holdout.jsonl']
    frozen={name:digest(OLD/name) for name in files}
    baseline=read(OLD/files[0]); baseline_ids={g['game_id'] for g in baseline}
    old_hist=read(OLD/files[1]); old_recent=read(OLD/files[2]); old_wcc=read(OLD/files[3]);
    if (len(baseline),len(old_hist),len(old_recent),len(old_wcc))!=(1118,141,107,6): raise RuntimeError('Original V2 dataset differs from expected counts; stop for review')
    paths=sorted(RAW.rglob('target_rows.jsonl'))
    raw_hashes={str(p):digest(p) for p in paths}
    all_records=[]
    for p in paths:
        print('Auditing',p,flush=True)
        with p.open(encoding='utf-8-sig') as f:
            for n,l in enumerate(f,1):
                if l.strip(): all_records.append(audit.record(json.loads(l),p,n))
    if len(all_records)!=4520: raise RuntimeError(f'Expected 4520 raw records; got {len(all_records)}. Review paths before continuing.')
    # Apply unchanged strict v2 criteria first; no new identity or format assumptions.
    games,review,holdout=prep.build(all_records)
    hist=[g for g in games if g['time_class']=='classical' and g['split_candidate']=='historical_train_candidate']
    recent=[g for g in games if g['time_class']=='classical' and g['split_candidate']=='recent_validation_candidate']
    # Keep a review inventory for all open-copy candidates, including name-only games.
    groups=C.defaultdict(list)
    for r in all_records:
        if r['move_fingerprint'] and source(r) in prep.OPEN and not r.get('wcc_round') and not BAD.intersection(r['flags']) and not r['errors'] and r['plies']>0:
            groups[r['move_fingerprint']].append(r)
    inventory=C.defaultdict(list); eligible={g['game_id']:g for g in games}; reasons={r['game_id']:r['reason'] for r in review}
    details=[]
    for fp,rs in sorted(groups.items()):
        best=max(rs,key=lambda r:(prep.identity_ok(r),r['clock_plies'],source(r)=='lichess_archive'))
        h=best['headers']; d=best.get('candidate_date') or ''
        # Event name and reported year are inventory keys, not proof of same event.
        key=(d[:4] or 'unknown',h.get('Event') or '?')
        g=eligible.get(fp); kind=g['time_class'] if g else 'excluded'
        detail={'game_id':fp,'event':key[1],'reported_year':key[0],'date_candidates':sorted({r['candidate_date'] for r in rs if r['candidate_date']}),'round':h.get('Round'),'white':h.get('White'),'black':h.get('Black'),'white_id':best['white_id'],'black_id':best['black_id'],'target_id_confirmed':any(prep.identity_ok(r) for r in rs),'format_status':kind,'review_reason':reasons.get(fp),'format_evidence':sorted({prep.classify(r)[0]+' / '+prep.classify(r)[1] for r in rs}),'time_controls':sorted({str(r['headers']['TimeControl']) for r in rs if r['headers'].get('TimeControl')}),'broadcast_labels':sorted({r['headers'][k] for r in rs for k in ('BroadcastName','StudyName') if r['headers'].get(k)}),'game_urls':sorted({r['headers']['GameURL'] for r in rs if r['headers'].get('GameURL')}),'clock_plies':max(r['clock_plies'] for r in rs),'source_copies':[ref(r) for r in rs],'previously_eligible':fp in baseline_ids}
        inventory[key].append(detail); details.append(detail)
    OUT.mkdir(parents=True,exist_ok=True)
    write(OUT/'audit_records.jsonl',all_records); write(OUT/'candidate_games.jsonl',games); write(OUT/'classical_historical_candidates.jsonl',hist); write(OUT/'classical_recent_candidates.jsonl',recent); write(OUT/'review_groups.jsonl',review); write(OUT/'game_metadata_review.jsonl',details)
    # Do not generate a replacement WCC holdout; preserve original evaluation file.
    headers=['reported_year','event','unique_sequence_groups','classical_candidates','unknown_candidates','fast_candidates','excluded_candidates','without_confirmed_target_id','without_time_control_tag','gukesh_groups','sindarov_groups','time_controls','sample_broadcast_labels','sample_game_urls','review_reasons']
    with (OUT/'event_priority.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=headers); w.writeheader()
        for (y,e),rr in sorted(inventory.items(),key=lambda kv:(-sum(r['format_status'] in ('unknown','excluded') for r in kv[1]),kv[0])):
            co=C.Counter(r['format_status'] for r in rr)
            w.writerow(dict(reported_year=y,event=e,unique_sequence_groups=len(rr),classical_candidates=co['classical'],unknown_candidates=co['unknown'],fast_candidates=co['fast_or_tiebreak'],excluded_candidates=co['excluded'],without_confirmed_target_id=sum(not r['target_id_confirmed'] for r in rr),without_time_control_tag=sum(not r['time_controls'] for r in rr),gukesh_groups=sum('gukesh' in (r['white_id'],r['black_id']) for r in rr),sindarov_groups=sum('sindarov' in (r['white_id'],r['black_id']) for r in rr),time_controls=json.dumps(sorted({v for r in rr for v in r['time_controls']}),ensure_ascii=False),sample_broadcast_labels=json.dumps(sorted({v for r in rr for v in r['broadcast_labels']})[:8],ensure_ascii=False),sample_game_urls=json.dumps(sorted({v for r in rr for v in r['game_urls']})[:3]),review_reasons=json.dumps(counts(r['review_reason'] for r in rr if r['review_reason']))))
    report={'raw_records':len(all_records),'raw_records_by_source':counts(source(r) for r in all_records),'audit_flags':counts(f for r in all_records for f in r['flags']),'legal_nonempty_no_errors':sum(bool(r['moves_uci']) and not r['errors'] for r in all_records),'candidate_comparison':compare(baseline,games),'historical_classical_comparison':compare(old_hist,hist),'recent_classical_comparison':compare(old_recent,recent),'historical_by_player':{p:sum(p in (g['white_id'],g['black_id']) for g in hist) for p in FIDE},'recent_by_player':{p:sum(p in (g['white_id'],g['black_id']) for g in recent) for p in FIDE},'review_reasons':counts(r['reason'] for r in review),'event_inventory_rows':len(inventory),'open_sequence_groups_in_inventory':len(details),'expanded_holdout_rounds':sorted(r['wcc_round'] for r in holdout),'frozen_v2_sha256':frozen,'raw_sha256':raw_hashes,'warnings':['Same-source archive copies are not independent corroboration.','V2 eligibility rules reused unchanged; time controls, dates and identity still require verification.','Candidate files are not approved training data; exact sequence grouping may miss truncated games or merge distinct games.','TWIC and standalone live feed excluded from training candidates.','No original dataset, holdout or weights modified.']}
    if any(digest(OLD/name)!=h for name,h in frozen.items()) or any(digest(Path(p))!=h for p,h in raw_hashes.items()): raise RuntimeError('Input changed during audit')
    (OUT/'expanded_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False));print('Output:',OUT)
if __name__=='__main__': main()
