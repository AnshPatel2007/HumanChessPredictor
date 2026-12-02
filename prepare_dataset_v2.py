"""Corrected provisional preparation. Run after audit_games.py from project root.
Keeps v1 untouched; no downloads, no training and no TWIC training copies.
Chronology uses conservative source-reported date ranges, not verified game dates.
"""
from __future__ import annotations
import collections as C
import datetime as dt
import json, re
from pathlib import Path
from prepare_dataset import (source, url_id, time_class, BAD, FIDE, write_jsonl, ref)
from collect_lichess import normalize

AUDIT = Path('data/audit/audit_records.jsonl')
OUT = Path('data/prepared/v2_review')
HIST_END = '2025-11-30'
DEV_END = '2026-10-31'
OPEN = {'lichess_dataset', 'lichess_archive'}
# Exact event + year, main rounds only, and never override an explicitly fast control.
# Sources document event format, not the date of an individual game.
EVENTS = {
    (2026, 'Tata Steel Chess Masters'): (13, 'https://tatasteelchess.com/en/format'),
    (2026, 'Olymp 2026 Open'): (11, 'https://handbook.fide.com/files/handbook/Olympiad2026MainCompetition.pdf'),
    (2026, 'Sinquefield Cup'): (9, 'https://grandchesstour.org/tours/2026/tournaments/2026-sinquefield-cup/'),
    (2026, 'Super Chess Classic Romania'): (9, 'https://grandchesstour.org/tours/2026/tournaments/2026-super-chess-classic-romania/'),
}


def canonical_id(value):
    s = str(value or '').strip()
    m = re.fullmatch(r'(?:https?://ratings\.fide\.com/profile/)?(\d+)/?', s, re.I)
    return m.group(1) if m else None


def identity_ok(r):
    found = False
    for color in ('White','Black'):
        p = r[color.lower()+'_id']
        if p in FIDE:
            found = True
            h = r['headers']
            if canonical_id(h.get(color+'FideId') or h.get(color+'FIDEId')) != FIDE[p]:
                return False
    return found


def compatible_players(rows):
    # IDs, when available, dominate names. Missing opponent IDs are not conflicts
    # if normalized opponent names match one of the identified copies.
    for color in ('White','Black'):
        side = color.lower()+'_id'
        targets = {r[side] for r in rows if r[side] in FIDE}
        if len(targets)>1: return False
        if targets and any(r[side] not in targets for r in rows): return False
        ids = {canonical_id(r['headers'].get(color+'FideId') or r['headers'].get(color+'FIDEId')) for r in rows}-{None}
        if len(ids)>1: return False
        if not targets:
            names={normalize(r['headers'].get(color)) for r in rows if not canonical_id(r['headers'].get(color+'FideId') or r['headers'].get(color+'FIDEId'))}
            allnames={normalize(r['headers'].get(color)) for r in rows if canonical_id(r['headers'].get(color+'FideId') or r['headers'].get(color+'FIDEId'))}
            if len(names)>1 or (allnames and not names.issubset(allnames)): return False
    return True


def classify(r):
    h=r['headers']; raw=str(h.get('TimeControl') or '').strip().lower()
    event=str(h.get('Event') or '')
    text=' '.join(str(h.get(k) or '') for k in ('Event','BroadcastName','StudyName','ChapterName','Round'))
    if re.search(r'\b(?:rapid|blitz|armageddon|tiebreaks?|tie.breaks?|bullet|playzone)\b',text,re.I):
        return 'fast_or_tiebreak','event_label'
    base=time_class(h)
    if base=='fast_candidate': return 'fast_or_tiebreak','explicit_time_control'
    if base=='classical_candidate': return 'classical','explicit_time_control'
    # Handle PGN staged seconds and human-readable staged minutes, not ambiguous 90+30.
    if re.search(r'\b40\s*/\s*(?:5400|6000|7200)(?:\D|$)',raw) or re.search(r'\b(?:90|100|120)\s*min(?:ute)?s?\b',raw) or re.search(r'\b40\s*/\s*(?:90|100|120)\s*\+\s*\d+\s*\+\s*\d+\s*s/move',raw):
        return 'classical','explicit_staged_control'
    if re.fullmatch(r'(?:180|300|600|900|1200|1500)(?:\+\d+)?',raw):
        return 'fast_or_tiebreak','pgn_seconds_control'
    d=r.get('candidate_date') or ''
    key=(int(d[:4]) if d[:4].isdigit() else 0,event)
    rule=EVENTS.get(key)
    m=re.fullmatch(r'(\d+)(?:\.\d+)?',str(h.get('Round') or ''))
    if rule and m and 1<=int(m.group(1))<=rule[0] and raw in ('','?','-','none'):
        return 'classical',rule[1]
    return 'unknown','insufficient_format_evidence'


def date_range(rows):
    dates=sorted({r.get('candidate_date') for r in rows if r.get('candidate_date')})
    if not dates: return None,None,None
    try:
        a,b=map(dt.date.fromisoformat,(dates[0],dates[-1]))
    except ValueError: return None,None,None
    # No exact day invented. Quarantine large discrepancies and boundary crossings.
    if (b-a).days>45: return dates[0],dates[-1],None
    if dates[-1]<=HIST_END: return dates[0],dates[-1],'historical_train_candidate'
    if dates[0]>HIST_END and dates[-1]<=DEV_END: return dates[0],dates[-1],'recent_validation_candidate'
    return dates[0],dates[-1],None


def build(records):
    groups=C.defaultdict(list); url_fps=C.defaultdict(set)
    for r in records:
        fp=r.get('move_fingerprint'); uid=url_id(r)
        if fp: groups[fp].append(r)
        if fp and uid: url_fps[uid].add(fp)
    bad_urls={u for u,f in url_fps.items() if len(f)>1}
    games=[]; review=[]; holdout=[]
    for fp,group in sorted(groups.items()):
        if any(r.get('wcc_round') for r in group):
            w=[r for r in group if source(r)=='broadcast_api' and r.get('wcc_round') in range(1,7) and identity_ok(r) and not BAD.intersection(r['flags']) and not r['errors'] and r['clock_plies']>0]
            if w: holdout.append(max(w,key=lambda r:r['clock_plies']))
            else: review.append({'game_id':fp,'reason':'holdout_review'})
            continue
        copies=[r for r in group if source(r) in OPEN and not BAD.intersection(r['flags']) and not r['errors'] and r['plies']>0]
        candidates=[r for r in copies if identity_ok(r)]
        reason=None
        if not candidates: reason='no_valid_open_copy_with_numeric_or_url_fide_id'
        elif not compatible_players(copies): reason='identity_conflict'
        elif len({r['result'] for r in copies})!=1: reason='result_conflict'
        elif any(url_id(r) in bad_urls for r in copies): reason='same_url_different_moves'
        if reason:
            review.append({'game_id':fp,'reason':reason,'records':[ref(r) for r in group]}); continue
        a,b,split=date_range(copies)
        if not split:
            review.append({'game_id':fp,'reason':'date_missing_conflict_or_split_boundary','date_min':a,'date_max':b,'records':[ref(r) for r in group]}); continue
        kinds=[classify(r) for r in copies]
        classes={x[0] for x in kinds}-{'unknown'}
        if len(classes)>1:
            review.append({'game_id':fp,'reason':'format_conflict','records':[ref(r) for r in group]}); continue
        tc=next(iter(classes),'unknown')
        best=max(candidates,key=lambda r:(r['clock_plies'],classify(r)[0]==tc,source(r)=='lichess_archive'))
        h=best['headers']; g={'game_id':fp,'source':source(best),'date_min_source_reported':a,'date_max_source_reported':b,'date_status':'not_verified','split_candidate':split,'time_class':tc,'time_class_evidence':sorted({e for k,e in kinds if k==tc}),'event':h.get('Event'),'round':h.get('Round'),'white_id':best['white_id'],'black_id':best['black_id'],'white':h.get('White'),'black':h.get('Black'),'white_elo':h.get('WhiteElo'),'black_elo':h.get('BlackElo'),'time_control_raw':h.get('TimeControl'),'moves_uci':best['moves_uci'],'post_move_clock_seconds':best['post_move_clock_seconds'],'result':best['result'],'source_ref':ref(best),'source_provenance':best.get('provenance',{}),'open_copies':[ref(r) for r in copies]}
        games.append(g)
    return games,review,holdout


def self_test():
    assert canonical_id('https://ratings.fide.com/profile/46616543')=='46616543'
    assert canonical_id('14205483')=='14205483'
    assert canonical_id('https://example.com/profile/46616543') is None
    r={'white_id':'gukesh','black_id':'name:opponent','headers':{'WhiteFideId':'https://ratings.fide.com/profile/46616543','Event':'Tata Steel Chess Masters','Round':'2.2'},'candidate_date':'2026-01-17'}
    assert identity_ok(r) and classify(r)[0]=='classical'
    r['headers']['TimeControl']='3+2'; assert classify(r)[0]=='fast_or_tiebreak'
    r['headers']['TimeControl']='40/5400+30:1800+30'; assert classify(r)[0]=='classical'
    assert date_range([{'candidate_date':'2025-11-30'},{'candidate_date':'2025-12-01'}])[2] is None
    assert date_range([{'candidate_date':'2026-03-02'},{'candidate_date':'2026-03-21'}])[2]=='recent_validation_candidate'
    print('v2 self-tests passed')


def main():
    self_test()
    records=[json.loads(l) for l in AUDIT.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    games,review,holdout=build(records)
    OUT.mkdir(parents=True,exist_ok=True)
    write_jsonl(OUT/'candidate_games.jsonl',games)
    write_jsonl(OUT/'classical_historical.jsonl',[g for g in games if g['time_class']=='classical' and g['split_candidate']=='historical_train_candidate'])
    write_jsonl(OUT/'classical_recent_validation.jsonl',[g for g in games if g['time_class']=='classical' and g['split_candidate']=='recent_validation_candidate'])
    write_jsonl(OUT/'review_groups.jsonl',review)
    write_jsonl(OUT/'wcc_holdout.jsonl',sorted(holdout,key=lambda r:r['wcc_round']))
    counts={}
    for p in FIDE:
        counts[p]=dict(C.Counter(g['split_candidate']+' / '+g['time_class'] for g in games if p in (g['white_id'],g['black_id'])))
    report={'audit_records':len(records),'unique_provisional_candidates':len(games),'by_source':dict(C.Counter(g['source'] for g in games)),'by_player_split_and_format':counts,'classical_historical_games':sum(g['time_class']=='classical' and g['split_candidate']=='historical_train_candidate' for g in games),'classical_recent_validation_games':sum(g['time_class']=='classical' and g['split_candidate']=='recent_validation_candidate' for g in games),'classical_candidate_events':dict(C.Counter(g['event'] for g in games if g['time_class']=='classical')),'review_reasons':dict(C.Counter(r['reason'] for r in review)),'wcc_holdout_rounds':sorted(r['wcc_round'] for r in holdout),'warnings':['Provisional chronological partitions based on source-reported dates, not verified actual dates. Do not use exact day recency or within-event order until verified.','No TWIC or standalone broadcast API training copies. WCC holdout is for evaluation only.','Name-only records excluded unless an ID-confirmed copy of the same game exists.','No training conducted; unknown and fast formats are not in classical files.','Clock values are post-move; shift before feature creation.','Some cross-source partial duplicates can remain; review before claiming a clean benchmark.']}
    (OUT/'preparation_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2));print('Output:',OUT)

if __name__=='__main__': main()
