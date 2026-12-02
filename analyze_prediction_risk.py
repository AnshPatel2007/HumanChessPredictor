"""Offline spectator analysis of a completed simulated or public-feed journal.
Does not modify model weights, source journals, or existing live runner.
Engine WDL is a search-dependent proxy, not calibrated human outcome odds.
"""
from __future__ import annotations
import argparse, json, math, hashlib, time
from pathlib import Path
from datetime import datetime, timezone

ROOT=Path('data/models/live_spectator')
OUT=Path('data/models/risk_v1')
MODELS=('v1','dsc','adaptive')
THRESHOLDS={'inaccuracy_or_worse':.10,'mistake_or_worse':.20,'blunder':.30}

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def expected(wdl):
    return wdl[0]+.5*wdl[1]

def risk_distribution(candidates,wdls):
    require(set(candidates)==set(wdls) and bool(wdls),'Incomplete candidate evaluations')
    for w in wdls.values():require(len(w)==3 and all(math.isfinite(x) and 0<=x<=1 for x in w) and math.isclose(sum(w),1,abs_tol=1e-7),'Invalid engine WDL')
    best=max(map(expected,wdls.values())); losses={k:max(0.,best-expected(w)) for k,w in wdls.items()}
    def cat(v):
        if v+1e-12>=.30:return 'blunder'
        if v+1e-12>=.20:return 'mistake'
        if v+1e-12>=.10:return 'inaccuracy'
        return 'within_threshold'
    categories={k:cat(v) for k,v in losses.items()}; result={}
    for name in MODELS:
        p={k:c[name] for k,c in candidates.items()}; require(all(math.isfinite(x) and 0<=x<=1 for x in p.values()) and math.isclose(sum(p.values()),1,abs_tol=1e-6),'Invalid policy distribution')
        norm=sum(p.values()); p={k:x/norm for k,x in p.items()}
        result[name]={'weighted_engine_wdl':[sum(p[k]*wdls[k][i] for k in p) for i in range(3)],
          'expected_engine_score_loss':sum(p[k]*losses[k] for k in p),
          'risk_mass':{key:sum(p[k] for k in p if losses[k]+1e-12>=v) for key,v in THRESHOLDS.items()},
          'exclusive_category_mass':{key:sum(p[k] for k in p if categories[k]==key) for key in ('within_threshold','inaccuracy','mistake','blunder')}}
    return result,losses,categories

def self_test():
    c={k:dict.fromkeys(MODELS,p) for k,p in [('a',.7),('b',.2),('c',.1)]}
    r,l,cat=risk_distribution(c,{'a':[.8,.2,0],'b':[.4,.2,.4],'c':[.6,.2,.2]})
    assert cat=={'a':'within_threshold','b':'blunder','c':'mistake'}
    assert math.isclose(r['v1']['risk_mass']['mistake_or_worse'],.3)
    assert math.isclose(r['v1']['risk_mass']['blunder'],.2)
    assert math.isclose(r['v1']['expected_engine_score_loss'],.1)
    assert math.isclose(sum(r['v1']['weighted_engine_wdl']),1)
    assert math.isclose(sum(r['v1']['exclusive_category_mass'].values()),1)
    print('Risk aggregation self-tests passed',flush=True)

def read_journal(path):
    rows=[json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    require(rows and rows[0]['type']=='config','Missing journal config')
    return rows

def analyze_position(engine,board,nodes):
    import chess.engine
    legal={m.uci():m for m in board.legal_moves}; require(bool(legal),'No legal moves')
    # New game token clears search state between positions; one thread reduces variation.
    infos=engine.analyse(board,chess.engine.Limit(nodes=nodes),multipv=len(legal),game=object())
    out={}
    for i in infos:
        pv=i['pv']; m=pv[0]; k=m.uci(); require(k in legal and k not in out,'Unexpected root move')
        score=i['score'].pov(board.turn); require('wdl' in i,'Engine did not return WDL')
        w=[x/1000 for x in i['wdl'].pov(board.turn)]
        copy=board.copy(); line=[]
        for step in pv[:6]:
            require(step in copy.legal_moves,'Illegal engine continuation');line.append(copy.san(step));copy.push(step)
        piece=board.piece_at(m.from_square); facts=[f'{piece.symbol().upper()} moves from {chess.square_name(m.from_square)} to {chess.square_name(m.to_square)}']
        if board.is_capture(m):facts.append('Captures a piece or pawn')
        if board.gives_check(m):facts.append('Gives check')
        if board.is_castling(m):facts.append('Castles')
        if m.promotion:facts.append('Promotes a pawn')
        if board.is_check():facts.append('Responds to check')
        out[k]={'san':board.san(m),'wdl':w,'cp':score.score(),'mate_in':score.mate(),'depth':i.get('depth'),'pv_san':line,'board_facts':facts}
    require(set(out)==set(legal),'Engine did not evaluate every legal move; increase --nodes')
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--journal',type=Path);ap.add_argument('--nodes',type=int,default=1000000);ap.add_argument('--engine');ap.add_argument('--self-test',action='store_true');args=ap.parse_args();self_test()
    if args.self_test:return
    if args.nodes<100000:ap.error('Use at least 100000 total nodes')
    import chess, chess.engine
    from test_stockfish import locate
    source=args.journal
    if source is None:
        choices=sorted(ROOT.glob('simulation_*/events.jsonl'));require(bool(choices),'No simulation journal found');source=choices[-1]
    journal=read_journal(source); engine_path=locate(args.engine)
    engine_sha=hashlib.sha256(engine_path.read_bytes()).hexdigest();require(engine_sha=='45bc8e4969147db9c2eb533810637994619bff0eacc81ccfd9854394901bcbd0','Engine binary differs from V1')
    run=OUT/datetime.now(timezone.utc).strftime('analysis_%Y%m%dT%H%M%S_%fZ');run.mkdir(parents=True)
    board=chess.Board(); pending=None; completed=[]; skipped=0; identity=None; start=time.perf_counter()
    with chess.engine.SimpleEngine.popen_uci(str(engine_path),timeout=120) as engine, (run/'risk_predictions.jsonl').open('x',encoding='utf-8') as f:
        engine.configure({'Threads':1,'Hash':256,'UCI_ShowWDL':True});engine.ping()
        for row in journal:
            kind=row['type']
            if kind=='game_start':
                require(identity is None,'Expected single-game journal');identity=(row['white'],row['black'])
            elif kind=='prediction':
                require(pending is None and row['ply']==board.ply() and row['fen']==board.fen(),'Prediction order or FEN mismatch')
                require(identity and row['player']==identity[0 if board.turn else 1],'Player mismatch')
                candidates={c['uci']:c for c in row['candidates']};require(len(candidates)==len(row['candidates']),'Duplicate candidate')
                require(set(candidates)=={m.uci() for m in board.legal_moves},'Policy legal move mismatch')
                ev=analyze_position(engine,board,args.nodes)
                metrics,loss,cat=risk_distribution(candidates,{k:v['wdl'] for k,v in ev.items()})
                cs=[{**c,**ev[k],'expected_score_loss':loss[k],'risk_category':cat[k]} for k,c in candidates.items()]
                cs.sort(key=lambda c:(-c['v1'],c['uci']))
                pending={'ply':row['ply'],'player':row['player'],'fen':row['fen'],'active':row['active'],'prediction_utc_original':row['utc'],'legal_moves':len(cs),'metrics':metrics,'candidates':cs,'min_depth':min(c['depth'] for c in cs),'max_depth':max(c['depth'] for c in cs)}
                # Offline derivation only; this is not a live risk prediction timestamp.
                f.write(json.dumps({'type':'offline_risk_prediction',**pending},allow_nan=False)+'\n');f.flush()
            elif kind=='reveal':
                require(pending is not None and pending['ply']==row['ply']==board.ply(),'Missing or mismatched prediction')
                actual=next((c for c in pending['candidates'] if c['uci']==row['actual_uci']),None);require(actual is not None,'Illegal actual move')
                summary={'ply':row['ply'],'active':row['active'],'player':row['player'],'actual_uci':row['actual_uci'],'actual_category':actual['risk_category'],'actual_expected_score_loss':actual['expected_score_loss'],'metrics':pending['metrics'],'min_depth':pending['min_depth'],'max_depth':pending['max_depth'],'legal_moves':pending['legal_moves']}
                completed.append(summary);f.write(json.dumps({'type':'offline_reveal',**summary},allow_nan=False)+'\n');f.flush();board.push_uci(row['actual_uci']);pending=None
                if len(completed)%10==0:print(f'{len(completed)} positions analyzed',flush=True)
            elif kind=='skipped_already_received':
                require(pending is None and row['ply']==board.ply(),'Invalid skipped move');board.push_uci(row['actual_uci']);skipped+=1
            elif kind=='unresolved_prediction':
                require(pending is not None and pending['ply']==row['ply'],'Unresolved prediction mismatch');pending=None
    def summarize(rows):
        if not rows:return {'positions':0}
        n=len(rows)
        return {'positions':n,'observed_proxy_rates':{key:sum(r['actual_expected_score_loss']+1e-12>=val for r in rows)/n for key,val in THRESHOLDS.items()},
           'mean_predicted_risk':{name:{key:sum(r['metrics'][name]['risk_mass'][key] for r in rows)/n for key in THRESHOLDS} for name in MODELS},
           'brier_proxy':{name:{key:sum((r['metrics'][name]['risk_mass'][key]-float(r['actual_expected_score_loss']+1e-12>=val))**2 for r in rows)/n for key,val in THRESHOLDS.items()} for name in MODELS}}
    report={'source_journal':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'engine':engine_sha,'nodes_total_per_position':args.nodes,'threads':1,'thresholds_expected_score_loss':THRESHOLDS,'moves_received':board.ply(),'skipped':skipped,'all_scored':summarize(completed),'active_only':summarize([r for r in completed if r['active']]),'nonforced_active':summarize([r for r in completed if r['active'] and r['legal_moves']>1]),'by_player_active':{p:summarize([r for r in completed if r['active'] and r['player']==p]) for p in ('gukesh','sindarov')},'min_depth':min((r['min_depth'] for r in completed),default=None),'max_depth':max((r['max_depth'] for r in completed),default=None),'wall_seconds':round(time.perf_counter()-start,2),'warnings':['Offline analysis of an existing journal; not a prospective risk forecast.','WDL is Stockfish engine WDL conditional on a root move; the policy-weighted mixture is not calibrated human game-result probability. Perspective is player to move.','Risk categories use experimental expected-score-loss thresholds, not official chess annotations. Labels depend on search quality; all-legal MultiPV shares the node budget, so depths may be shallow.','No psychological intent inferred. Candidate board facts and hypothetical engine continuation are evidence only.','No match-score conditioning, live countdown, or model parameter updates.']}
    (run/'risk_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(report,indent=2));print('Output:',run)

if __name__=='__main__':main()
