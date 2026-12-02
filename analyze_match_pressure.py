"""Spectator research: human outcome forecast + match incentives, offline replay.
Run from ChessPredictor root. Does not change existing models or train on WCC.
"""
from pathlib import Path
from functools import lru_cache
from collections import Counter
from datetime import datetime, timezone
import argparse, json, math
import numpy as np
import train_outcome_model as outcome
import train_personalizer_v1 as v1

OUT=Path('data/models/match_context_v1')
ROOT=Path('data/models/live_spectator_plus')
PLAYERS=('gukesh','sindarov')
# Illustrative future-game assumptions, not fitted head-to-head probabilities.
SCENARIOS={'balanced':[.20,.60,.20],'gukesh_favored':[.30,.50,.20], 'sindarov_favored':[.20,.50,.30]}
BETA=2.0

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def probability(p):
    p=np.asarray(p,float)
    require(p.shape==(3,) and np.isfinite(p).all() and (p>=0).all() and np.isclose(p.sum(),1,atol=1e-7),'Invalid WDL')
    return p/p.sum()

# All score arguments are integer half-points; WDL order is Gukesh win, draw, Sindarov win.
def match_distribution(g,s,remaining,future):
    require(all(isinstance(x,int) and x>=0 for x in (g,s,remaining)) and g+s+2*remaining==28,'Invalid match state')
    p=probability(future)
    @lru_cache(None)
    def rec(a,b,n):
        if a>=15:return np.array([1.,0.,0.])
        if b>=15:return np.array([0.,0.,1.])
        if n==0:
            require(a==b==14,'Invalid final score');return np.array([0.,1.,0.])
        return p[0]*rec(a+2,b,n-1)+p[1]*rec(a+1,b+1,n-1)+p[2]*rec(a,b+2,n-1)
    return rec(g,s,remaining)

def branches(g,s,remaining,future):
    require(remaining>=1 and max(g,s)<15,'Match already ended')
    return np.stack([match_distribution(g+2,s,remaining-1,future),match_distribution(g+1,s+1,remaining-1,future),match_distribution(g,s+2,remaining-1,future)])

def utilities(b,player,tie_g=.5):
    require(player in PLAYERS and 0<=tie_g<=1,'Invalid player/tiebreak assumption')
    u=b@np.array([1.,tie_g,0.]);return u if player=='gukesh' else (1-u)[::-1]

def tilt(p,u,beta):
    p=np.asarray(p,float);u=np.asarray(u,float)
    require(p.shape==u.shape and p.ndim==1 and len(p)>0 and np.isfinite(p).all() and (p>=0).all() and np.isclose(p.sum(),1) and np.isfinite(u).all(),'Invalid candidate distribution')
    z=beta*(u-u.max()); q=p*np.exp(z);return q/q.sum()

def self_test():
    assert np.allclose(match_distribution(14,14,0,[.2,.6,.2]),[0,1,0])
    assert np.allclose(match_distribution(15,3,5,[.2,.6,.2]),[1,0,0])
    assert np.allclose(match_distribution(4,8,8,[.2,.6,.2]),match_distribution(8,4,8,[.2,.6,.2])[::-1])
    b=branches(4,8,8,[.2,.6,.2]);assert np.allclose(b.sum(axis=1),1)
    ug=utilities(b,'gukesh');us=utilities(b,'sindarov');assert np.allclose(ug+us[::-1],1)
    assert ug[0]>ug[1]>ug[2];assert us[0]>us[1]>us[2]
    assert np.allclose(tilt([.4,.6],[.7,.7],2),[.4,.6]);assert tilt([.4,.6],[.9,.1],2)[0]>.4
    print('Match arithmetic, clinch, tiebreak, perspective and policy sensitivity self-tests passed',flush=True)

def before_round(games,round_number):
    g=s=0
    require(1<=round_number<=7,'Only rounds 1–7 supported by existing six-game archive')
    for game in games[:round_number-1]:
        if game['result']=='1/2-1/2':g+=1;s+=1
        else:
            winner=game['white_id'] if game['result']=='1-0' else game['black_id']
            require(winner in PLAYERS,'Unknown match winner');g+=2*(winner=='gukesh');s+=2*(winner=='sindarov')
    return g,s,15-round_number

def scenario(g,s,n):
    return {name:{'future_per_game_gukesh_wdl':p,'conditional_match_gukesh_win_tiebreak_sindarov_win':branches(g,s,n,p).tolist()} for name,p in SCENARIOS.items()}

def model_wdl(engine,board,ident,ratings,clocks,w):
    import chess.engine
    info=engine.analyse(board,chess.engine.Limit(nodes=w['config']['nodes']),game=object())
    cp=info['score'].white().score(mate_score=1200); require(cp is not None and 'wdl' in info,'Missing engine WDL')
    wd=outcome.normalize(list(info['wdl'].white()))
    mat=sum(len(board.pieces(pt,c))*val for c in (True,False) for pt,val in [(1,1),(2,3),(3,3),(4,5),(5,9)])/78
    x=outcome.vector(wd,cp,board.ply(),*ident,ratings.get('white_elo'),ratings.get('black_elo'),clocks[True],clocks[False],mat,board.is_repetition(2),board.is_check())
    q=outcome.softmax((x@np.asarray(w['context_theta']))[None,:])[0]
    return probability(q),wd

def candidate_sensitivity(row,state):
    g,s,n=state; b=branches(g,s,n,SCENARIOS['balanced']);u=utilities(b,row['player']);cs=row['candidates']
    p=np.array([c['v1'] for c in cs]); vals=np.array([probability(c['wdl'])@u for c in cs]);q=tilt(p,vals,BETA)
    order=sorted(range(len(cs)),key=lambda i:(-q[i],cs[i]['uci']))
    base=sorted(range(len(cs)),key=lambda i:(-p[i],cs[i]['uci']))
    return {'score_before':[g/2,s/2],'remaining_including_current':n,'mover':row['player'],'conditional_title_utility_wdl':u.tolist(),'beta':BETA,'base_top_move':cs[base[0]]['uci'],'scenario_top_move':cs[order[0]]['uci'],'candidates':[{'uci':cs[i]['uci'],'san':cs[i]['san'],'base_probability':float(p[i]),'scenario_probability':float(q[i]),'engine_proxy_title_utility':float(vals[i])} for i in order]}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--journal',type=Path);ap.add_argument('--engine');args=ap.parse_args();self_test()
    if args.self_test:return
    import chess, chess.engine
    from test_stockfish import locate
    from backtest_personalizer_v1 import holdout_rows
    path=args.journal
    if path is None:
        choices=sorted(ROOT.glob('simulation_*/events.jsonl'));require(bool(choices),'No plus simulation journal');path=choices[-1]
    rows=v1.load(path);require(rows[0]['type']=='config' and rows[0]['mode']=='simulation' and rows[0]['round']==1,'Expected Game 1 plus simulation')
    wf=outcome.OUT/'weights.json';w=json.loads(wf.read_text(encoding='utf-8'));cfg=w['config']
    require(w['context_features']==outcome.NAMES==cfg['features'] and np.asarray(w['context_theta']).shape==(19,3) and np.isfinite(w['context_theta']).all(),'Outcome schema mismatch')
    require(v1.digest(Path(outcome.__file__))==cfg['script_sha256'] and v1.digest(Path(v1.__file__))==cfg['selection_script_sha256'],'Training scripts changed')
    for name,sha in cfg['input_sha256'].items():require(v1.digest(v1.ROOT/name)==sha,'Dataset changed: '+name)
    enginepath=locate(args.engine);require(v1.digest(enginepath)==cfg['engine_sha256'],'Engine mismatch')
    games=holdout_rows(); game=games[0]; state1=before_round(games,1);state7=before_round(games,7)
    b=chess.Board();clocks={True:None,False:None};ident=None;ratings={};pending=None;predicted=[];scored=[]
    run=OUT/datetime.now(timezone.utc).strftime('analysis_%Y%m%dT%H%M%S_%fZ');run.mkdir(parents=True)
    with chess.engine.SimpleEngine.popen_uci(str(enginepath),timeout=120) as engine,(run/'match_predictions.jsonl').open('x',encoding='utf-8') as f:
        engine.configure({'Threads':1,'Hash':256,'UCI_ShowWDL':True});engine.ping()
        def emit(r):f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
        for row in rows:
            kind=row['type']
            if kind=='game_start':
                require(ident is None,'Duplicate game start');ident=(row['white'],row['black']);ratings=row['ratings'];require(ident==(game['white_id'],game['black_id']),'Game mismatch')
            elif kind=='risk_forecast':
                require(pending is None and row['ply']==b.ply() and row['fen']==b.fen() and row['player']==ident[0 if b.turn else 1],'Forecast alignment error')
                require(set(c['uci'] for c in row['candidates'])=={m.uci() for m in b.legal_moves},'Candidate mismatch')
                human,engine_wdl=model_wdl(engine,b,ident,ratings,clocks,w);gwdl=human if ident[0]=='gukesh' else human[::-1]
                actual_state_odds={name:(gwdl@branches(*state1,p)).tolist() for name,p in SCENARIOS.items()}
                pending={'type':'offline_forecast','ply':b.ply(),'player':row['player'],'human_white_draw_black':human.tolist(),'engine_white_draw_black':engine_wdl.tolist(),'game1_match_outcome_scenarios':actual_state_odds,'actual_game1_policy_sensitivity':candidate_sensitivity(row,state1),'counterfactual_game7_score_only_sensitivity':candidate_sensitivity(row,state7)}
                emit(pending);predicted.append(pending)
            elif kind in ('reveal','skipped_already_received'):
                ply=b.ply();require(row['ply']==ply and row['actual_uci']==game['moves_uci'][ply],'Reveal mismatch')
                if pending is not None:
                    require(kind=='reveal' and pending['ply']==ply,'Unmatched risk forecast');scored.append({'ply':ply,'actual_uci':row['actual_uci'],'human_wdl':pending['human_white_draw_black']});emit({'type':'offline_reveal',**scored[-1]});pending=None
                    if len(scored)%10==0:print(f'{len(scored)} active positions processed',flush=True)
                clocks[b.turn]=game['post_move_clock_seconds'][ply];b.push_uci(row['actual_uci'])
        require(pending is None and b.ply()==len(game['moves_uci']) and predicted and len(predicted)==len(scored),'Incomplete replay')
    y=outcome.RESULT[game['result']];q=np.array([r['human_wdl'] for r in scored]);
    def change(key):return sum(r[key]['base_top_move']!=r[key]['scenario_top_move'] for r in predicted)
    report={'mode':'offline_development_scenario','source_journal':str(path),'source_sha256':v1.digest(path),'outcome_weights_sha256':v1.digest(wf),'active_positions':len(scored),'game1_score_before':[state1[0]/2,state1[1]/2],'game7_score_before':[state7[0]/2,state7[1]/2],'game7_remaining_including_current':state7[2],'game7_conditional_match_scenarios':scenario(*state7),'human_game1_mean_wdl':q.mean(axis=0).tolist(),'human_game1_log_loss':float(-np.log(np.maximum(q[:,y],1e-15)).mean()),'game1_scenario_top_move_changes':change('actual_game1_policy_sensitivity'),'game7_counterfactual_top_move_changes':change('counterfactual_game7_score_only_sensitivity'),'warnings':['Future game WDL and 50% tiebreak title chance are assumptions, not estimates. Classical match distribution separates tiebreak from outright wins.','Candidate utilities use engine WDL, not trained conditional human outcome estimates. Beta=2 is an illustrative sensitivity test, not learned.','Game 7 score scenario uses Game 1 positions only as counterfactual examples, not predictions of Game 7 moves. No score of counterfactual moves.','Single-game WDL replay is development evidence, not independent calibration. Clock snapshots are historical, not countdown.','No changes to V1 weights or live runner; no learned championship pressure.']}
    (run/'match_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(report,indent=2));print('Output:',run)

if __name__=='__main__':main()
