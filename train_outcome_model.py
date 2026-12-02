"""Experimental human game-outcome model. Run from ChessPredictor root.
Uses only the licensed, provisional historical/recent classical candidate games.
No championship result used to train or score. CPU Stockfish; no new downloads.
Predicts White win/draw/Black win from the current position, not match victory.
"""
from pathlib import Path
from collections import Counter
import argparse, json, math, time, hashlib
import numpy as np
from scipy.optimize import minimize, check_grad
from scipy.special import logsumexp
import train_personalizer_v1 as v1

OUT=Path('data/models/outcome_v1')
LABELS=['white_win','draw','black_win']
RESULT={'1-0':0,'1/2-1/2':1,'0-1':2}
NAMES=['intercept','log_engine_w_over_d','log_engine_l_over_d','cp_white_scaled','move_progress','white_to_move','white_gukesh','black_gukesh','white_sindarov','black_sindarov','rating_difference','rating_missing','white_clock_pressure','black_clock_pressure','white_clock_missing','black_clock_missing','material_remaining','repetition_twice','in_check']
L2=.03

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def normalize(p):
    p=np.asarray(p,dtype=float)
    require(p.shape==(3,) and np.isfinite(p).all() and (p>=0).all() and p.sum()>0,'Invalid WDL')
    return p/p.sum()

def engine_policy(wdl):
    return (normalize(wdl)+.001)/1.003

def rating(v):
    try:
        n=float(v);return n if math.isfinite(n) and 1000<=n<=3000 else None
    except (TypeError,ValueError):return None

def clock(v):
    try:
        n=float(v);return n if math.isfinite(n) and 0<=n<=86400 else None
    except (TypeError,ValueError):return None

def pressure(v):
    return 0. if v is None else float(np.clip(math.log(900/max(v,1))/math.log(900/30),0,1))

def vector(wdl,cp,ply,white_id,black_id,white_elo,black_elo,white_clock,black_clock,material,repeated,check):
    p=engine_policy(wdl); a,b=rating(white_elo),rating(black_elo); c,d=clock(white_clock),clock(black_clock)
    return np.array([1.,np.clip(math.log(p[0]/p[1]),-7,7),np.clip(math.log(p[2]/p[1]),-7,7),np.clip(cp/400,-3,3),min(ply/120,2),float(ply%2==0),float(white_id=='gukesh'),float(black_id=='gukesh'),float(white_id=='sindarov'),float(black_id=='sindarov'),0. if a is None or b is None else np.clip((a-b)/400,-2,2),float(a is None or b is None),pressure(c),pressure(d),float(c is None),float(d is None),material,float(repeated),float(check)],dtype=float)

def softmax(z):
    return np.exp(z-logsumexp(z,axis=1,keepdims=True))

def pack(rows,k):
    x=np.asarray([r['x'][:k] for r in rows]); y=np.array([r['label'] for r in rows]); counts=Counter(r['game_id'] for r in rows)
    weights=np.asarray([1/counts[r['game_id']] for r in rows]);weights/=weights.sum()
    return x,y,weights

def objective(t,data):
    x,y,w=data; k=x.shape[1]; theta=t.reshape(k,3); z=x@theta; p=softmax(z)
    loss=np.dot(w,logsumexp(z,axis=1)-z[np.arange(len(y)),y])+.5*L2*np.sum(theta**2)
    p[np.arange(len(y)),y]-=1
    grad=x.T@(p*w[:,None])+L2*theta
    return float(loss),grad.ravel()

def fit(rows,k):
    data=pack(rows,k); require(set(data[1])=={0,1,2},'Training lacks one outcome class')
    opt=minimize(objective,np.zeros(k*3),args=(data,),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-11})
    require(opt.success,str(opt.message));return opt.x.reshape(k,3),int(opt.nit)

def predict(rows,t):
    return softmax(np.asarray([r['x'][:len(t)] for r in rows])@t)

def score(rows,p):
    if not rows:return {'positions':0,'games':0}
    p=np.asarray(p);x,y,w=pack(rows,1);one=np.eye(3)[y]; hits=(p.argmax(axis=1)==y)
    loss=-np.log(np.maximum(p[np.arange(len(y)),y],1e-15)); bs=((p-one)**2).sum(axis=1)
    return {'positions':len(rows),'games':len(set(r['game_id'] for r in rows)),'top1':float(hits.mean()),'log_loss':float(loss.mean()),'brier_multiclass_sum':float(bs.mean()),'game_weighted_log_loss':float(w@loss),'game_weighted_brier':float(w@bs),'mean_predicted_wdl':p.mean(axis=0).tolist(),'observed_wdl':one.mean(axis=0).tolist()}

def compare(rows,prior,engine_fit,full_fit):
    if not rows:return {'positions':0}
    return {name:score(rows,p) for name,p in [('historical_result_prior',np.tile(prior,(len(rows),1))),('stockfish_wdl_smoothed',np.asarray([engine_policy(r['wdl']) for r in rows])),('engine_calibrated',predict(rows,engine_fit)),('context_calibrated',predict(rows,full_fit))]}

def generate(games,engine,nodes,step,path):
    import chess, chess.engine
    tmp=path.with_suffix('.tmp'); count=0
    with tmp.open('w',encoding='utf-8') as f:
        for i,g in enumerate(games,1):
            require(g['result'] in RESULT,'Invalid result: '+g['game_id']); b=chess.Board(); last={True:None,False:None}; token=object()
            require(len(g['moves_uci'])==len(g['post_move_clock_seconds']),'Clock length mismatch')
            for ply,uci in enumerate(g['moves_uci']):
                # A pair of consecutive plies at each fixed interval, independent of game outcome.
                if ply%step in (0,1):
                    require(not b.is_game_over(),'Terminal position before move')
                    info=engine.analyse(b,chess.engine.Limit(nodes=nodes),game=token)
                    cp=info['score'].white().score(mate_score=1200)
                    require(cp is not None and 'wdl' in info,'Engine missing score/WDL')
                    wd=normalize(list(info['wdl'].white())).tolist()
                    mat=sum(len(b.pieces(pt,c))*val for c in (True,False) for pt,val in [(1,1),(2,3),(3,3),(4,5),(5,9)])/78
                    x=vector(wd,cp,ply,g['white_id'],g['black_id'],g.get('white_elo'),g.get('black_elo'),last[True],last[False],mat,b.is_repetition(2),b.is_check())
                    row={'game_id':g['game_id'],'ply':ply,'fen':b.fen(),'wdl':wd,'cp_white':cp,'depth':info.get('depth'),'x':x.tolist(),'label':RESULT[g['result']]}
                    f.write(json.dumps(row,separators=(',',':'))+'\n');count+=1
                # Advance only after the forecast features are computed. Current move and clock not used above.
                m=chess.Move.from_uci(uci);require(m in b.legal_moves,'Illegal move '+g['game_id']);last[b.turn]=g['post_move_clock_seconds'][ply];b.push(m)
            if i%10==0 or i==len(games):print(f'{path.stem}: {i}/{len(games)} games, {count} positions',flush=True)
    tmp.replace(path);return v1.load(path)

def load_cache(games,engine,nodes,step,name,config):
    path=OUT/(name+'_outcomes.jsonl');meta=path.with_suffix('.meta.json'); expected={**config,'game_ids':[g['game_id'] for g in games]}
    if path.exists() and meta.exists():
        m=json.loads(meta.read_text(encoding='utf-8'))
        if m.get('config')==expected and m.get('sha256')==v1.digest(path):
            print('Reusing',path,flush=True);return v1.load(path)
    rows=generate(games,engine,nodes,step,path);meta.write_text(json.dumps({'config':expected,'sha256':v1.digest(path)},indent=2),encoding='utf-8');return rows

# Exact match arithmetic, conditional on assumed per-game probabilities. No learned pressure effect.
def match_odds(score_a,score_b,remaining,per_game):
    # Scores in half-point units; return clinch/win, tie after scheduled games, loss.
    require(remaining>=0 and min(score_a,score_b)>=0,'Invalid match state')
    p=normalize(per_game); states={score_a-score_b:1.}
    for _ in range(remaining):
        nxt={}
        for diff,mass in states.items():
            for delta,prob in zip((2,0,-2),p):nxt[diff+delta]=nxt.get(diff+delta,0.)+mass*prob
        states=nxt
    return [sum(v for k,v in states.items() if k>0),states.get(0,0.),sum(v for k,v in states.items() if k<0)]

def self_test():
    x=vector([0,1000,0],0,0,'gukesh','sindarov',2700,2800,None,60,1,False,False);assert len(x)==len(NAMES) and np.isfinite(x).all() and x[-5]==1
    rows=[{'game_id':str(i),'x':[1.,float(i)],'label':i%3} for i in range(9)];d=pack(rows,2);t=np.arange(6)*.01
    assert check_grad(lambda a:objective(a,d)[0],lambda a:objective(a,d)[1],t)<1e-5
    a,_=fit(rows,2);assert np.allclose(predict(rows,a).sum(axis=1),1)
    assert np.allclose(match_odds(0,0,1,[.2,.5,.3]),[.2,.5,.3]);assert np.allclose(match_odds(4,0,1,[0,0,1]),[1,0,0]);assert np.allclose(match_odds(0,0,2,[.5,0,.5]),[.25,.5,.25])
    print('Outcome probability, optimizer gradient and match arithmetic self-tests passed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--engine');ap.add_argument('--nodes',type=int,default=200000);ap.add_argument('--step',type=int,default=12);args=ap.parse_args();self_test()
    if args.self_test:return
    if args.nodes<1000 or args.step<2 or args.step%2:ap.error('Use nodes >=1000 and an even step >=2')
    import chess.engine
    from test_stockfish import locate
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True); h,r,audit=v1.select()
    require(h and r,'Empty split');require(not set(g['game_id'] for g in h)&set(g['game_id'] for g in r),'Split overlap')
    path=locate(args.engine);cfg={'engine_sha256':v1.digest(path),'script_sha256':v1.digest(Path(__file__)),'selection_script_sha256':v1.digest(Path(v1.__file__)),'input_sha256':audit['input_sha256'],'nodes':args.nodes,'step':args.step,'threads':1,'features':NAMES,'class_order':LABELS,'l2':L2}
    require(cfg['engine_sha256']=='45bc8e4969147db9c2eb533810637994619bff0eacc81ccfd9854394901bcbd0','Unexpected Stockfish version')
    with chess.engine.SimpleEngine.popen_uci(str(path),timeout=120) as engine:
        engine.configure({'Threads':1,'Hash':256,'UCI_ShowWDL':True});engine.ping()
        hist=load_cache(h,engine,args.nodes,args.step,'historical',cfg);recent=load_cache(r,engine,args.nodes,args.step,'recent',cfg)
    counts=Counter(RESULT[g['result']] for g in h);prior=normalize([counts[i]+1 for i in range(3)])
    ef,ei=fit(hist,4);ff,fi=fit(hist,len(NAMES));print('Both outcome models fitted on historical games only',flush=True)
    report={'config':cfg,'historical_games':len(h),'recent_games':len(r),'historical_game_results':{LABELS[i]:counts[i] for i in range(3)},'recent_game_results':dict(Counter(g['result'] for g in r)),'historical_positions':len(hist),'recent_positions':len(recent),'iterations':{'engine':ei,'context':fi},'historical_in_sample':compare(hist,prior,ef,ff),'recent_development':{'all':compare(recent,prior,ef,ff),**{k:compare([a for a in recent if pred(a['ply'])],prior,ef,ff) for k,pred in [('moves_1_to_10',lambda p:p<20),('moves_11_to_30',lambda p:20<=p<60),('move_31_onward',lambda p:p>=60)]}},'wall_seconds':round(time.perf_counter()-start,2),'warnings':['Game results are supervised labels only; features use prior moves and clocks. No championship positions or outcomes used in fitting or scoring.','Provisional chronology and metadata; recent set is reused development data, not independent test.','Positions within a game are correlated; game-weighted metrics are included. Only 141 historical games, not thousands of independent outcomes.','Clock features use previous post-move snapshots, not live or stage-corrected clocks.','Model predicts actual game results, not engine-v-engine outcomes; calibration not guaranteed. No match pressure learned.']}
    (OUT/'weights.json').write_text(json.dumps({'config':cfg,'historical_prior':prior.tolist(),'engine_features':NAMES[:4],'engine_theta':ef.tolist(),'context_features':NAMES,'context_theta':ff.tolist()},indent=2),encoding='utf-8')
    (OUT/'training_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k not in ('config','historical_in_sample')},indent=2));print('Output:',OUT,flush=True)
if __name__=='__main__':main()
