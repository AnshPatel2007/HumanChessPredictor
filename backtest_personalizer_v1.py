"""Frozen V1 WCC replay and recent-validation ablation. Run from project root.
Never fits or selects weights on championship games. No network calls intended.
"""
from pathlib import Path
import json, math, time, argparse
from collections import Counter
import numpy as np
from scipy.optimize import minimize
import train_personalizer_v1 as v1

OUT=Path('data/models/personalizer_v1/backtest')

def check(ok,msg):
    if not ok: raise RuntimeError(msg)

def write(name,obj):
    p=OUT/name; tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(p)

def rank(r,theta=None):
    z=np.asarray(r['base'],dtype=float).copy()
    if theta is not None: z+=np.asarray(r['x'])@theta
    p=np.exp(z-z.max()); p/=p.sum(); order=np.argsort(-z,kind='stable')
    return int(np.where(order==r['label'])[0][0])+1, float(p[r['label']]), int(order[0]),p,order

def comparison(rows,theta,shared):
    return {'stockfish':v1.metrics(rows,stockfish=True),'dsc':v1.metrics(rows),'shared_no_player_interactions':v1.metrics(rows,shared),'personalized':v1.metrics(rows,theta)}

def bootstrap(rows,theta,shared):
    # Paired cluster bootstrap, sampling whole games, not individual plies.
    groups={}
    for r in rows:
        a,pa,*_=rank(r,theta); b,pb,*_=rank(r); c,pc,*_=rank(r,shared)
        groups.setdefault(r['game_id'],[]).append([int(a==1)-int(b==1),int(a==1)-int(c==1),math.log(max(pa,1e-300))-math.log(max(pb,1e-300))])
    arr=np.array([np.r_[len(x),np.sum(x,axis=0)] for x in groups.values()]); rng=np.random.default_rng(20261201)
    samples=arr[rng.integers(len(arr),size=(4000,len(arr)))].sum(axis=1); vals=samples[:,1:]/samples[:,:1]
    return {k:{'estimate':float(arr[:,i+1].sum()/arr[:,0].sum()),'percentile_95_interval':np.percentile(vals[:,i],[2.5,97.5]).tolist()} for i,k in enumerate(['top1_delta_vs_dsc','top1_delta_vs_shared','log_loss_reduction_vs_dsc'])}

def shared_fit(rows,l2):
    # Refit without any player interaction; all other features unchanged.
    idx=[i for i,n in enumerate(v1.NAMES) if not n.startswith('sindarov_x_')]
    x,b,starts,lens,labels,w=v1.pack(rows); data=(x[:,idx],b,starts,lens,labels,w)
    fit=minimize(v1.objective,np.zeros(len(idx)),args=(data,l2),jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-10})
    check(fit.success,str(fit.message)); theta=np.zeros(len(v1.NAMES)); theta[idx]=fit.x; return theta

def holdout_rows():
    rows=v1.load(v1.ROOT/'wcc_holdout.jsonl'); out=[]
    check(sorted(r['wcc_round'] for r in rows)==list(range(1,7)),'Expected exactly rounds 1–6')
    for r in sorted(rows,key=lambda r:r['wcc_round']):
        h=r['headers']; check(set((r['white_id'],r['black_id']))==v1.TARGETS,'Unexpected player identity')
        check(not r['errors'] and r['moves_uci'] and r['result'] in ('1-0','0-1','1/2-1/2'),'Invalid holdout')
        check(r['candidate_date']<= '2026-12-01','Future holdout game')
        check(not set(r['flags']) & {'custom_start','nonstandard_variant','pgn_parse_errors','empty_moves'},'Nonstandard or invalid game')
        out.append({**r,'game_id':r['move_fingerprint'],'white_elo':h.get('WhiteElo'),'black_elo':h.get('BlackElo')})
    check(len({g['game_id'] for g in out})==6,'Duplicate holdout fingerprints'); return out

def self_test():
    r={'base':np.log([.7,.3]).tolist(),'x':[[0.],[1.]],'label':1,'moves':['a','b'],'game_id':'x','sf_order':['a','b']}
    check(rank(r)[0]==2,'Rank test');check(rank(r,np.array([2.]))[0]==1,'Residual test');check(abs(rank(r)[3].sum()-1)<1e-12,'Probability test')
    check(bootstrap([r],np.array([2.]),np.array([0.]))['top1_delta_vs_dsc']['estimate']==1,'Bootstrap test')
    print('Backtest self-tests passed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--engine');args=ap.parse_args();self_test()
    if args.self_test:return
    import chess, chess.engine, torch
    from chessds_dsc import DSC
    from test_stockfish import locate
    start=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True)
    wf=v1.OUT/'weights.json'; w=json.loads(wf.read_text()); cfg=w['config']; theta=np.asarray(w['theta'],dtype=float)
    check(w['features']==cfg['features']==v1.NAMES and theta.shape==(len(v1.NAMES),) and np.isfinite(theta).all(),'Invalid weights/schema')
    check(v1.digest(Path(v1.__file__))==cfg['script_sha256'],'V1 training script changed since training')
    for name,digest in cfg['helper_sha256'].items():check(v1.digest(Path(name))==digest,'Helper changed: '+name)
    for name,digest in cfg['input_sha256'].items():check(v1.digest(v1.ROOT/name)==digest,'Input changed: '+name)
    h,r,_=v1.select(); hold=holdout_rows()
    for g in hold:check(not any(v1.prefix_collision(g,a) for a in h+r),'Holdout overlap detected')
    def cached(name,games):
        p=v1.OUT/(name+'_features.jsonl'); meta=json.loads(p.with_suffix('.meta.json').read_text());check(meta=={**cfg,'game_ids':[g['game_id'] for g in games]},'Cache metadata mismatch: '+name); rows=v1.load(p)
        check({x['game_id'] for x in rows}=={g['game_id'] for g in games},'Cache game mismatch');return rows
    train=cached('historical',h); recent=cached('recent',r)
    report0=json.loads((v1.OUT/'training_report.json').read_text());check(report0['config']==cfg and list(report0['weights'].values())==w['theta'],'Training report and weights mismatch')
    shared=shared_fit(train,report0['l2']); print('Shared ablation fitted on historical games only',flush=True)
    recent_results={'all':comparison(recent,theta,shared),'paired_game_bootstrap':bootstrap(recent,theta,shared)}
    write('recent_ablation.json',recent_results)
    path=locate(args.engine); check(v1.digest(path)==cfg['stockfish_sha256'],'Stockfish binary mismatch')
    model_path=Path.home()/'.cache/chessds-dsc/dsc-150m/dsc-150m-v1.safetensors';check(v1.digest(model_path)==cfg['dsc_weights_sha256'],'DSC weights mismatch')
    check(torch.__version__==cfg['torch_version'] and torch.cuda.is_available(),'Torch version or CUDA mismatch')
    model=DSC.load('dsc-150m',device='cuda'); allrows=[]; moves=[]; rounds={}
    with chess.engine.SimpleEngine.popen_uci(str(path),timeout=60) as engine:
        engine.configure({k:v for k,v in {'Threads':4,'Hash':256,'UCI_ShowWDL':True}.items() if k in engine.options});engine.ping()
        for g,rows in v1.generate(hold,model,engine,cfg['nodes']):
            n=g['wcc_round'];check(len(rows)==len(g['moves_uci']),'Missing WCC predictions'); allrows.extend(rows)
            board=chess.Board(); rounds[str(n)]=comparison(rows,theta,shared)
            for row in rows:
                ply=row['ply']; check(ply==board.ply(),'Unexpected replay ply'); a,p,top,probs,order=rank(row,theta); actual=row['moves'][row['label']]
                moves.append({'round':n,'ply':ply,'player':row['player'],'fen_before_move':board.fen(),'actual_uci':actual,'actual_rank':a,'actual_probability':p,'reciprocal_rank_reward':1/a,'top5':[{'uci':row['moves'][i],'san':board.san(chess.Move.from_uci(row['moves'][i])),'probability':float(probs[i])} for i in order[:5]]});board.push_uci(actual)
            print(f'WCC round {n}: {len(rows)} positions; V1 top1 {rounds[str(n)]["personalized"]["top1"]:.2%}',flush=True)
    check(len(allrows)==446,'Expected 446 WCC plies')
    report={'frozen_weights_sha256':v1.digest(wf),'config':cfg,'recent_ablation':recent_results,'wcc_all':comparison(allrows,theta,shared),'wcc_by_player':{p:comparison([r for r in allrows if r['player']==p],theta,shared) for p in sorted(v1.TARGETS)},'wcc_by_round':rounds,'wcc_by_ply_range':{name:comparison([r for r in allrows if lo<=r['ply']<hi],theta,shared) for name,lo,hi in [('first_10_full_moves',0,20),('moves_11_to_30',20,60),('move_31_onward',60,10000)]},'wall_seconds':round(time.perf_counter()-start,2),'warnings':['Retrospective replay, not prospective live prediction. WCC results must not be used to tune this frozen benchmark.','Pretrained corpus overlap, dataset metadata and partial duplicate uncertainty remain.','Move-number bins are not actual opening/middlegame/endgame classifications.','Recent bootstrap samples whole games; six WCC games are too few for strong generalization claims.','Shared ablation separates explicit player interactions from common engine/board adjustments, not all possible personalization.','Stockfish multithreaded searches can vary; no adaptive updates or match pressure yet.']}
    write('backtest_report.json',report);write('wcc_predictions.json',moves)
    print(json.dumps({'recent_ablation':recent_results,'wcc_all':report['wcc_all'],'wcc_by_player':report['wcc_by_player'],'wcc_by_ply_range':report['wcc_by_ply_range'],'warnings':report['warnings']},indent=2));print('Output:',OUT)

if __name__=='__main__':main()
