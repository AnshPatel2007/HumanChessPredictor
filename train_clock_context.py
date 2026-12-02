"""Experimental clock-aware residual on frozen V1. No GPU or new data downloads.
Historical games fit only; recent games are development evaluation. No WCC scoring.
Clock values are observed post-move snapshots, not live countdown or think times.
"""
from pathlib import Path
from collections import Counter
import argparse, json, math, time
import numpy as np
from scipy.optimize import minimize, check_grad
import train_personalizer_v1 as v1
from train_personalizer_v2 import verified_cache, write

OUT=Path('data/models/clock_context_v1')
EXTRA_CONTEXT=['own_pressure','opponent_pressure','relative_clock_deficit','own_very_low','own_clock_missing','opponent_clock_missing']
MOVE_COLS=['log_dsc','sf_top1','sf_top5','sf_gap_if_listed','capture','check']
NAMES=[f'{c}_x_{m}' for c in EXTRA_CONTEXT for m in MOVE_COLS]+[f'sindarov_x_own_pressure_x_{m}' for m in MOVE_COLS]
COLS=[v1.NAMES.index(n) for n in MOVE_COLS]
L2=.03

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def clock_value(c):
    if c is None:return None
    c=float(c)
    return c if math.isfinite(c) and c>=0 else None

def pressure(c):
    # Smooth pressure rises below 15 minutes, saturates at 30 seconds.
    return 0. if c is None else float(np.clip(math.log(900/max(c,30))/math.log(30),0,1))

def context(own,opp):
    own,opp=clock_value(own),clock_value(opp)
    deficit=0. if own is None or opp is None else float(np.clip(math.log((opp+30)/(own+30))/math.log(10),-1,1))
    return np.array([pressure(own),pressure(opp),deficit,float(own is not None and own<=60),float(own is None),float(opp is None)])

def extra(x,own,opp,player):
    x=np.asarray(x,dtype=float); z=x[:,COLS]; c=context(own,opp)
    return np.column_stack([z*a for a in c]+[z*c[0]*float(player=='sindarov')])

def previous_clocks(g):
    clocks=g['post_move_clock_seconds'];require(len(clocks)==len(g['moves_uci']),'Clock count mismatch')
    last=[None,None]; out=[]
    for ply,c in enumerate(clocks):
        side=ply%2; out.append((last[side],last[1-side]));last[side]=clock_value(c)
    return out

def augment(games,by,theta):
    rows=[]; coverage=Counter()
    for g in games:
        clock=previous_clocks(g)
        for r in by[g['game_id']]:
            own,opp=clock[r['ply']]; x=np.asarray(r['x']); b=np.asarray(r['base'])+x@theta
            ex=extra(x,own,opp,r['player']);require(ex.shape==(len(b),len(NAMES)) and np.isfinite(ex).all(),'Bad features')
            band='missing' if own is None else '0_to_60s' if own<=60 else '61_to_300s' if own<=300 else '301_to_900s' if own<=900 else 'over_900s'
            coverage['positions']+=1;coverage['own_clock_known']+=int(own is not None);coverage['both_clocks_known']+=int(own is not None and opp is not None);coverage[band]+=1
            rows.append({**r,'base':b.tolist(),'x':ex.tolist(),'original_base':r['base'],'clock_band':band})
    return rows,dict(coverage)

def compare(rows,t):
    return {'dsc':v1.metrics([{**r,'base':r['original_base']} for r in rows]),'frozen_v1':v1.metrics(rows),'clock_context':v1.metrics(rows,t)}

def slices(rows,t):
    return {k:compare(a,t) for k,a in [('all',rows)]+[(p,[r for r in rows if r['player']==p]) for p in sorted(v1.TARGETS)]+[(b,[r for r in rows if r['clock_band']==b]) for b in ['missing','0_to_60s','61_to_300s','301_to_900s','over_900s']]}

def self_test():
    assert pressure(None)==0 and pressure(30)==1 and pressure(900)==0
    assert context(30,300)[2]>0 and context(300,30)[2]<0
    g={'moves_uci':['a','b','c','d'],'post_move_clock_seconds':[800,700,200,100]}
    assert previous_clocks(g)==[(None,None),(None,800),(800,700),(700,200)]
    g['post_move_clock_seconds'][2]=1
    assert previous_clocks(g)[2]==(800,700)
    x=np.ones((2,len(v1.NAMES))); assert extra(x,30,300,'gukesh').shape==(2,len(NAMES));assert np.all(extra(x,30,300,'gukesh')[:,-6:]==0)
    assert np.all(extra(x,30,300,'sindarov')[:,-6:]==1)
    rows=[{'moves':['a','b'],'base':[-.3,-1.3],'x':[[0.,1.],[1.,0.]],'label':1,'game_id':'test'}]
    data=v1.pack(rows);t=np.array([.1,-.2]);assert check_grad(lambda t:v1.objective(t,data)[0],lambda t:v1.objective(t,data)[1],t)<1e-5
    print('Clock context, future-clock exclusion and gradient self-tests passed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');args=ap.parse_args();self_test()
    if args.self_test:return
    start=time.perf_counter();wf=v1.OUT/'weights.json';w=json.loads(wf.read_text(encoding='utf-8'));cfg=w['config'];theta=np.asarray(w['theta'])
    require(v1.digest(wf)=='b2a61973a2d06ef8840e7a6b31cc9f3161af046134f726b98236942a5e1f294e','Frozen V1 weights changed');require(w['features']==v1.NAMES and v1.digest(Path(v1.__file__))==cfg['script_sha256'],'V1 schema or script changed')
    for n,hsh in cfg['input_sha256'].items():require(v1.digest(v1.ROOT/n)==hsh,'Dataset changed: '+n)
    h,r,_=v1.select();_,hb=verified_cache('historical',h,cfg);_,rb=verified_cache('recent',r,cfg)
    # Verify caches match the earlier V2 training record, not just their metadata.
    expected={'historical':'1e9a2943d12f0a144fd1f8702a0cf83ec5acd5fd4533d7a1be8052f589bf29e0','recent':'3181ba037d4108b17cd6825044be6c71e5708f25cfacc2e4a49818bb0028eadd'}
    for n,hsh in expected.items():require(v1.digest(v1.OUT/(n+'_features.jsonl'))==hsh,'Feature cache changed: '+n)
    hist,hcov=augment(h,hb,theta);recent,rcov=augment(r,rb,theta)
    print('Historical clock coverage:',hcov,flush=True);print('Recent clock coverage:',rcov,flush=True)
    data=v1.pack(hist);fit=minimize(v1.objective,np.zeros(len(NAMES)),args=(data,L2),jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-10});require(fit.success,str(fit.message))
    cfg2={'v1_weights_sha256':v1.digest(wf),'script_sha256':v1.digest(Path(__file__)),'cache_sha256':expected,'l2':L2,'features':NAMES,'clock_source':'previous completed move per side, missing retained as missing'}
    report={'config':cfg2,'coverage':{'historical':hcov,'recent':rcov},'iterations':int(fit.nit),'historical_in_sample':slices(hist,fit.x),'recent_development':slices(recent,fit.x),'coefficients':dict(zip(NAMES,fit.x.tolist())),'wall_seconds':round(time.perf_counter()-start,2),'warnings':['Experimental residual; frozen V1 retained. No WCC outcomes used in fitting or scored.','Clock snapshots can be stale, corrected or missing; no exact countdown or time-spent estimates.','Absolute clock pressure is a heuristic; staged controls and increments not reconstructed.','Recent games are reused development data; no independent generalization claim.','No championship score effect learned; match incentives require a separate model.']}
    OUT.mkdir(parents=True,exist_ok=True);write(OUT/'weights.json',{'config':cfg2,'features':NAMES,'theta':fit.x.tolist()});write(OUT/'training_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('config','historical_in_sample','coefficients')},indent=2));print('Output:',OUT,flush=True)
if __name__=='__main__':main()
