"""Offline candidate-conditioned thinking-time experiment. Spectator research only.
No network, engine searches, GPU inference, or live changes. Run from project root.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, json, math, time
import numpy as np
from scipy.special import log_ndtr
import train_thinking_time as tt
import train_expanded_personalizer as ex
import train_personalizer_v1 as v1
from train_personalizer_v2 import verified_cache

OUT=Path('data/models/elapsed_move_v1')
THINKING_CANONICAL='5de0753030db78e9c0c52e791deabffd733bbe54e50b2f1f9165dc3d9d181498'
COLS=['sf_top1','sf_top5','sf_recip_rank','sf_gap_if_listed','capture','check','pawn','knight','bishop','rook','queen','castle','promotion','center_destination','capture_value']
NAMES=['log_v1_probability']+COLS
NAMES += ['sindarov_x_'+n for n in NAMES[:]]
ALPHA=.1
THRESHOLDS=(15,30,60,120,300)
require=ex.require

def candidate_features(r,theta):
    x=np.asarray(r['x'],dtype=float);z=np.asarray(r['base'])+x@theta
    lp=z-np.logaddexp.reduce(z);p=np.exp(lp)
    # Clip extreme log probabilities; center features against the pre-move policy.
    a=np.column_stack((np.maximum(lp,-20),x[:,[v1.NAMES.index(n) for n in COLS]]))
    a-=p@a
    a=np.column_stack((a,a*(r['player']=='sindarov')))
    require(np.isfinite(a).all() and a.shape==(len(p),len(NAMES)),'Candidate feature integrity')
    return lp,a

def samples(games,by,theta,time_model):
    labels,coverage,_=tt.extract(games,by,theta)
    cache={(r['game_id'],r['ply']):r for rs in by.values() for r in rs}
    z=tt.predict_log(time_model,labels)
    rows=[]
    for r,mu in zip(labels,z):
        c=cache[(r['game_id'],r['ply'])];lp,a=candidate_features(c,theta)
        rows.append({'game_id':r['game_id'],'player':r['player'],'ply':r['ply'],'seconds':r['seconds'],'own_clock':r['own_clock'],'mu':float(mu),'lp':lp,'a':a,'label':c['label']})
    return rows,coverage

def fit(rows):
    x=np.stack([r['a'][r['label']] for r in rows]);y=np.array([math.log1p(r['seconds'])-r['mu'] for r in rows]);c=Counter(r['game_id'] for r in rows);w=np.array([1/c[r['game_id']] for r in rows]);w/=w.sum()
    mean=w@x;scale=np.maximum(np.sqrt(w@((x-mean)**2)),.05);z=(x-mean)/scale
    intercept=float(w@y);beta=np.linalg.solve((z.T*w)@z+ALPHA*np.eye(len(NAMES)),z.T@(w*(y-intercept)))
    sigma=max(.2,float(np.sqrt(w@((y-intercept-z@beta)**2))))
    return {'features':NAMES,'mean':mean.tolist(),'scale':scale.tolist(),'coef':beta.tolist(),'intercept':intercept,'sigma':sigma}

def candidate_means(r,m):
    return r['mu']+m['intercept']+((r['a']-m['mean'])/m['scale'])@m['coef']

def condition(lp,mu,sigma,elapsed,own_clock):
    """P(move | T >= elapsed), for a clipped Gaussian model of log1p(T).
    At zero elapsed, preserve the original policy exactly. No future label input.
    """
    require(np.isfinite(elapsed) and 0<=elapsed<=own_clock and sigma>0,'Elapsed time outside valid clock budget')
    if elapsed==0:return lp.copy(),0.
    ls=log_ndtr((mu-math.log1p(elapsed))/sigma)
    joint=lp+ls;normalizer=float(np.logaddexp.reduce(joint))
    return joint-normalizer,normalizer

def score(rows,model,elapsed):
    # Both policies scored on identical surviving positions, not all positions.
    eligible=[r for r in rows if r['own_clock']>=elapsed]
    survivors=[];brier=[]
    for r in eligible:
        p,log_survival=condition(r['lp'],candidate_means(r,model),model['sigma'],elapsed,r['own_clock'])
        survived=r['seconds']>=elapsed;brier.append((math.exp(log_survival)-int(survived))**2)
        if survived:survivors.append((r,p))
    if not survivors:return {'eligible_positions':len(eligible),'surviving_positions':0,'survival_brier':float(np.mean(brier)) if brier else None}
    def rank(lp,i):return int(np.flatnonzero(np.argsort(-lp,kind='stable')==i)[0])+1
    pairs=[];groups=defaultdict(list)
    for r,p in survivors:
        i=r['label'];a,b=rank(r['lp'],i),rank(p,i);l0,l1=-r['lp'][i],-p[i]
        pairs.append([a,b,l0,l1]);groups[r['game_id']].append([int(b==1)-int(a==1),l0-l1])
    q=np.array(pairs)
    def metrics(j):return {'top1':float(np.mean(q[:,j]==1)),'top3':float(np.mean(q[:,j]<=3)),'top5':float(np.mean(q[:,j]<=5)),'mrr':float(np.mean(1/q[:,j])),'log_loss':float(np.mean(q[:,j+2]))}
    arr=np.array([[len(v),*np.sum(v,axis=0)] for v in groups.values()]);rng=np.random.default_rng(20261202);s=arr[rng.integers(len(arr),size=(4000,len(arr)))].sum(axis=1);d=s[:,1:]/s[:,:1]
    return {'eligible_positions':len(eligible),'surviving_positions':len(survivors),'games':len(groups),'survival_brier':float(np.mean(brier)),'v1':metrics(0),'elapsed_conditioned':metrics(1),'paired':{k:{'estimate':float(arr[:,j+1].sum()/arr[:,0].sum()),'percentile_95_interval':np.percentile(d[:,j],[2.5,97.5]).tolist()} for j,k in enumerate(('top1_delta','log_loss_reduction'))}}

def self_test():
    lp=np.log([.7,.3]);mu=np.log1p([10.,100.]);p,s=condition(lp,mu,1.,0,200);require(np.array_equal(p,lp) and s==0,'Zero elapsed changed policy')
    p,s=condition(lp,mu,1.,60,200);require(np.exp(p[1])>.3 and np.isclose(np.exp(p).sum(),1) and s<0,'Survival reweighting')
    p,s=condition(lp,np.array([-100.,-101.]),.2,100,200);require(np.isfinite(p).all() and np.isclose(np.exp(p).sum(),1),'Stable tail')
    r={'player':'gukesh','x':np.zeros((2,len(v1.NAMES))),'base':lp};l,a=candidate_features(r,np.zeros(len(v1.NAMES)));require(np.allclose(np.exp(l)@a,0),'Centering')
    rows=[{'game_id':str(i//2),'player':'gukesh','ply':i,'seconds':float(i+1),'own_clock':200.,'mu':2.,'lp':l,'a':a,'label':i%2} for i in range(10)]
    m=fit(rows);require(np.isfinite(m['coef']).all(),'Fit');q=score(rows,m,3);require(q['surviving_positions']==8 and q['eligible_positions']==10,'Survivor selection');require(score(rows,m,0)['paired']['top1_delta']['estimate']==0,'Zero elapsed comparison')
    print('Candidate features, survival conditioning, stable tails, regression and paired scoring tests passed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');args=ap.parse_args();self_test()
    if args.self_test:return
    start=time.perf_counter();fp=v1.OUT/'weights.json';ep=ex.OUT/'weights.json';tp=tt.OUT/'weights.json'
    require(v1.digest(fp)==ex.FROZEN_WEIGHT and v1.digest(ep)==tt.EXP_HASH,'Frozen model hash mismatch')
    f=json.loads(fp.read_text());e=json.loads(ep.read_text());t=json.loads(tp.read_text());cfg=f['config'];tc=t['config'];theta=np.asarray(f['theta'])
    require(ex.checksum(t)==THINKING_CANONICAL,'Thinking-time weights changed (canonical JSON hash)')
    require(tc['features']==tt.NAMES and t['clock_pace_complexity']['features']==tt.NAMES,'Thinking-time feature schema')
    require(tc['expanded_inputs']==ex.EXPECTED and tc['frozen_weights_sha256']==ex.FROZEN_WEIGHT and tc['expanded_weights_sha256']==tt.EXP_HASH,'Thinking-time provenance mismatch')
    require(v1.digest(Path(v1.__file__))==cfg['script_sha256'] and v1.digest(Path(ex.__file__))==e['config']['script_sha256'] and v1.digest(Path(tt.__file__))==tc['script_sha256'] and v1.digest(Path(__import__('train_clock_context_v2').__file__))==tc['clock_parser_sha256'],'Training helper changed')
    for n,h in cfg['input_sha256'].items():require(v1.digest(v1.ROOT/n)==h,'Original dataset changed: '+n)
    for n,h in ex.EXPECTED.items():require(v1.digest(ex.DATA/n)==h,'Expanded dataset changed: '+n)
    for n,h in ex.CACHE_HASH.items():require(v1.digest(v1.OUT/(n+'_features.jsonl'))==h,'Frozen feature cache changed: '+n)
    old,recent,_=v1.select();hist,excluded=ex.select(v1.load(ex.DATA/'classical_historical.jsonl'),recent,v1.load(ex.DATA/'wcc_holdout.jsonl'),old);require(len(hist)==308 and len(recent)==107 and not excluded,'Unexpected selection')
    raw,by=verified_cache('historical',old,cfg);del raw
    for g in hist:
        if g['game_id'] not in by:
            rs=ex.cached(g,e['config'],ex.OUT/'game_features'/(g['game_id']+'.json'));require(rs is not None,'Missing expanded cache: '+g['game_id']);by[g['game_id']]=rs
    tr,hs=samples(hist,by,theta,t['clock_pace_complexity']);del by
    require(len(tr)==11448,'Unexpected historical timing coverage')
    model=fit(tr);del tr
    raw,by=verified_cache('recent',recent,cfg);del raw
    te,rs=samples(recent,by,theta,t['clock_pace_complexity']);del by
    require(len(te)==2061,'Unexpected recent timing coverage')
    print('Historical timing coverage:',hs,flush=True);print('Recent timing coverage:',rs,flush=True)
    config={'script_sha256':v1.digest(Path(__file__)),'thinking_weights_canonical_sha256':THINKING_CANONICAL,'frozen_weights_sha256':ex.FROZEN_WEIGHT,'expanded_inputs':ex.EXPECTED,'candidate_features':NAMES,'alpha':ALPHA,'thresholds_seconds':THRESHOLDS,'distribution':'Gaussian on log1p duration, clipped to zero and available clock; conditional survival reweighting'}
    report={'config':config,'historical_coverage':hs,'recent_coverage':rs,'residual_sigma':model['sigma'],'recent_development':{str(t):score(te,model,t) for t in (0,*THRESHOLDS)},'by_player':{p:{str(t):score([r for r in te if r['player']==p],model,t) for t in THRESHOLDS} for p in sorted(v1.TARGETS)},'wall_seconds':round(time.perf_counter()-start,2),'warnings':['Retrospective fixed elapsed thresholds use final recorded duration only to determine which positions would still be ongoing; the candidate prediction uses no actual move or duration. Baselines use the exact same surviving positions.','Gaussian residual distribution and clock-derived durations are approximations. Survival probability is not established as calibrated.','Selective known-control benchmark reused for development; paired intervals descriptive, not adjusted for multiple thresholds. No championship outcomes or moves used to fit or score.','No live clock estimates used; no existing weights or running system changed.']}
    OUT.mkdir(parents=True,exist_ok=True);ex.write(OUT/'weights.json',{'config':config,'model':model});ex.write(OUT/'training_report.json',report);print(json.dumps({k:v for k,v in report.items() if k!='config'},indent=2));print('Output:',OUT,flush=True)

if __name__=='__main__':main()
