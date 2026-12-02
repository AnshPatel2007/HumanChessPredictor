"""Experimental thinking-time regression, using existing verified feature caches.
Run from ChessPredictor root. No engine, GPU, or network calls. Spectator research only.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, json, math, time
import numpy as np
import train_personalizer_v1 as v1
import train_expanded_personalizer as ex
from train_personalizer_v2 import verified_cache
from train_clock_context_v2 import parse_control, phase_for

OUT=Path('data/models/thinking_time_v1')
EXP_HASH='77f01ebc5bec4ea197addb0aa077e1f17c47b70b24fdd75f312a92aeeba8c37f'
CLOCK_NAMES=['sindarov','black','log_move','log_own_clock','log_opponent_clock','opponent_clock_missing','log_increment','finite_stage','log_remaining','log_budget','near_deadline','log_prior_own_median','prior_own_missing','log_previous_opp_time','previous_opp_missing']
EXTRA=['log_legal_moves','dsc_entropy','v1_entropy','dsc_top_probability','v1_top_probability','v1_top_gap','capture_fraction','check_fraction','stockfish_top5_gap_mean','dsc_sf_disagree','single_legal_move','sindarov_x_entropy']
NAMES=CLOCK_NAMES+EXTRA
ALPHA=.1

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def clock(c):
    try:
        c=float(c)
        return c if math.isfinite(c) and 0<=c<=30000 else None
    except (TypeError,ValueError):return None

def stage_boundary(schedule,move):
    p=phase_for(schedule,move)
    return p['end']==move or (p['index']>0 and p['start']==move)

def duration(previous,current,schedule,move):
    # Assume post-move clocks include the increment. Never infer a stage bonus.
    if schedule is None:return None,'unknown_control'
    if move==1:return None,'first_move'
    if stage_boundary(schedule,move):return None,'stage_boundary'
    a,b=clock(previous),clock(current)
    if a is None or b is None:return None,'missing_clock'
    inc=phase_for(schedule,move)['increment'];d=a+inc-b
    if d<0 or d>a or a<=0:return None,'inconsistent_clock'
    return d,None

def softmax(z):
    p=np.exp(z-np.max(z));return p/p.sum()

def entropy(p):
    return float(-np.sum(p*np.log(np.maximum(p,1e-300)))/math.log(len(p))) if len(p)>1 else 0.

def features(r,own,opp,schedule,own_history,opp_previous,theta):
    # No label, current clock after the move, or future moves enter this function.
    ply=r['ply'];move=ply//2+1;p=phase_for(schedule,move);n=p['remaining'];inc=p['increment']
    budget=(own+inc*(n-1))/n if n is not None else own
    def log(v):return math.log1p(v)
    z=[r['player']=='sindarov',ply%2,log(move),log(own),log(opp or 0),opp is None,log(inc),n is not None,log(n or 0),log(budget),n is not None and n<=3,log(float(np.median(own_history))) if own_history else 0,not own_history,log(opp_previous or 0),opp_previous is None]
    x=np.asarray(r['x']);b=np.asarray(r['base']);d=softmax(b);v=softmax(b+x@theta);ordered=np.sort(v);col=lambda s:x[:,v1.NAMES.index(s)]
    listed=col('sf_top5')>0
    e=entropy(v)
    z += [log(len(d)),entropy(d),e,max(d),max(v),ordered[-1]-ordered[-2] if len(v)>1 else 1.,np.mean(col('capture')),np.mean(col('check')),float(np.mean(col('sf_gap_if_listed')[listed])) if listed.any() else 0.,r['moves'][int(np.argmax(d))]!=r['sf_top'],len(d)==1,e*(r['player']=='sindarov')]
    z=np.asarray(z,dtype=float);require(z.shape==(len(NAMES),) and np.isfinite(z).all(),'Feature integrity');return z

def extract(games,by,theta):
    rows=[];stats=Counter();controls=Counter()
    for g in games:
        schedule=parse_control(g.get('time_control_raw'));controls[str(g.get('time_control_raw'))]+=1
        stats['games']+=1;stats['known_schedule_games']+=int(schedule is not None)
        rs={r['ply']:r for r in by[g['game_id']]};clocks=g['post_move_clock_seconds'];prev=[None,None];history=[[],[]];last=[None,None]
        require(len(clocks)==len(g['moves_uci']),'Clock alignment')
        for ply,current in enumerate(clocks):
            side=ply%2;move=ply//2+1;own=prev[side];opp=prev[1-side]
            # The other player's next turn may be immediately after a stage grant.
            # Omit that ambiguous snapshot from context, not just from labels.
            opp_next=move+side
            if schedule and phase_for(schedule,opp_next)['index']>0 and phase_for(schedule,opp_next)['start']==opp_next:opp=None
            label,reason=duration(own,current,schedule,move)
            if ply in rs:
                stats['candidate_positions']+=1
                if reason:stats['excluded_'+reason]+=1
                else:
                    r=rs[ply];require(r['moves'][r['label']]==g['moves_uci'][ply],'Cache mismatch')
                    x=features(r,own,opp,schedule,history[side],last[1-side],theta)
                    rows.append({'game_id':g['game_id'],'player':r['player'],'ply':ply,'seconds':label,'own_clock':own,'x':x})
                    stats['usable_positions']+=1;stats['zero_seconds']+=int(label==0)
            # Only after features have been constructed may this move update pace history.
            last[side]=label
            if label is not None:history[side].append(label)
            prev[side]=clock(current)
    stats['games_with_labels']=len({r['game_id'] for r in rows})
    return rows,dict(stats),dict(controls)

def fit(rows,n):
    X=np.stack([r['x'][:n] for r in rows]);y=np.log1p([r['seconds'] for r in rows]);counts=Counter(r['game_id'] for r in rows);w=np.array([1/counts[r['game_id']] for r in rows]);w/=w.sum()
    mean=w@X;scale=np.sqrt(w@((X-mean)**2));scale=np.maximum(scale,1e-6);Z=(X-mean)/scale;intercept=float(w@y)
    beta=np.linalg.solve((Z.T*w)@Z+ALPHA*np.eye(n),Z.T@(w*(y-intercept)))
    return {'features':NAMES[:n],'mean':mean.tolist(),'scale':scale.tolist(),'intercept':intercept,'coef':beta.tolist()}

def predict_log(model,rows):
    n=len(model['features']);X=np.stack([r['x'][:n] for r in rows]);return model['intercept']+((X-model['mean'])/model['scale'])@model['coef']

def bounded(z,rows):return np.clip(z,0,np.log1p([r['own_clock'] for r in rows]))

def metrics(rows,z):
    z=bounded(z,rows);actual=np.array([r['seconds'] for r in rows]);guess=np.expm1(z);err=guess-actual;logerr=z-np.log1p(actual);cnt=Counter(r['game_id'] for r in rows);w=np.array([1/cnt[r['game_id']] for r in rows]);w/=w.sum()
    return {'positions':len(rows),'games':len(cnt),'mae_seconds':float(np.mean(abs(err))),'median_absolute_error_seconds':float(np.median(abs(err))),'rmse_log1p':float(np.sqrt(np.mean(logerr**2))),'game_balanced_log_mae':float(w@abs(logerr)),'median_predicted_seconds':float(np.median(guess)),'median_observed_seconds':float(np.median(actual))}

def paired(rows,a,b):
    actual=np.log1p([r['seconds'] for r in rows]);delta=abs(bounded(b,rows)-actual)-abs(bounded(a,rows)-actual);groups=defaultdict(list)
    for r,d in zip(rows,delta):groups[r['game_id']].append(d)
    arr=np.array([[len(v),sum(v)] for v in groups.values()]);rng=np.random.default_rng(20261202);s=arr[rng.integers(len(arr),size=(4000,len(arr)))].sum(axis=1)
    return {'log_mae_reduction':float(delta.mean()),'percentile_95_interval':np.percentile(s[:,1]/s[:,0],[2.5,97.5]).tolist()}

def self_test():
    s=((40,7200,0),(None,1800,30));require(duration(120,100,s,39)==(20,None),'Normal clock');require(duration(120,1900,s,40)[1]=='stage_boundary' and duration(1900,1800,s,41)[1]=='stage_boundary','Boundary');require(duration(120,130,s,42)==(20,None),'Increment');require(duration(120,151,s,42)[1]=='inconsistent_clock','Negative label');require(duration(120,10,None,2)[1]=='unknown_control','Unknown rule');require(duration(None,10,s,2)[1]=='missing_clock','Missing clock');require(duration(120,120,s,39)==(0,None),'Zero time');require(duration(120,100,s,1)[1]=='first_move','First move')
    rows=[{'game_id':str(i//3),'seconds':i+1,'own_clock':100,'x':np.arange(len(NAMES))*i/100} for i in range(1,12)];m=fit(rows,len(NAMES));z=predict_log(m,rows);require(np.isfinite(z).all() and metrics(rows,z)['positions']==11,'Regression');require(paired(rows,z,z)['log_mae_reduction']==0,'Paired equality')
    # Verify the feature API can run with no actual label supplied.
    r={'ply':4,'player':'gukesh','moves':['a','b'],'base':np.log([.6,.4]),'x':np.zeros((2,len(v1.NAMES))),'sf_top':'a'};a=features(r,120,130,s,[],None,np.zeros(len(v1.NAMES)));require(np.isfinite(a).all(),'Pre-move feature test')
    print('Clock reconstruction, stage exclusion, pre-move features and regression self-tests passed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');args=ap.parse_args();self_test()
    if args.self_test:return
    start=time.perf_counter();ep=ex.OUT/'weights.json';fp=v1.OUT/'weights.json';require(v1.digest(ep)==EXP_HASH and v1.digest(fp)==ex.FROZEN_WEIGHT,'Weight hash mismatch');w=json.loads(ep.read_text());f=json.loads(fp.read_text());cfg=f['config'];require(w['features']==v1.NAMES and w['config']['v1_config']==cfg,'Weight schema mismatch')
    require(v1.digest(Path(v1.__file__))==cfg['script_sha256'] and v1.digest(Path(ex.__file__))==w['config']['script_sha256'],'Training helper changed')
    for n,h in cfg['input_sha256'].items():require(v1.digest(v1.ROOT/n)==h,'Original dataset changed: '+n)
    for n,h in ex.EXPECTED.items():require(v1.digest(ex.DATA/n)==h,'Expanded dataset changed: '+n)
    for n,h in ex.CACHE_HASH.items():require(v1.digest(v1.OUT/(n+'_features.jsonl'))==h,'Frozen cache changed: '+n)
    old,recent,_=v1.select();hist,excluded=ex.select(v1.load(ex.DATA/'classical_historical.jsonl'),recent,v1.load(ex.DATA/'wcc_holdout.jsonl'),old);require(len(hist)==308 and len(recent)==107 and not excluded,'Unexpected selection')
    theta=np.asarray(f['theta']);orig,by=verified_cache('historical',old,cfg);del orig
    for g in hist:
        if g['game_id'] not in by:
            rs=ex.cached(g,w['config'],ex.OUT/'game_features'/(g['game_id']+'.json'));require(rs is not None,'Missing expanded cache: '+g['game_id']);by[g['game_id']]=rs
    tr,hs,hc=extract(hist,by,theta);del by
    rr,rb=verified_cache('recent',recent,cfg);del rr;te,rs,rc=extract(recent,rb,theta);del rb
    print('Historical clock coverage:',hs,flush=True);print('Recent clock coverage:',rs,flush=True);require(len(tr)>100 and len(te)>100,'Insufficient usable clock samples')
    # Game-balanced ridge on log1p(seconds); no development labels used for fitting.
    med={p:float(np.median(np.log1p([r['seconds'] for r in tr if r['player']==p]))) for p in sorted(v1.TARGETS)}
    m0=fit(tr,len(CLOCK_NAMES));m1=fit(tr,len(NAMES));preds={'player_median':np.array([med[r['player']] for r in te]),'clock_and_pace':predict_log(m0,te),'clock_pace_complexity':predict_log(m1,te)}
    def compare(ix):return {k:metrics([te[i] for i in ix],z[ix]) for k,z in preds.items()}
    subsets={'all':np.arange(len(te))}
    for p in sorted(v1.TARGETS):subsets[p]=np.array([i for i,r in enumerate(te) if r['player']==p],dtype=int)
    for name,lo,hi in [('opening',0,24),('middle_plies',24,60),('later_plies',60,10000)]:subsets[name]=np.array([i for i,r in enumerate(te) if lo<=r['ply']<hi],dtype=int)
    config={'script_sha256':v1.digest(Path(__file__)),'expanded_weights_sha256':EXP_HASH,'frozen_weights_sha256':ex.FROZEN_WEIGHT,'expanded_inputs':ex.EXPECTED,'clock_parser_sha256':v1.digest(Path(__import__('train_clock_context_v2').__file__)),'alpha':ALPHA,'label':'previous post-move clock + current increment - current post-move clock; exclude first move and both sides of staged deadline','features':NAMES}
    report={'config':config,'historical_coverage':hs,'recent_coverage':rs,'historical_controls':hc,'recent_controls':rc,'recent_development':{k:compare(ix) for k,ix in subsets.items() if len(ix)},'paired_complexity_vs_clock':paired(te,preds['clock_pace_complexity'],preds['clock_and_pace']),'wall_seconds':round(time.perf_counter()-start,2),'warnings':['Labels are clock-derived estimates, not measured thinking time. Increment timing, rounded clocks, pauses, and broadcast errors can distort them.','Only recognized schedules and consecutive valid same-player snapshots; first moves, deadline moves and immediately following moves excluded. Coverage is selective, not representative of all games.','Complexity signals are cached policy and legal-move proxies, not private intentions. Previous pace uses earlier observed clocks only.','Log-space regression predicts typical duration, not expected seconds or calibrated intervals. No elapsed live time conditioning.','Reused recent development benchmark; WCC not fitted or scored; no live changes.']}
    OUT.mkdir(parents=True,exist_ok=True);ex.write(OUT/'weights.json',{'config':config,'player_median_log1p':med,'clock_and_pace':m0,'clock_pace_complexity':m1});ex.write(OUT/'training_report.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ('config','historical_controls','recent_controls')},indent=2));print('Output:',OUT,flush=True)

if __name__=='__main__':main()
