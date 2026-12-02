"""Chronological cross-game expert adaptation experiment (spectator only).
Run from ChessPredictor root. Uses the frozen recent feature cache; no engines,
network, training-data changes, or live state changes. Not a deployment tool.
"""
from pathlib import Path
from datetime import date
from collections import defaultdict
import argparse, json, math, time
import numpy as np
import train_personalizer_v1 as v1
from train_personalizer_v2 import verified_cache

OUT=Path('data/models/persistent_learning_v1')
FROZEN='b2a61973a2d06ef8840e7a6b31cc9f3161af046134f726b98236942a5e1f294e'
CACHE='3181ba037d4108b17cd6825044be6c71e5708f25cfacc2e4a49818bb0028eadd'
PRIOR=.75; ETA=.25; RETENTION=.98; HALF_LIFE=30.; STRENGTH=2.; CARRY=.6
PLAYERS=('gukesh','sindarov')
NAMES=('dsc','frozen_v1','reset_adaptive','persistent_prior_only','persistent_adaptive')

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def logit(p):return math.log(p/(1-p))
BASE=logit(PRIOR); LO=logit(.1); HI=logit(.95)
def sigmoid(z):return 1/(1+math.exp(-z))
def clip(z):return float(np.clip(z,LO,HI))
def softmax(z):
    z=np.asarray(z,dtype=float);p=np.exp(z-z.max());return p/p.sum()
def update(z,anchor,p1,p0,label):
    delta=math.log(max(float(p1[label]),1e-30))-math.log(max(float(p0[label]),1e-30))
    return clip(anchor+RETENTION*(z-anchor)+ETA*delta)
def prior_for(player,start,records):
    # A game with a date interval overlapping this start is never visible.
    eligible=[r for r in records if r['player']==player and date.fromisoformat(r['end'])<start]
    weights=[2**(-((start-date.fromisoformat(r['end'])).days)/HALF_LIFE) for r in eligible]
    shift=sum(w*r['reset_final_shift'] for w,r in zip(weights,eligible))/(STRENGTH+sum(weights))
    return clip(BASE+CARRY*shift),len(eligible),sum(weights)
def grade(p,label):
    rank=int(np.flatnonzero(np.argsort(-p,kind='stable')==label)[0])+1
    return {'rank':rank,'loss':-math.log(max(float(p[label]),1e-30))}
def mixture(z,p1,p0):
    w=sigmoid(z);return w*p1+(1-w)*p0

def replay(games,by,theta):
    records=[];scored=[];summaries=[]
    ids=[g['game_id'] for g in games];require(len(ids)==len(set(ids)),'Duplicate game IDs')
    for g in sorted(games,key=lambda x:(x['date_min_source_reported'],x['date_max_source_reported'],x['game_id'])):
        gid=g['game_id'];start=date.fromisoformat(g['date_min_source_reported']);end=date.fromisoformat(g['date_max_source_reported']);require(start<=end,'Invalid interval')
        anchors={p:prior_for(p,start,records) for p in PLAYERS};reset={p:BASE for p in PLAYERS};persist={p:anchors[p][0] for p in PLAYERS};counts=defaultdict(int);game_rows=[]
        for r in by[gid]:
            p=r['player'];require(p in PLAYERS,'Unexpected player');label=r['label'];base=np.asarray(r['base']);p0=softmax(base);p1=softmax(base+np.asarray(r['x'])@theta)
            # All five distributions computed before revealing this cached label.
            policies={'dsc':p0,'frozen_v1':p1,'reset_adaptive':mixture(reset[p],p1,p0),'persistent_prior_only':mixture(anchors[p][0],p1,p0),'persistent_adaptive':mixture(persist[p],p1,p0)}
            row={'game_id':gid,'player':p,'ply':r['ply'],'prior_games':anchors[p][1],**{k:grade(v,label) for k,v in policies.items()}}
            game_rows.append(row);counts[p]+=1
            reset[p]=update(reset[p],BASE,p1,p0,label);persist[p]=update(persist[p],anchors[p][0],p1,p0,label)
        # Only reset-relative shifts stored, to avoid recursively double counting earlier evidence.
        for p in PLAYERS:
            if counts[p]:
                records.append({'game_id':gid,'player':p,'start':start.isoformat(),'end':end.isoformat(),'positions':counts[p],'reset_final_shift':reset[p]-BASE})
                summaries.append({'game_id':gid,'player':p,'start':start.isoformat(),'end':end.isoformat(),'positions':counts[p],'prior_games':anchors[p][1],'effective_prior_games':anchors[p][2],'starting_v1_weight':sigmoid(anchors[p][0]),'ending_v1_weight':sigmoid(persist[p]),'reset_ending_weight':sigmoid(reset[p])})
        scored.extend(game_rows)
    return scored,summaries,records

def metrics(rows):
    if not rows:return {'positions':0,'games':0}
    return {'positions':len(rows),'games':len({r['game_id'] for r in rows}),'models':{k:{'top1':float(np.mean([r[k]['rank']==1 for r in rows])),'top3':float(np.mean([r[k]['rank']<=3 for r in rows])),'top5':float(np.mean([r[k]['rank']<=5 for r in rows])),'mrr':float(np.mean([1/r[k]['rank'] for r in rows])),'log_loss':float(np.mean([r[k]['loss'] for r in rows]))} for k in NAMES}}
def paired(rows,challenger,baseline):
    # Descriptive game-level comparison only: online learning creates cross-game dependence.
    by=defaultdict(list)
    for r in rows:by[r['game_id']].append([int(r[challenger]['rank']==1)-int(r[baseline]['rank']==1),r[baseline]['loss']-r[challenger]['loss']])
    if not by:return {}
    arr=np.array([[len(v),*np.sum(v,axis=0)] for v in by.values()]);d=arr[:,1:].sum(axis=0)/arr[:,0].sum()
    return {'top1_delta':float(d[0]),'log_loss_reduction':float(d[1]),'games_with_positive_log_loss_reduction':int((arr[:,2]>0).sum()),'games_with_negative_log_loss_reduction':int((arr[:,2]<0).sum()),'games_with_equal_log_loss':int((arr[:,2]==0).sum())}
def write(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_bytes(json.dumps(obj,indent=2,allow_nan=False).encode());tmp.replace(p)

def self_test():
    def g(i,a,b):return {'game_id':i,'date_min_source_reported':a,'date_max_source_reported':b}
    games=[g('a','2026-01-01','2026-01-03'),g('b','2026-01-02','2026-01-03'),g('c','2026-01-03','2026-01-03'),g('d','2026-01-04','2026-01-04')]
    def r(i,p='gukesh',label=0):return {'game_id':i,'player':p,'ply':0,'base':np.log([.2,.8]).tolist(),'x':[[2.],[0.]],'label':label}
    by={g['game_id']:[r(g['game_id'])] for g in games};by['d'].append({**r('d','sindarov'),'ply':1})
    s,a,rec=replay(games,by,np.array([2.]));require([x['prior_games'] for x in a]==[0,0,0,3,0],'Overlapping date or player isolation failure')
    require(all(x['persistent_adaptive']==x['reset_adaptive'] for x in s[:3]),'Zero-history fallback')
    require(a[3]['starting_v1_weight']>PRIOR and a[4]['starting_v1_weight']==PRIOR,'Carryover or isolation')
    # Changing a later label cannot affect earlier predictions or starting weights.
    by2={**by,'d':[r('d',label=1),by['d'][1]]};s2,a2,_=replay(games,by2,np.array([2.]));require(s[:3]==s2[:3] and a[3]['starting_v1_weight']==a2[3]['starting_v1_weight'],'Future leakage')
    p1=np.array([.8,.2]);p0=np.array([.2,.8]);require(np.allclose(mixture(BASE,p1,p0),[.65,.35]) and update(BASE,BASE,p1,p0,1)<BASE,'Mixture/update arithmetic')
    require(metrics(s)['positions']==5 and paired(s,'reset_adaptive','reset_adaptive')['top1_delta']==0,'Scoring arithmetic')
    print('Persistent learning, date-boundary, player isolation and future-leakage tests passed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');args=ap.parse_args();self_test()
    if args.self_test:return
    t=time.perf_counter();wf=v1.OUT/'weights.json';require(v1.digest(wf)==FROZEN,'Frozen weights changed');w=json.loads(wf.read_text());cfg=w['config'];theta=np.asarray(w['theta']);require(w['features']==v1.NAMES and theta.shape==(len(v1.NAMES),) and np.isfinite(theta).all(),'Invalid V1 schema')
    for n,h in cfg['input_sha256'].items():require(v1.digest(v1.ROOT/n)==h,'Input changed: '+n)
    cache=v1.OUT/'recent_features.jsonl';require(v1.digest(cache)==CACHE,'Frozen cache changed');_,recent,_=v1.select();rs,by=verified_cache('recent',recent,cfg);require(len(recent)==107 and len(rs)==5334,'Unexpected recent benchmark size')
    for g in recent:
        for r in by[g['game_id']]:
            require(r['player']==g['white_id' if r['ply']%2==0 else 'black_id'],'Cached player mismatch')
            require(np.isfinite(r['x']).all() and np.isfinite(r['base']).all(),'Nonfinite features')
    rows,summaries,records=replay(recent,by,theta);require(len(rows)==len(rs),'Replay coverage mismatch')
    report={'config':{'script_sha256':v1.digest(Path(__file__)),'frozen_weights_sha256':FROZEN,'recent_cache_sha256':CACHE,'input_sha256':cfg['input_sha256'],'prior_v1':PRIOR,'eta':ETA,'within_game_retention':RETENTION,'cross_game_half_life_days':HALF_LIFE,'prior_strength_games':STRENGTH,'carry_multiplier':CARRY,'ordering':'strictly earlier source-reported end date before next start date'},'coverage':{'games':len(recent),'positions':len(rows),'positions_with_prior_games':sum(r['prior_games']>0 for r in rows),'player_game_summaries':len(summaries)},'recent_development':{'all':metrics(rows),**{p:metrics([r for r in rows if r['player']==p]) for p in PLAYERS},'prior_supported':metrics([r for r in rows if r['prior_games']>0])},'paired':{k:paired(rows,k,'reset_adaptive') for k in ('persistent_adaptive','persistent_prior_only','frozen_v1')},'wall_seconds':round(time.perf_counter()-t,2),'warnings':['Retrospective development replay with provisional reported dates, not prospective live validation. Overlapping date intervals cannot inform each other.','Fixed hand-chosen carry constants; no tuning or bootstrap claim. Cross-game dependence makes ordinary game bootstrap questionable.','Only V1/DSC mixture weights adapt; neural and residual model parameters are unchanged.','Research evidence export is NOT live state. No WCC moves used for learning or scoring, no live scripts modified.']}
    OUT.mkdir(parents=True,exist_ok=True);write(OUT/'learning_report.json',report);write(OUT/'game_learning.json',summaries);write(OUT/'research_evidence.json',{'mode':'offline_development_only','config':report['config'],'records':records});print(json.dumps(report,indent=2,allow_nan=False));print('Output:',OUT)
if __name__=='__main__':main()
