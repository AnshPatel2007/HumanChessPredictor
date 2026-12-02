"""Opponent behavior residual experiment. Run from project root; no engine/GPU work.
Profiles use only earlier calendar years or already observed moves in the same game.
"""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, json, time, re
import numpy as np
from scipy.optimize import minimize, check_grad
import train_personalizer_v1 as v1
import train_expanded_personalizer as ex
from train_personalizer_v2 import verified_cache

OUT=Path('data/models/opponent_style_v1')
EXP_HASH='77f01ebc5bec4ea197addb0aa077e1f17c47b70b24fdd75f312a92aeeba8c37f'
STYLE=['capture','check','pawn','queen']
CAND=['log_dsc','sf_top1','capture','check','pawn','queen','center_destination']
COLS=[v1.NAMES.index(n) for n in CAND]
NAMES=[f'{scope}_{s}_x_{c}' for scope in ('observed','prior_identity') for s in STYLE for c in CAND]
DIM=len(STYLE)*len(CAND)
L2=.03

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def known(p):return p in v1.TARGETS or bool(re.fullmatch(r'fide:[1-9][0-9]*',str(p)))

def year(g,field):return int(g[field][:4])

def summarize_move(b,m):
    import chess
    def feat(z):
        piece=b.piece_type_at(z.from_square)
        return [b.is_capture(z),b.gives_check(z),piece==chess.PAWN,piece==chess.QUEEN]
    options=list(b.legal_moves);require(m in options,'Illegal move')
    return np.array(feat(m),dtype=float)-np.mean([feat(z) for z in options],axis=0)

def prior_profile(records,identity,cutoff):
    # Records store only game-mean tendencies, never future-year data in a profile.
    if not known(identity):return np.zeros(len(STYLE)),0
    usable=[(y,a) for y,a in records.get(identity,[]) if y<cutoff]
    if not usable:return np.zeros(len(STYLE)),0
    # Half-life of two years, plus five neutral prior games.
    w=np.array([2**(-(cutoff-1-y)/2) for y,a in usable]);a=np.array([a for y,a in usable])
    return np.sum(w[:,None]*a,axis=0)/(5+w.sum()),len(usable)

def observed_profile(s,n):return np.asarray(s,dtype=float)/(8+n)

def features(x,observed,prior):
    cand=np.asarray(x)[:,COLS]
    return np.concatenate([(cand[:,None,:]*np.asarray(p)[None,:,None]).reshape(len(cand),DIM) for p in (observed,prior)],axis=1)

def profile_history(games):
    import chess
    records=defaultdict(list)
    for g in games:
        b=chess.Board();s=np.zeros((2,len(STYLE)));n=np.zeros(2,dtype=int)
        for u in g['moves_uci']:
            m=chess.Move.from_uci(u);i=0 if b.turn else 1
            s[i]+=summarize_move(b,m);n[i]+=1;b.push(m)
        for i,side in enumerate(('white','black')):
            p=g[side+'_id']
            if known(p) and n[i]:records[p].append((year(g,'date_max_source_reported'),s[i]/n[i]))
    return records

def augment(games,by,records,base_theta):
    import chess
    rows=[]
    for i,g in enumerate(games,1):
        b=chess.Board();rs={r['ply']:r for r in by[g['game_id']]};s=np.zeros((2,len(STYLE)));n=np.zeros(2,dtype=int)
        ids=[g['white_id'],g['black_id']];cutoff=year(g,'date_min_source_reported')
        profiles=[prior_profile(records,p,cutoff) for p in ids]
        for ply,u in enumerate(g['moves_uci']):
            m=chess.Move.from_uci(u);c=0 if b.turn else 1;other=1-c
            require(m in b.legal_moves,'Illegal source move')
            if ply in rs:
                r=rs[ply];x=np.asarray(r['x']);prior,support=profiles[other]
                require(r['player']==ids[c] and r['moves'][r['label']]==u and sorted(z.uci() for z in b.legal_moves)==r['moves'],'Cache alignment')
                z=np.asarray(r['base'])+x@base_theta;z-=np.logaddexp.reduce(z)
                f=features(x,observed_profile(s[other],n[other]),prior)
                require(f.shape==(len(r['moves']),len(NAMES)) and np.isfinite(f).all(),'Feature integrity')
                rows.append({'game_id':g['game_id'],'player':ids[c],'ply':ply,'moves':r['moves'],'label':r['label'],'base':z,'x':f.astype(np.float32),'identity_games':support,'observed_moves':int(n[other])})
            # Update only after candidate features for this position are constructed.
            s[c]+=summarize_move(b,m);n[c]+=1;b.push(m)
        if i%40==0 or i==len(games):print(f'Opponent context: {i}/{len(games)} games, {len(rows)} positions',flush=True)
    return rows

def fit(rows,dim):
    # Use separate observed-only fit, then joint fit. Other coefficients stay zero.
    x,b,starts,lens,labels,w=v1.pack(rows)
    data=(x[:,:dim],b,starts,lens,labels,w)
    r=minimize(v1.objective,np.zeros(dim),args=(data,L2),jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-10})
    require(r.success,str(r.message));return np.pad(r.x,(0,len(NAMES)-dim)),int(r.nit)

def self_test():
    a=np.ones(len(STYLE));records={'gukesh':[(2024,a),(2025,-a),(2026,100*a)]}
    p,n=prior_profile(records,'gukesh',2025);require(n==1 and np.allclose(p,a/6),'Future/year exclusion')
    require(prior_profile(records,'gukesh',2024)[1]==0 and prior_profile(records,'name:example',2027)[1]==0,'No unsupported identity')
    require(np.allclose(observed_profile(a,2),a/10),'Observed shrinkage')
    x=np.ones((2,len(v1.NAMES)));x[0]=0;f=features(x,a,np.zeros(len(STYLE)))
    require(f.shape==(2,len(NAMES)) and np.all(f[0]==0) and np.all(f[:,DIM:]==0),'Context feature shape')
    rows=[{'game_id':'a','moves':['a','b'],'base':np.log([.6,.4]),'x':f,'label':1}]
    data=v1.pack(rows);t=np.zeros(len(NAMES));require(check_grad(lambda z:v1.objective(z,data,L2)[0],lambda z:v1.objective(z,data,L2)[1],t)<1e-5,'Gradient')
    t,_=fit(rows,DIM);require(np.isfinite(t).all() and np.all(t[DIM:]==0),'Observed-only fit')
    print('Opponent chronology, shrinkage, gradient and optimizer tests passed',flush=True)

def chess_test():
    import chess
    b=chess.Board();f=b.fen();a=summarize_move(b,chess.Move.from_uci('e2e4'))
    require(b.fen()==f and np.isclose(a[2],.2) and a[0]==0,'Opening legal opportunity')
    b.push_uci('e2e4');b.push_uci('d7d5');a=summarize_move(b,chess.Move.from_uci('e4d5'));require(a[0]>0,'Capture opportunity')
    print('Chess behavior feature tests passed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');args=ap.parse_args();self_test();chess_test()
    if args.self_test:return
    start=time.perf_counter();fp=v1.OUT/'weights.json';ep=ex.OUT/'weights.json'
    require(v1.digest(fp)==ex.FROZEN_WEIGHT and v1.digest(ep)==EXP_HASH,'Weight hash mismatch')
    f=json.loads(fp.read_text());e=json.loads(ep.read_text());cfg=f['config'];require(f['features']==e['features']==v1.NAMES and e['config']['v1_config']==cfg,'Schema mismatch')
    require(v1.digest(Path(v1.__file__))==cfg['script_sha256'] and v1.digest(Path(ex.__file__))==e['config']['script_sha256'],'Training helper changed')
    for k,h in cfg['input_sha256'].items():require(v1.digest(v1.ROOT/k)==h,'Original input changed: '+k)
    for k,h in ex.EXPECTED.items():require(v1.digest(ex.DATA/k)==h,'Expanded input changed: '+k)
    for k,h in ex.CACHE_HASH.items():require(v1.digest(v1.OUT/(k+'_features.jsonl'))==h,'Frozen cache changed: '+k)
    old,recent,_=v1.select();hist,excluded=ex.select(v1.load(ex.DATA/'classical_historical.jsonl'),recent,v1.load(ex.DATA/'wcc_holdout.jsonl'),old)
    require(len(hist)==308 and len(recent)==107 and not excluded,'Unexpected selection')
    theta=np.asarray(e['equal_theta']);orig,by=verified_cache('historical',old,cfg);del orig
    for g in hist:
        if g['game_id'] not in by:
            rr=ex.cached(g,e['config'],ex.OUT/'game_features'/(g['game_id']+'.json'));require(rr is not None,'Missing expanded cache');by[g['game_id']]=rr
    records=profile_history(hist);print(f'Historical identity profiles: {len(records)}',flush=True)
    train=augment(hist,by,records,theta);del by;require(len(train)==14345,'Historical count')
    t0,i0=fit(train,DIM);t1,i1=fit(train,len(NAMES));del train
    rr,by=verified_cache('recent',recent,cfg);test=augment(recent,by,records,theta);require(len(test)==5334,'Recent count')
    oldrows={(r['game_id'],r['ply']):r for r in rr};frozen=np.asarray(f['theta']);zero=np.zeros(len(NAMES))
    def compare(rows):
        base=[oldrows[(r['game_id'],r['ply'])] for r in rows]
        return {'frozen_v1':v1.metrics(base,frozen),'expanded_equal':v1.metrics(rows),'observed_opponent':v1.metrics(rows,t0),'historical_plus_observed':v1.metrics(rows,t1)}
    subsets={'all':test,'gukesh':[r for r in test if r['player']=='gukesh'],'sindarov':[r for r in test if r['player']=='sindarov'],'identity_supported':[r for r in test if r['identity_games']>=1],'identity_two_plus':[r for r in test if r['identity_games']>=2],'identity_unseen':[r for r in test if r['identity_games']==0],'observed_10_plus':[r for r in test if r['observed_moves']>=10]}
    config={'script_sha256':v1.digest(Path(__file__)),'expanded_weights_sha256':v1.digest(ep),'frozen_weights_sha256':v1.digest(fp),'expanded_inputs':ex.EXPECTED,'features':NAMES,'style_features':STYLE,'candidate_features':CAND,'l2':L2,'prior_game_strength':5,'observed_move_strength':8,'half_life_years':2,'profile_cutoff':'strictly earlier source-reported calendar year'}
    report={'config':config,'historical_games':len(hist),'historical_positions':14345,'recent_games':len(recent),'recent_positions':len(test),'profile_identities':len(records),'identity_support_positions':{str(k):v for k,v in sorted(Counter(r['identity_games'] for r in test).items())},'iterations':{'observed':i0,'combined':i1},'recent_development':{k:compare(v) for k,v in subsets.items()},'paired_vs_expanded_equal':{'observed':ex.paired(test,t0,zero),'combined':ex.paired(test,t1,zero),'combined_vs_observed':ex.paired(test,t1,t0)},'wall_seconds':round(time.perf_counter()-start,2),'warnings':['Opponent style is an opportunity-adjusted behavioral proxy relative to uniform legal moves, not private intention or engine-adjusted strength.','Prior profiles use only earlier source-reported years and known FIDE/target IDs; name-only opponents use neutral priors. Historical games are only those involving target players.','Current-game profile includes only moves already observed, never the predicted actual move or future moves.','Expanded baseline fitted on historical games; residual fitted on same historical set; repeated recent development benchmark is not an independent test.','No WCC fitting or scoring; no live changes.']}
    OUT.mkdir(parents=True,exist_ok=True);ex.write(OUT/'weights.json',{'config':config,'base_theta':theta.tolist(),'observed_theta':t0.tolist(),'combined_theta':t1.tolist()});ex.write(OUT/'opponent_profiles.json',{'config':config,'records':{k:[{'year':y,'mean':a.tolist()} for y,a in v] for k,v in sorted(records.items())}});ex.write(OUT/'training_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='config'},indent=2));print('Output:',OUT)

if __name__=='__main__':main()
