"""Train expanded-data challengers without modifying the frozen live predictor.
Run from ChessPredictor root. Per-game feature caches allow interrupted work to resume.
"""
from pathlib import Path
from collections import Counter
import argparse, json, math, time, hashlib
import numpy as np
from scipy.optimize import minimize
import train_personalizer_v1 as v1
from train_personalizer_v2 import verified_cache

DATA=Path('data/prepared/v3_identity_recovery')
OUT=Path('data/models/personalizer_expanded_v1')
EXPECTED={'classical_historical.jsonl':'7b1d0dd5ff64dbd6a7e81859a9fd14762410b2d5f77416b2bc24f242bff46200','classical_recent_validation.jsonl':'1117173c7e43f9a95aa30f1c559f9f8afbc1955a15a982f59f592ffa5e469acf','wcc_holdout.jsonl':'dc497f46aaed52a36f5c1bb23c1db6c4fc3bb2bf6d78e0eb746ea4c29b3499c8'}
FROZEN_WEIGHT='b2a61973a2d06ef8840e7a6b31cc9f3161af046134f726b98236942a5e1f294e'
CACHE_HASH={'historical':'1e9a2943d12f0a144fd1f8702a0cf83ec5acd5fd4533d7a1be8052f589bf29e0','recent':'3181ba037d4108b17cd6825044be6c71e5708f25cfacc2e4a49818bb0028eadd'}
L2=.03

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def checksum(obj):return hashlib.sha256(canonical(obj)).hexdigest()
def write(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_bytes(json.dumps(obj,indent=2,allow_nan=False).encode('utf-8'));tmp.replace(path)

def feature_inputs(g):
    return {k:g.get(k) for k in ('white_id','black_id','white_elo','black_elo','moves_uci','post_move_clock_seconds')}

def select(h,r,w,old):
    require(len({g['game_id'] for g in h})==len(h),'Duplicate training IDs')
    require(all(g['source'] in ('lichess_archive','lichess_dataset') and g['time_class']=='classical' and g['split_candidate']=='historical_train_candidate' and g['date_max_source_reported']<='2025-11-30' and len(g['moves_uci'])==len(g['post_move_clock_seconds']) and bool(v1.TARGETS.intersection((g['white_id'],g['black_id']))) for g in h),'Invalid expanded historical input')
    by={g['game_id']:g for g in h}
    for g in old:
        require(g['game_id'] in by and feature_inputs(g)==feature_inputs(by[g['game_id']]),'Old game or feature input changed: '+g['game_id'])
    oldids={g['game_id'] for g in old}
    keep=list(old);excluded=[]
    for g in sorted((g for g in h if g['game_id'] not in oldids),key=lambda g:(-len(g['moves_uci']),g['game_id'])):
        if any(v1.prefix_collision(g,a) for a in keep+r+w) or any(g['moves_uci']==a['moves_uci'] for a in keep+r+w):excluded.append(g['game_id'])
        else:keep.append(g)
    return keep,excluded

def valid_rows(g,rows):
    expected=[i for i in range(len(g['moves_uci'])) if g['white_id' if i%2==0 else 'black_id'] in v1.TARGETS]
    require([r['ply'] for r in rows]==expected,'Missing/duplicate feature positions')
    for r in rows:
        ply=r['ply'];n=len(r['moves']);x=np.asarray(r['x']);b=np.asarray(r['base']);label=r['label']
        require(r['game_id']==g['game_id'] and r['player']==g['white_id' if ply%2==0 else 'black_id'] and 0<=label<n and r['moves'][label]==g['moves_uci'][ply] and n==len(set(r['moves'])) and x.shape==(n,len(v1.NAMES)) and b.shape==(n,) and np.isfinite(x).all() and np.isfinite(b).all() and np.isclose(np.exp(b).sum(),1,atol=1e-5),'Invalid feature row')
        require(r['sf_top'] in r['moves'] and r['sf_order'][0]==r['sf_top'] and set(r['sf_order'])<=set(r['moves']),'Invalid engine candidates')
    return rows

def cached(g,config,path):
    if not path.exists():return None
    obj=json.loads(path.read_text(encoding='utf-8'))
    if obj.get('config')!=config or obj.get('game_input_sha256')!=checksum(feature_inputs(g)) or obj.get('rows_sha256')!=checksum(obj.get('rows')):raise RuntimeError('Cache mismatch, inspect or remove only this cache file: '+str(path))
    return valid_rows(g,obj['rows'])

def save_cache(g,config,path,rows):
    valid_rows(g,rows)
    write(path,{'config':config,'game_input_sha256':checksum(feature_inputs(g)),'rows_sha256':checksum(rows),'rows':rows})

def fit(data,rows,games,half_life=None):
    x,b,starts,lens,labels,w=data
    if half_life is not None:
        years={g['game_id']:int(g['date_max_source_reported'][:4]) for g in games}
        w=w*np.array([2**(-(2025-years[r['game_id']])/half_life) for r in rows]);w=w/w.sum()
    res=minimize(v1.objective,np.zeros(len(v1.NAMES)),args=((x,b,starts,lens,labels,w),L2),jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-10})
    require(res.success,str(res.message));return res.x,int(res.nit)

def paired(rows,theta,baseline):
    groups={}
    for r in rows:
        x=np.asarray(r['x']);b=np.asarray(r['base']);lab=r['label'];a=b+x@theta;c=b+x@baseline
        def loss(z):return float(np.logaddexp.reduce(z)-z[lab])
        groups.setdefault(r['game_id'],[]).append([int(np.argmax(a)==lab)-int(np.argmax(c)==lab),loss(c)-loss(a)])
    arr=np.array([[len(v),*np.sum(v,axis=0)] for v in groups.values()]);rng=np.random.default_rng(20261202)
    samples=arr[rng.integers(len(arr),size=(4000,len(arr)))].sum(axis=1);values=samples[:,1:]/samples[:,:1]
    return {k:{'estimate':float(arr[:,i+1].sum()/arr[:,0].sum()),'percentile_95_interval':np.percentile(values[:,i],[2.5,97.5]).tolist()} for i,k in enumerate(('top1_delta','log_loss_reduction'))}

def self_test():
    import tempfile
    g={'game_id':'g','source':'lichess_archive','time_class':'classical','split_candidate':'historical_train_candidate','date_max_source_reported':'2024-01-01','white_id':'gukesh','black_id':'other','moves_uci':['a'],'post_move_clock_seconds':[20]}
    row={'game_id':'g','player':'gukesh','ply':0,'moves':['a','b'],'base':np.log([.4,.6]).tolist(),'x':[[1.]+[0.]*(len(v1.NAMES)-1),[0.]*len(v1.NAMES)],'label':0,'sf_top':'a','sf_order':['a','b']}
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'g.json';save_cache(g,{'a':1},p,[row]);require(cached(g,{'a':1},p)==[row],'Cache round trip')
        try:cached({**g,'post_move_clock_seconds':[21]},{'a':1},p)
        except RuntimeError:pass
        else:raise AssertionError('Stale cache accepted')
    h,excluded=select([g,{**g,'game_id':'duplicate'}],[],[],[g]);require(len(h)==1 and excluded==['duplicate'],'Duplicate screening')
    t,_=fit(v1.pack([row]),[row],[g],2);require(np.isfinite(t).all(),'Fit')
    require(paired([row],np.r_[2.,np.zeros(len(v1.NAMES)-1)],np.zeros(len(v1.NAMES)))['top1_delta']['estimate']==1,'Paired test')
    print('Expanded selection, cache integrity, recency fit and paired comparison self-tests passed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--engine');args=ap.parse_args();self_test()
    if args.self_test:return
    start=time.perf_counter();wf=v1.OUT/'weights.json';require(v1.digest(wf)==FROZEN_WEIGHT,'Frozen V1 weights changed');w=json.loads(wf.read_text());cfg=w['config'];theta=np.asarray(w['theta']);require(w['features']==v1.NAMES,'Frozen schema mismatch')
    require(v1.digest(Path(v1.__file__))==cfg['script_sha256'],'Original V1 script changed')
    for n,h in cfg['helper_sha256'].items():require(v1.digest(Path(n))==h,'Helper changed: '+n)
    for n,h in cfg['input_sha256'].items():require(v1.digest(v1.ROOT/n)==h,'Original dataset changed: '+n)
    for n,h in EXPECTED.items():require(v1.digest(DATA/n)==h,'Expanded dataset changed: '+n)
    for n,h in CACHE_HASH.items():require(v1.digest(v1.OUT/(n+'_features.jsonl'))==h,'Frozen cache changed: '+n)
    old,recent,_=v1.select();orig,oby=verified_cache('historical',old,cfg);rr,_=verified_cache('recent',recent,cfg)
    hist,excluded=select(v1.load(DATA/'classical_historical.jsonl'),recent,v1.load(DATA/'wcc_holdout.jsonl'),old)
    require(len(old)==141 and len(recent)==107,'Unexpected frozen selection');new=[g for g in hist if g['game_id'] not in oby]
    print(f'Historical {len(hist)} games: {len(old)} cached, {len(new)} additional, {len(excluded)} excluded. Recent {len(recent)} games unchanged.',flush=True)
    import chess.engine,torch
    from chessds_dsc import DSC
    from test_stockfish import locate
    ep=locate(args.engine);dp=Path.home()/'.cache/chessds-dsc/dsc-150m/dsc-150m-v1.safetensors'
    require(v1.digest(ep)==cfg['stockfish_sha256'] and v1.digest(dp)==cfg['dsc_weights_sha256'],'Engine or DSC changed');require(torch.__version__==cfg['torch_version'],'Torch version changed')
    OUT.mkdir(parents=True,exist_ok=True);cache_dir=OUT/'game_features';cache_dir.mkdir(exist_ok=True)
    config={'v1_config':cfg,'expanded_inputs':EXPECTED,'script_sha256':v1.digest(Path(__file__)),'threads':4,'hash_mb':256,'nodes':cfg['nodes']}
    new_rows=[];missing=[]
    for g in new:
        p=cache_dir/(g['game_id']+'.json');rows=cached(g,config,p)
        if rows is None:missing.append(g)
        else:new_rows.extend(rows)
    print(f'Resuming: {len(new)-len(missing)} new games already cached; {len(missing)} left.',flush=True)
    if missing:
        require(torch.cuda.is_available(),'CUDA unavailable');model=DSC.load('dsc-150m',device='cuda')
        with chess.engine.SimpleEngine.popen_uci(str(ep),timeout=60) as engine:
            engine.configure({k:v for k,v in {'Threads':4,'Hash':256,'UCI_ShowWDL':True}.items() if k in engine.options});engine.ping()
            for i,g in enumerate(missing,1):
                _,rows=next(v1.generate([g],model,engine,cfg['nodes']));save_cache(g,config,cache_dir/(g['game_id']+'.json'),rows);new_rows.extend(rows)
                print(f'New games {len(new)-len(missing)+i}/{len(new)}; {len(new_rows)} additional positions',flush=True)
        del model
    rows=orig+new_rows;data=v1.pack(rows);equal,it1=fit(data,rows,hist);weighted,it2=fit(data,rows,hist,2);del data
    def compare(rs):return {'stockfish':v1.metrics(rs,stockfish=True),'dsc':v1.metrics(rs),'frozen_v1':v1.metrics(rs,theta),'expanded_equal':v1.metrics(rs,equal),'expanded_recency':v1.metrics(rs,weighted)}
    report={'config':config,'historical_games':len(hist),'new_games':len(new),'overlap_excluded_ids':excluded,'historical_positions':len(rows),'new_positions':len(new_rows),'recent_games':len(recent),'recent_positions':len(rr),'iterations':{'equal':it1,'recency':it2},'recent_development':{k:compare(rs) for k,rs in [('all',rr),('gukesh',[r for r in rr if r['player']=='gukesh']),('sindarov',[r for r in rr if r['player']=='sindarov']),('opening',[r for r in rr if r['ply']<24]),('later',[r for r in rr if r['ply']>=24])]},'paired_vs_frozen':{'expanded_equal':paired(rr,equal,theta),'expanded_recency':paired(rr,weighted,theta)},'wall_seconds':round(time.perf_counter()-start,2),'warnings':['Same 28 features and original evaluation cache; new feature generation can vary with multithreaded Stockfish search.','Coarse source-reported year weighting, two-year half-life fixed before evaluation.','Recovered metadata has remaining date and time-control uncertainty. Recent set is reused development data, not independent test.','Whole-game bootstrap intervals descriptive, not corrected for repeated model comparisons. No WCC fitting or scoring.','Challengers only; frozen live weights unchanged.']}
    write(OUT/'weights.json',{'config':config,'features':v1.NAMES,'equal_theta':equal.tolist(),'recency_theta':weighted.tolist(),'half_life_years':2});write(OUT/'training_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='config'},indent=2));print('Output:',OUT)

if __name__=='__main__':main()
