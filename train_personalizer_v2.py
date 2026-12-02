"""V2 research candidate: historical opening prefixes, style residuals, coarse recency.
Reuses frozen V1 feature caches. No WCC prediction labels or recent labels used in fit.
Run from project root. No GPU inference or new downloads required.
"""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, json, math, time
import numpy as np
from scipy.optimize import minimize
import train_personalizer_v1 as v1

OUT=Path('data/models/personalizer_v2')
EXTRA=['player_opening_prefix_log_ratio','pooled_opening_prefix_log_ratio',
       'head_to_head_opening_prefix_log_ratio','historical_piece_preference',
       'historical_capture_preference','historical_check_preference']
NAMES=v1.NAMES+EXTRA
OPEN_PLIES=24
BOOK_STRENGTH=12.0
STYLE_STRENGTH=30.0
HALF_LIFE_YEARS=2.0
STYLE_COLS=[v1.NAMES.index(n) for n in ['pawn','knight','bishop','rook','queen','capture','check']]

def require(ok,message):
    if not ok: raise RuntimeError(message)

def year(g,which='min'):
    return int(g[f'date_{which}_source_reported'][:4])

def decay(y,anchor):
    return 2**(-max(0,anchor-y)/HALF_LIFE_YEARS)

def phase(ply):
    return 0 if ply<20 else 1 if ply<60 else 2

def softmax(z):
    z=np.asarray(z,dtype=float); p=np.exp(z-z.max()); return p/p.sum()

def book_adjust(counts, moves, p):
    c=np.array([counts.get(m,0.0) for m in moves]); n=c.sum()
    if not n:return np.zeros(len(moves)),0.0
    q=(c+BOOK_STRENGTH*p)/(n+BOOK_STRENGTH)
    return np.clip(np.log(q/p),-2,2),float(n)

def style_adjust(stats,x):
    n,obs,expected=stats
    # Shrink observed-versus-expected relative odds toward zero.
    rate=(obs+STYLE_STRENGTH*.5)/(n+STYLE_STRENGTH)
    base=(expected+STYLE_STRENGTH*.5)/(n+STYLE_STRENGTH)
    d=np.clip(np.log(rate/(1-rate))-np.log(base/(1-base)),-2,2)
    # The king category is implicit, with neutral piece adjustment.
    return np.column_stack((x[:,:5]@d[:5],x[:,5]*d[5],x[:,6]*d[6]))

def keys(g,r):
    ply=r['ply']; side='white' if ply%2==0 else 'black'; other='black' if side=='white' else 'white'
    player=r['player']; require(player==g[side+'_id'],'Player mismatch')
    prefix=' '.join(g['moves_uci'][:ply]); opponent=g[other+'_id']
    return [(player,side,prefix),('*',side,prefix),(player,side,opponent,prefix) if opponent in v1.TARGETS else None],(player,side,phase(ply))

def profile(games,rows_by_game,anchor):
    book=defaultdict(Counter); style={}
    for g in games:
        wt=decay(year(g,'max'),anchor)
        for r in rows_by_game[g['game_id']]:
            bk,sk=keys(g,r); actual=r['moves'][r['label']]
            if r['ply']<OPEN_PLIES:
                for k in bk:
                    if k is not None:book[k][actual]+=wt
            x=np.asarray(r['x'])[:,STYLE_COLS]; p=softmax(r['base'])
            n,o,e=style.get(sk,(0.0,np.zeros(7),np.zeros(7)))
            style[sk]=(n+wt,o+wt*x[r['label']],e+wt*(p@x))
    return book,style

def augment(games,rows_by_game,history,historical_rows):
    out=[]; coverage=Counter(); snapshots={}
    for g in games:
        # Exclude the entire current calendar year from profiling. No same-event or
        # same-year labels can enter the target game's profile; uncertain date ranges
        # are conservatively compared using latest historical and earliest target year.
        anchor=year(g)
        if anchor not in snapshots:
            past=[a for a in history if year(a,'max')<anchor]
            snapshots[anchor]=profile(past,historical_rows,anchor)
        book,style=snapshots[anchor]
        for r in rows_by_game[g['game_id']]:
            bk,sk=keys(g,r); p=softmax(r['base']); x=np.asarray(r['x'],dtype=float)
            extra=[]; coverage['positions']+=1
            if r['ply']<OPEN_PLIES:coverage['opening_positions']+=1
            for i,k in enumerate(bk):
                a,n=book_adjust(book.get(k,{}),r['moves'],p) if k is not None and r['ply']<OPEN_PLIES else (np.zeros(len(p)),0)
                if n>0:coverage[EXTRA[i]]+=1
                extra.append(a)
            st=style.get(sk,(0.0,np.zeros(7),np.zeros(7)))
            if st[0]>0:coverage['style_profile_positions']+=1
            adj=style_adjust(st,x[:,STYLE_COLS]); full=np.column_stack((x,*extra,adj))
            require(full.shape==(len(p),len(NAMES)) and np.isfinite(full).all(),'Feature shape/value mismatch')
            out.append({**r,'x':full.tolist()})
    return out,dict(coverage)

def verified_cache(name,games,cfg):
    path=v1.OUT/(name+'_features.jsonl')
    meta=json.loads(path.with_suffix('.meta.json').read_text(encoding='utf-8'))
    require(meta=={**cfg,'game_ids':[g['game_id'] for g in games]},'Cache metadata mismatch: '+name)
    rows=v1.load(path); by=defaultdict(list); gs={g['game_id']:g for g in games}
    for r in rows:
        g=gs[r['game_id']]; ply=r['ply']; moves=r['moves']; label=r['label']
        require(0<=ply<len(g['moves_uci']) and moves[label]==g['moves_uci'][ply],'Cache label mismatch')
        require(len(moves)==len(set(moves)) and len(moves)==len(r['base'])==len(r['x']),'Cache size mismatch')
        require(len(r['x'][0])==len(v1.NAMES),'Cache feature schema mismatch')
        by[r['game_id']].append(r)
    for g in games:
        expected=[i for i in range(len(g['moves_uci'])) if g[('white' if i%2==0 else 'black')+'_id'] in v1.TARGETS]
        require([r['ply'] for r in by[g['game_id']]]==expected,'Cache missing/duplicated plies')
    return rows,by

def fit(rows,games,indices,weighted,l2):
    x,b,starts,lens,labels,w=v1.pack(rows); ys={g['game_id']:year(g,'max') for g in games}; anchor=max(ys.values())
    if weighted:
        w=w*np.array([decay(ys[r['game_id']],anchor) for r in rows]);w/=w.sum()
    data=(x[:,indices],b,starts,lens,labels,w)
    result=minimize(v1.objective,np.zeros(len(indices)),args=(data,l2),jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-10})
    require(result.success,str(result.message));theta=np.zeros(x.shape[1]);theta[indices]=result.x
    return theta,int(result.nit)

def write(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)

def self_test():
    p=np.array([.6,.4]); z,n=book_adjust({},['a','b'],p);require(n==0 and np.all(z==0),'Empty book')
    z,n=book_adjust({'b':3},['a','b'],p);require(n==3 and z[1]>0>z[0],'Book direction')
    x=np.eye(7); require(np.allclose(style_adjust((0,np.zeros(7),np.zeros(7)),x),0),'Empty style')
    require(decay(2023,2025)==.5,'Recency')
    def g(gid,y):return {'game_id':gid,'white_id':'gukesh','black_id':'sindarov','moves_uci':['a'],'date_min_source_reported':str(y)+'-01-01','date_max_source_reported':str(y)+'-01-01'}
    def r(gid,label):return {'game_id':gid,'ply':0,'player':'gukesh','moves':['a','b'],'label':label,'base':np.log(p).tolist(),'x':np.zeros((2,len(v1.NAMES))).tolist()}
    old=g('old',2024);now=g('now',2025);same=g('same',2025); rr={k:[r(k,0)] for k in ['old','now','same']}
    out,c=augment([now],rr,[old,now,same],rr); require(c[EXTRA[0]]==1,'Opening coverage')
    rr['now'][0]['label']=1;rr['same'][0]['label']=1
    out2,_=augment([now],rr,[old,now,same],rr); require(out[0]['x']==out2[0]['x'],'Same-year/current label leakage')
    print('V2 self-tests passed: opening, style, recency, same-year exclusion',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');args=ap.parse_args();self_test()
    if args.self_test:return
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    wf=v1.OUT/'weights.json';w=json.loads(wf.read_text(encoding='utf-8'));cfg=w['config'];theta=np.asarray(w['theta']);require(w['features']==v1.NAMES,'V1 schema mismatch')
    require(v1.digest(Path(v1.__file__))==cfg['script_sha256'],'V1 script changed')
    for name,sha in cfg['input_sha256'].items():require(v1.digest(v1.ROOT/name)==sha,'Input changed: '+name)
    h,r,_=v1.select();hist,hby=verified_cache('historical',h,cfg);recent,rby=verified_cache('recent',r,cfg)
    print(f'Reusing {len(hist)} historical and {len(recent)} recent cached positions. WCC labels not scored or fitted.',flush=True)
    ht,hcov=augment(h,hby,h,hby);rt,rcov=augment(r,rby,h,hby)
    print('Historical profile coverage:',hcov,'Recent profile coverage:',rcov,flush=True)
    l2=.03; orig=list(range(len(v1.NAMES)));full=list(range(len(NAMES)))
    control,it1=fit(ht,h,orig,True,l2);print('Recency-only control fitted',flush=True)
    v2,it2=fit(ht,h,full,True,l2);print('V2 fitted',flush=True)
    v1pad=np.r_[theta,np.zeros(len(EXTRA))]
    def compare(rows):
        return {'stockfish':v1.metrics(rows,stockfish=True),'dsc':v1.metrics(rows),'frozen_v1':v1.metrics(rows,v1pad),'recency_only_control':v1.metrics(rows,control),'v2':v1.metrics(rows,v2)}
    def slices(rows):return {k:compare(a) for k,a in [('all',rows),('gukesh',[x for x in rows if x['player']=='gukesh']),('sindarov',[x for x in rows if x['player']=='sindarov']),('first_12_full_moves',[x for x in rows if x['ply']<24]),('after_12_full_moves',[x for x in rows if x['ply']>=24])]}
    config={'v1_weights_sha256':v1.digest(wf),'script_sha256':v1.digest(Path(__file__)),'v1_config':cfg,'features':NAMES,'opening_plies':OPEN_PLIES,'book_strength':BOOK_STRENGTH,'style_strength':STYLE_STRENGTH,'recency_half_life_years':HALF_LIFE_YEARS,'l2':l2,'profile_cutoff':'strictly earlier source-reported calendar years; historical games only','historical_cache_sha256':v1.digest(v1.OUT/'historical_features.jsonl'),'recent_cache_sha256':v1.digest(v1.OUT/'recent_features.jsonl')}
    report={'config':config,'historical_games':len(h),'recent_games':len(r),'coverage':{'historical':hcov,'recent':rcov},'iterations':{'recency_only':it1,'v2':it2},'historical_in_sample':slices(ht),'recent_development':slices(rt),'weights':dict(zip(NAMES,v2.tolist())),'wall_seconds':round(time.perf_counter()-start,2),'warnings':['Recent validation is now a development benchmark, not an untouched final test. V2 design followed V1 retrospective analysis.','Source date uncertainty and pretrained corpus overlap remain; coarse year weighting only.','Opening book uses exact observed UCI prefix, not transpositions; head-to-head history may be sparse.','Profiles use only earlier historical calendar years, so recent 2025 games cannot access 2025 profile data. No online adaptation, match pressure, or calibrated WDL yet.','No championship game scored or fitted here; V1 championship report remains frozen.']}
    write(OUT/'weights.json',{'config':config,'features':NAMES,'theta':v2.tolist(),'recency_control_theta':control.tolist()});write(OUT/'training_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('config','historical_in_sample','weights')},indent=2));print('Output:',OUT)

if __name__=='__main__':main()
