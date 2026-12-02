"""First experimental residual move ranker. Run from project root.
Uses historical classical candidates only for fit, recent candidates for one
fixed evaluation. WCC is not scored or fitted. No internet needed.
"""
from __future__ import annotations
import argparse, hashlib, json, math, time
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import minimize

ROOT=Path('data/prepared/v2_review')
OUT=Path('data/models/personalizer_v1')
TARGETS={'gukesh','sindarov'}
NAMES=['log_dsc','sf_top1','sf_top5','sf_recip_rank','sf_gap_if_listed',
       'capture','check','pawn','knight','bishop','rook','queen','castle',
       'promotion','center_destination','capture_value',
       'sindarov_x_log_dsc','sindarov_x_sf_top1','sindarov_x_capture',
       'sindarov_x_check','sindarov_x_pawn','sindarov_x_center',
       'low_clock_x_log_dsc','low_clock_x_sf_top1','low_clock_x_capture',
       'late_phase_x_log_dsc','late_phase_x_sf_top1','early_phase_x_pawn']

def load(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def prefix_collision(a,b):
    # Entire shorter recorded game matches start of longer game, not merely an opening prefix.
    x,y=a['moves_uci'],b['moves_uci']; n=min(len(x),len(y))
    return n>=12 and x[:n]==y[:n]

def select():
    paths=[ROOT/'classical_historical.jsonl',ROOT/'classical_recent_validation.jsonl',ROOT/'wcc_holdout.jsonl']
    hist,recent,hold=map(load,paths)
    for group in (hist,recent):
        assert len({g['game_id'] for g in group})==len(group)
        assert all(g['time_class']=='classical' and g['source'] in {'lichess_archive','lichess_dataset'} for g in group)
    assert all(g['date_max_source_reported']<='2025-11-30' for g in hist)
    assert all('2025-12-01'<=g['date_min_source_reported']<=g['date_max_source_reported']<='2026-10-31' for g in recent)
    # Conservative cross-split complete/prefix checks. Holdout used only for overlap checks.
    badh={g['game_id'] for g in hist if any(prefix_collision(g,h) for h in recent+hold)}
    badr={g['game_id'] for g in recent if any(prefix_collision(g,h) for h in hold)}
    # Drop all but deterministic first copy for same-split prefix matches.
    def clean(gs,bad):
        keep=[]
        for g in sorted(gs,key=lambda g:(-len(g['moves_uci']),g['game_id'])):
            if g['game_id'] in bad or any(prefix_collision(g,h) for h in keep): continue
            keep.append(g)
        return keep
    h,r=clean(hist,badh),clean(recent,badr)
    return h,r,{'historical_removed':len(hist)-len(h),'recent_removed':len(recent)-len(r),'input_sha256':{p.name:digest(p) for p in paths}}

def logbase(p):
    p=np.asarray(p,dtype=np.float64)
    if not np.all(np.isfinite(p)) or np.any(p<0) or not np.isclose(p.sum(),1,atol=1e-4): raise ValueError('Invalid DSC policy')
    p=p/p.sum(); return np.log((1-1e-6)*p+1e-6/len(p))

def features(board,m,lp,sf,player,clock,ply):
    import chess
    item=sf.get(m.uci()); rank, gap=item if item else (0,0)
    piece=board.piece_type_at(m.from_square)
    captured=chess.PAWN if board.is_en_passant(m) else board.piece_type_at(m.to_square)
    value={None:0,1:1,2:3,3:3,4:5,5:9,6:0}[captured]/9
    cap=float(board.is_capture(m)); check=float(board.gives_check(m)); pawn=float(piece==chess.PAWN)
    center=float(m.to_square in (chess.D4,chess.E4,chess.D5,chess.E5))
    s=float(player=='sindarov'); low=float(clock is not None and clock<=300); late=float(ply>=60); early=float(ply<20)
    lp=lp/10; top=float(rank==1)
    return [lp,top,float(rank>0),1/rank if rank else 0,gap,cap,check,pawn,
            float(piece==2),float(piece==3),float(piece==4),float(piece==5),float(board.is_castling(m)),
            float(bool(m.promotion)),center,value,s*lp,s*top,s*cap,s*check,s*pawn,s*center,
            low*lp,low*top,low*cap,late*lp,late*top,early*pawn]

def generate(games,model,engine,nodes):
    import chess, torch
    from test_human_model import probabilities,rating
    from test_stockfish import analyze
    for g in games:
        board=chess.Board(); clocks=g['post_move_clock_seconds']; moves=g['moves_uci']
        assert len(clocks)==len(moves)
        last={True:None,False:None}; rows=[]
        kw={k:v for k,v in [('white_elo',rating(g.get('white_elo'))),('black_elo',rating(g.get('black_elo')))] if v is not None}
        for ply,uci in enumerate(moves):
            player=g['white_id' if board.turn else 'black_id']; m=chess.Move.from_uci(uci)
            if m not in board.legal_moves: raise ValueError('Illegal recorded move: '+g['game_id'])
            if player in TARGETS:
                legal=sorted(board.legal_moves,key=lambda x:x.uci()); keys=[x.uci() for x in legal]
                with torch.inference_mode():
                    pred=model.predict(board,rating_system='fide',time_control='classical',venue='otb',use_history=None,**kw)
                p=probabilities(pred.moves)
                if set(keys)!=set(p): raise ValueError('DSC legal moves mismatch')
                base=logbase([p[k] for k in keys])
                info=analyze(engine,board,nodes,count=5)
                def cp(i):
                    if i['mate_in'] is not None: return 10000 if i['mate_in']>0 else -10000
                    return i['centipawns'] if i['centipawns'] is not None else 0
                best=max(map(cp,info)); sf={i['uci']:(rank,float(np.clip((best-cp(i))/200,0,5))) for rank,i in enumerate(info,1)}
                # Current move and its clock are not used to compute features.
                x=[features(board,l,b,sf,player,last[board.turn],ply) for l,b in zip(legal,base)]
                rows.append({'game_id':g['game_id'],'player':player,'ply':ply,'moves':keys,'base':base.tolist(),'x':x,'label':keys.index(uci),'sf_top':info[0]['uci'],'sf_order':[i['uci'] for i in info]})
            last[board.turn]=clocks[ply]; board.push(m)
        yield g,rows

def cache(path,games,config,model,engine,nodes):
    meta=path.with_suffix('.meta.json'); expected={**config,'game_ids':[g['game_id'] for g in games]}
    if path.exists() and meta.exists() and json.loads(meta.read_text())==expected:
        print('Using verified matching cache',path,flush=True); return load(path)
    # A completed cache is only published after all games succeed.
    temp=path.with_suffix('.tmp'); total=0
    with temp.open('w',encoding='utf-8') as f:
        for i,(g,rows) in enumerate(generate(games,model,engine,nodes),1):
            for r in rows: f.write(json.dumps(r,separators=(',',':'))+'\n')
            total+=len(rows)
            if i%5==0 or i==len(games): print(f'{path.stem}: {i}/{len(games)} games, {total} positions',flush=True)
    temp.replace(path); meta.write_text(json.dumps(expected,indent=2),encoding='utf-8')
    return load(path)

def pack(rows):
    lengths=np.array([len(r['moves']) for r in rows]); starts=np.r_[0,np.cumsum(lengths)[:-1]]
    x=np.concatenate([np.asarray(r['x'],dtype=np.float64) for r in rows]); b=np.concatenate([r['base'] for r in rows])
    labels=starts+np.array([r['label'] for r in rows]); counts=Counter(r['game_id'] for r in rows)
    # Equal total weight per game, avoiding excessive weight for long games.
    w=np.array([1/counts[r['game_id']] for r in rows]); w/=w.sum()
    return x,b,starts,lengths,labels,w

def objective(theta,data,l2=0.03):
    x,b,starts,lens,labels,w=data; z=b+x@theta
    maxima=np.maximum.reduceat(z,starts); exp=np.exp(z-np.repeat(maxima,lens)); den=np.add.reduceat(exp,starts)
    loss=np.dot(w,maxima+np.log(den)-z[labels])+0.5*l2*np.dot(theta,theta)
    grad_z=exp/np.repeat(den,lens)*np.repeat(w,lens); grad_z[labels]-=w
    return float(loss),x.T@grad_z+l2*theta

def metrics(rows,theta=None,stockfish=False):
    result=[]
    for r in rows:
        if stockfish:
            actual=r['moves'][r['label']]; rank=r['sf_order'].index(actual)+1 if actual in r['sf_order'] else None
            result.append((rank,None)); continue
        z=np.array(r['base']);
        if theta is not None: z+=np.asarray(r['x'])@theta
        order=np.argsort(-z,kind='stable'); rank=int(np.where(order==r['label'])[0][0])+1
        lp=float(z[r['label']]-np.max(z)-np.log(np.exp(z-np.max(z)).sum()))
        result.append((rank,lp))
    n=len(result)
    if not n: return {'positions':0}
    out={'positions':n,'games':len({r['game_id'] for r in rows}),**{f'top{k}':sum(a is not None and a<=k for a,b in result)/n for k in (1,3,5)}}
    if not stockfish: out.update(mrr=sum(1/a for a,b in result)/n,log_loss=-sum(b for a,b in result)/n)
    return out

def evaluate(rows,theta):
    return {name:{'stockfish':metrics(r,stockfish=True),'dsc':metrics(r),'personalized':metrics(r,theta)} for name,r in [('all',rows)]+[(p,[r for r in rows if r['player']==p]) for p in sorted(TARGETS)]}

def self_test():
    from scipy.optimize import check_grad
    rows=[{'moves':['a','b'],'base':logbase([.6,.4]).tolist(),'x':[[1.,0.],[0.,1.]],'label':1,'game_id':'1'}, {'moves':['a','b','c'],'base':logbase([.3,.4,.3]).tolist(),'x':[[0.,1.],[1.,1.],[1.,0.]],'label':0,'game_id':'2'}]
    p=pack(rows); err=check_grad(lambda t:objective(t,p)[0],lambda t:objective(t,p)[1],np.array([.2,-.1])); assert err<1e-5,err
    assert minimize(objective,np.zeros(2),args=(p,),jac=True,method='L-BFGS-B').success
    print('Numerical gradient and optimizer self-tests passed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--nodes',type=int,default=50000);ap.add_argument('--engine');args=ap.parse_args()
    self_test()
    if args.self_test:return
    if args.nodes<1000:ap.error('--nodes must be >=1000')
    import chess.engine,torch
    from chessds_dsc import DSC
    from test_stockfish import locate
    h,r,audit=select();OUT.mkdir(parents=True,exist_ok=True)
    if not h or not r:raise SystemExit('Empty split')
    print(f'Historical {len(h)} games; recent {len(r)} games; WCC excluded',flush=True)
    path=locate(args.engine); weights=Path.home()/'.cache/chessds-dsc/dsc-150m/dsc-150m-v1.safetensors'
    cfg={'script_sha256':digest(Path(__file__)),'stockfish_sha256':digest(path),'dsc_weights_sha256':digest(weights),'helper_sha256':{n:digest(Path(n)) for n in ('test_stockfish.py','test_human_model.py')},'torch_version':torch.__version__,'nodes':args.nodes,'features':NAMES,'input_sha256':audit['input_sha256']}
    if not torch.cuda.is_available():raise SystemExit('CUDA unavailable')
    start=time.perf_counter();model=DSC.load('dsc-150m',device='cuda')
    with chess.engine.SimpleEngine.popen_uci(str(path),timeout=60) as engine:
        engine.configure({k:v for k,v in {'Threads':4,'Hash':256,'UCI_ShowWDL':True}.items() if k in engine.options});engine.ping()
        train=cache(OUT/'historical_features.jsonl',h,cfg,model,engine,args.nodes)
        recent=cache(OUT/'recent_features.jsonl',r,cfg,model,engine,args.nodes)
    data=pack(train);fit=minimize(objective,np.zeros(len(NAMES)),args=(data,),jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-10})
    if not fit.success:raise RuntimeError(str(fit.message))
    theta=fit.x
    report={'config':cfg,'overlap_checks':audit,'training_games':len(h),'recent_games':len(r),'l2':0.03,'optimization_iterations':int(fit.nit),'weights':dict(zip(NAMES,theta.tolist())),'historical_in_sample':evaluate(train,theta),'recent_provisional':evaluate(recent,theta),'wall_seconds':round(time.perf_counter()-start,2),'warnings':['Experimental model; provisional source date/format and remaining identity/partial duplicate uncertainty.','Pretrained model overlap not verified. Recent scores not a clean independent benchmark.','Stockfish top-five features are shallow and missing for other legal moves; all legal moves get DSC and board features.','Clock feature is last own observed post-move clock from earlier turn, not exact current clock; no staged time-control correction.','WCC holdout not evaluated or fitted. No model selection using recent validation.','No live match pressure, opening book adaptation, or calibrated outcome model implemented yet.']}
    (OUT/'training_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (OUT/'weights.json').write_text(json.dumps({'features':NAMES,'theta':theta.tolist(),'config':cfg},indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('config','weights')},indent=2));print('Output:',OUT)

if __name__=='__main__':main()
