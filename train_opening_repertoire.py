"""Historical transposition-aware opening book challenger; no new engine/GPU work.
Run from the project root. All estimates use historical games only.
"""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, json, math, time
import numpy as np
import train_personalizer_v1 as v1
import train_expanded_personalizer as ex
from train_personalizer_v2 import verified_cache

OUT=Path('data/models/opening_repertoire_v1')
EXP_HASH='77f01ebc5bec4ea197addb0aa077e1f17c47b70b24fdd75f312a92aeeba8c37f'
MAX_PLIES=40
HALF_LIFE=2.0
STRENGTH=12.0
MIN_GAMES=2

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def position_key(b):
    return ' '.join(b.fen(en_passant='legal').split()[:4])

def softmax(z):
    z=np.asarray(z,dtype=float); p=np.exp(z-z.max());return p/p.sum()

def blend(p, moves, entry):
    if not entry or entry['games']<MIN_GAMES:return p.copy(),0.,0
    c=np.array([entry['counts'].get(m,0.) for m in moves],dtype=float)
    n=float(c.sum());require(abs(n-sum(entry['counts'].values()))<1e-7,'Illegal book candidate at matching position')
    return (STRENGTH*p+c)/(STRENGTH+n),n,entry['games']

def add(book,key,u,weight,seen):
    if key in seen:return
    seen.add(key)
    e=book.setdefault(key,{'games':0,'counts':{}});e['games']+=1;e['counts'][u]=e['counts'].get(u,0.)+weight

def keys(player,opponent,b):
    pos=position_key(b)
    return [('*',pos),(player,pos),(player+'|'+opponent,pos) if opponent in v1.TARGETS else None]

def build(games):
    import chess
    book={}
    for g in games:
        weight=2**(-(2025-int(g['date_max_source_reported'][:4]))/HALF_LIFE)
        require(0<weight<=1,'Historical year invalid')
        b=chess.Board();seen=set()
        for u in g['moves_uci'][:MAX_PLIES]:
            m=chess.Move.from_uci(u);require(m in b.legal_moves,'Illegal historical move')
            side='white' if b.turn else 'black';other='black' if b.turn else 'white';p=g[side+'_id'];o=g[other+'_id']
            if p in v1.TARGETS:
                for k in keys(p,o,b):
                    if k is not None:add(book,k,u,weight,seen)
            b.push(m)
    return book

def evaluate(games,by,book,theta,expanded):
    import chess
    out=[]
    for g in games:
        b=chess.Board();rs={r['ply']:r for r in by[g['game_id']]}
        for ply,u in enumerate(g['moves_uci']):
            m=chess.Move.from_uci(u);require(m in b.legal_moves,'Illegal evaluation move')
            if ply in rs:
                r=rs[ply];side='white' if b.turn else 'black';other='black' if b.turn else 'white';p=g[side+'_id'];o=g[other+'_id'];moves=r['moves']
                require(p==r['player'] and moves[r['label']]==u and sorted(z.uci() for z in b.legal_moves)==moves,'Cache alignment')
                base=np.asarray(r['base']);x=np.asarray(r['x']);a=softmax(base+x@theta);e=softmax(base+x@expanded)
                kk=keys(p,o,b);es=[book.get(k) if ply<MAX_PLIES else None for k in kk]
                pooled,npool,cp=blend(a,moves,es[0]);individual,nind,ci=blend(a,moves,es[1]);head,nh,ch=blend(a,moves,es[2]);
                # Back off to player, then pooled, then baseline; never double count observations.
                chosen=head if ch else individual if ci else pooled
                q={'v1':a,'expanded_equal':e,'pooled_book':pooled,'player_book':individual,'hierarchical_book':chosen}
                out.append({'game_id':r['game_id'],'player':p,'ply':ply,'label':r['label'],'moves':moves,'support':{'pooled':cp,'player':ci,'head_to_head':ch},'weighted_support':{'pooled':npool,'player':nind,'head_to_head':nh},'probs':q})
            b.push(m)
    return out

def metric(rows,name):
    return v1.metrics([{'game_id':r['game_id'],'moves':r['moves'],'label':r['label'],'base':np.log(r['probs'][name])} for r in rows])

def paired(rows,name):
    groups=defaultdict(list)
    for r in rows:
        a=r['probs'][name];b=r['probs']['v1'];i=r['label'];groups[r['game_id']].append([int(a.argmax()==i)-int(b.argmax()==i),math.log(a[i])-math.log(b[i])])
    if not groups:return None
    ar=np.array([[len(v),*np.sum(v,axis=0)] for v in groups.values()]);rng=np.random.default_rng(20261202);s=ar[rng.integers(len(ar),size=(4000,len(ar)))].sum(axis=1);d=s[:,1:]/s[:,:1]
    return {k:{'estimate':float(ar[:,j+1].sum()/ar[:,0].sum()),'percentile_95_interval':np.percentile(d[:,j],[2.5,97.5]).tolist()} for j,k in enumerate(('top1_delta','log_loss_reduction'))}

def self_test():
    p=np.array([.8,.2]);book={};seen=set();add(book,('p','pos'),'b',1.,seen);add(book,('p','pos'),'a',1.,seen);require(book[('p','pos')]['games']==1,'Repeated position counted twice')
    q,n,c=blend(p,['a','b'],book[('p','pos')]);require(np.array_equal(q,p) and c==0,'Sparse backoff')
    add(book,('p','pos'),'b',.5,set());q,n,c=blend(p,['a','b'],book[('p','pos')]);require(c==2 and n==1.5 and q[1]>p[1] and np.isclose(q.sum(),1),'Smoothing')
    require(np.array_equal(blend(p,['a','b'],None)[0],p),'Unseen position')
    r={'game_id':'g','label':1,'moves':['a','b'],'probs':{'v1':p,'book':q}};require(paired([r],'book')['log_loss_reduction']['estimate']>0,'Paired loss')
    print('Book counting, shrinkage, backoff and paired scoring tests passed',flush=True)

def chess_test():
    import chess
    a=chess.Board();b=chess.Board()
    for u in ('g1f3','g8f6','g2g3','g7g6'):a.push_uci(u)
    for u in ('g2g3','g7g6','g1f3','g8f6'):b.push_uci(u)
    require(position_key(a)==position_key(b) and a.move_stack!=b.move_stack,'Transposition key')
    require(position_key(chess.Board())!=position_key(a),'Position distinction')
    print('Chess transposition tests passed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');args=ap.parse_args();self_test();chess_test()
    if args.self_test:return
    start=time.perf_counter();fp=v1.OUT/'weights.json';ep=ex.OUT/'weights.json';require(v1.digest(fp)==ex.FROZEN_WEIGHT and v1.digest(ep)==EXP_HASH,'Frozen weight mismatch')
    f=json.loads(fp.read_text());e=json.loads(ep.read_text());cfg=f['config'];require(f['features']==e['features']==v1.NAMES and e['config']['v1_config']==cfg,'Schema mismatch')
    require(v1.digest(Path(v1.__file__))==cfg['script_sha256'] and v1.digest(Path(ex.__file__))==e['config']['script_sha256'],'Helper changed')
    for n,h in cfg['input_sha256'].items():require(v1.digest(v1.ROOT/n)==h,'Original input changed: '+n)
    for n,h in ex.EXPECTED.items():require(v1.digest(ex.DATA/n)==h,'Expanded input changed: '+n)
    for n,h in ex.CACHE_HASH.items():require(v1.digest(v1.OUT/(n+'_features.jsonl'))==h,'Frozen cache changed: '+n)
    old,recent,_=v1.select();hist,excluded=ex.select(v1.load(ex.DATA/'classical_historical.jsonl'),recent,v1.load(ex.DATA/'wcc_holdout.jsonl'),old)
    require(len(hist)==308 and len(recent)==107 and not excluded,'Unexpected selection')
    require(max(g['date_max_source_reported'] for g in hist)<min(g['date_min_source_reported'] for g in recent),'Chronological overlap')
    _,by=verified_cache('recent',recent,cfg);book=build(hist);print(f'Built {len(book)} book entries from {len(hist)} historical games',flush=True)
    rows=evaluate(recent,by,book,np.array(f['theta']),np.array(e['equal_theta']));require(len(rows)==5334,'Unexpected evaluation count')
    names=list(rows[0]['probs']);opening=[r for r in rows if r['ply']<24];supported=[r for r in rows if any(r['support'].values())];player_supported=[r for r in rows if r['support']['player']];
    coverage={k:{'positions':sum(r['support'][k]>0 for r in rows),'opening_positions':sum(r['support'][k]>0 for r in opening)} for k in rows[0]['support']}
    config={'script_sha256':v1.digest(Path(__file__)),'frozen_weights_sha256':v1.digest(fp),'expanded_weights_sha256':v1.digest(ep),'expanded_inputs':ex.EXPECTED,'max_plies':MAX_PLIES,'half_life_years':HALF_LIFE,'anchor_year':2025,'prior_strength':STRENGTH,'minimum_games':MIN_GAMES,'key':'FEN board, turn, castling, legal en passant; no move counters'}
    report={'config':config,'historical_games':len(hist),'recent_games':len(recent),'recent_positions':len(rows),'book_entries':len(book),'coverage':coverage,'recent_development':{k:{n:metric(rs,n) for n in names} for k,rs in [('all',rows),('opening',opening),('supported',supported),('player_supported',player_supported),('gukesh',[r for r in rows if r['player']=='gukesh']),('sindarov',[r for r in rows if r['player']=='sindarov'])]},'paired_vs_v1':{n:paired(rows,n) for n in names if n!='v1'},'wall_seconds':round(time.perf_counter()-start,2),'warnings':['Fixed empirical opening book; no learned neural weights or tuned blend strength. Recent benchmark reused.','Only historical classical games used to construct book. No WCC moves used for predictions or fitting.','Head-to-head keys require both target identities; sparse coverage expected. Other opponents not personalized.','Source chronology remains provisional; no changes to live predictor.']}
    OUT.mkdir(parents=True,exist_ok=True);ex.write(OUT/'opening_book.json',{'config':config,'entries':[{'scope':k[0],'position':k[1],**v} for k,v in sorted(book.items())]});ex.write(OUT/'training_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='config'},indent=2));print('Output:',OUT)

if __name__=='__main__':main()
