"""Experimental positional residual on expanded equal model. Run from project root.
No new engine search, GPU inference, or network access; frozen caches are reused.
"""
from pathlib import Path
from collections import defaultdict
import argparse, json, math, time
import numpy as np
from scipy.optimize import minimize, check_grad
import train_personalizer_v1 as v1
import train_expanded_personalizer as ex
from train_personalizer_v2 import verified_cache

OUT=Path('data/models/personalizer_positional_v1')
EXP_HASH='77f01ebc5bec4ea197addb0aa077e1f17c47b70b24fdd75f312a92aeeba8c37f'
CORE=['retreat','advance','centralization_delta','capture_last_moved_piece','pawn_double','passed_pawn_after','isolated_pawn_after','piece_was_attacked','piece_attacked_after','piece_defended_after','undefended_attacked_piece_value','enemy_nonpawn_targets','enemy_undefended_targets','piece_attack_count_delta','enemy_king_zone_attacks','own_king_zone_enemy_attack_delta','queen_captures_queen','rook_open_file','pawn_king_shield_move','promotion','check','capture']
CONTEXT=['retreat','capture_last_moved_piece','piece_attacked_after','undefended_attacked_piece_value','enemy_nonpawn_targets','queen_captures_queen','check','capture']
NAMES=CORE+['sindarov_x_'+s for s in CORE]+[prefix+'_x_'+s for prefix in ('low_material','opponent_rating_edge','policy_entropy') for s in CONTEXT]
L2=.03

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def rating_edge(own,opp):
    try:
        a,b=float(own),float(opp)
        if not (1000<=a<=3000 and 1000<=b<=3000):return 0.
        return float(np.clip((b-a)/400,-1,1))
    except (ValueError,TypeError):return 0.

def entropy(base):
    p=np.exp(base);p/=p.sum()
    return float(-np.dot(p,np.log(np.maximum(p,1e-300)))/math.log(len(p))) if len(p)>1 else 0.

def interactions(core,player,low,edge,ent):
    c=np.asarray(core,dtype=float);sub=c[[CORE.index(s) for s in CONTEXT]]
    return np.concatenate((c,c*(player=='sindarov'),sub*low,sub*edge,sub*ent))

def position_features(board,m,player,edge,ent):
    import chess
    color=board.turn;enemy=not color;src,dst=m.from_square,m.to_square
    piece=board.piece_type_at(src);cap=board.is_capture(m);check=board.gives_check(m)
    victim=chess.PAWN if board.is_en_passant(m) else board.piece_type_at(dst)
    values={None:0,1:1,2:3,3:3,4:5,5:9,6:0}
    advance=(chess.square_rank(dst)-chess.square_rank(src))*(1 if color else -1)
    def center(s):return (7-abs(2*chess.square_file(s)-7)-abs(2*chess.square_rank(s)-7))/6
    def zone(k):return (chess.BB_KING_ATTACKS[k]|chess.BB_SQUARES[k]) if k is not None else 0
    def pressure(c,z):return sum((board.attacks_mask(s)&z).bit_count() for s in chess.scan_forward(board.occupied_co[c]))/24
    ownzone=zone(board.king(color));before=pressure(enemy,ownzone)
    was_attacked=board.is_attacked_by(enemy,src);old_attacks=board.attacks_mask(src).bit_count()
    recapture=bool(cap and board.move_stack and dst==board.peek().to_square)
    low=1-sum(len(board.pieces(p,c))*values[p] for c in (True,False) for p in (1,2,3,4,5))/78
    low=float(np.clip(low,0,1));king=board.king(color)
    shield=bool(piece==chess.PAWN and king is not None and abs(chess.square_file(src)-chess.square_file(king))<=1 and abs(chess.square_rank(src)-chess.square_rank(king))<=2)
    board.push(m)
    try:
        newpiece=board.piece_type_at(dst);attacks=board.attacks_mask(dst)
        attacked=board.is_attacked_by(enemy,dst);defended=board.is_attacked_by(color,dst)
        targets=attacks&board.occupied_co[enemy]&~board.pawns&~board.kings
        undef=sum(not board.is_attacked_by(enemy,s) for s in chess.scan_forward(targets))
        f=chess.square_file(dst);r=chess.square_rank(dst);files=[i for i in (f-1,f,f+1) if 0<=i<8]
        adjacent=0;span=0
        for i in files:
            span|=chess.BB_FILES[i]
            if i!=f:adjacent|=chess.BB_FILES[i]
        ownp=board.pawns&board.occupied_co[color];op=board.pawns&board.occupied_co[enemy]
        ahead=0
        for rr in (range(r+1,8) if color else range(r)):
            ahead|=chess.BB_RANKS[rr]
        passed=piece==chess.PAWN and newpiece==chess.PAWN and not (op&span&ahead)
        isolated=piece==chess.PAWN and newpiece==chess.PAWN and not (ownp&adjacent)
        core=[max(-advance,0)/7,max(advance,0)/7,center(dst)-center(src),recapture,piece==chess.PAWN and advance==2,passed,isolated,was_attacked,attacked,defended,values[newpiece]/9 if attacked and not defended else 0,targets.bit_count()/8,undef/8,(attacks.bit_count()-old_attacks)/27,(attacks&zone(board.king(enemy))).bit_count()/9,pressure(enemy,zone(board.king(color)))-before,piece==chess.QUEEN and victim==chess.QUEEN,piece==chess.ROOK and not (board.pawns&chess.BB_FILES[f]),shield,bool(m.promotion),check,cap]
        return interactions(core,player,low,edge,ent)
    finally:board.pop()

def augment(games,by,theta):
    import chess
    out=[]
    for i,g in enumerate(games,1):
        board=chess.Board();rs={r['ply']:r for r in by[g['game_id']]}
        for ply,u in enumerate(g['moves_uci']):
            m=chess.Move.from_uci(u);require(m in board.legal_moves,'Illegal source move')
            if ply in rs:
                r=rs[ply];side='white' if board.turn else 'black';other='black' if board.turn else 'white'
                require(r['player']==g[side+'_id'],'Player mismatch')
                legal=sorted(board.legal_moves,key=lambda z:z.uci());require([z.uci() for z in legal]==r['moves'],'Cached legal moves mismatch')
                require(r['moves'][r['label']]==u,'Cached label mismatch')
                base=np.asarray(r['base'],dtype=float);x=np.asarray(r['x'],dtype=float);ent=entropy(base);edge=rating_edge(g.get(side+'_elo'),g.get(other+'_elo'))
                z=base+x@theta;z-=np.logaddexp.reduce(z)
                before=board.fen();n=len(board.move_stack)
                f=np.asarray([position_features(board,l,r['player'],edge,ent) for l in legal],dtype=np.float32)
                require(board.fen()==before and len(board.move_stack)==n and f.shape==(len(legal),len(NAMES)) and np.isfinite(f).all(),'Feature integrity')
                out.append({'game_id':r['game_id'],'player':r['player'],'ply':ply,'moves':r['moves'],'label':r['label'],'base':z,'x':f})
            board.push(m)
        if i%20==0 or i==len(games):print(f'Positional features: {i}/{len(games)} games, {len(out)} positions',flush=True)
    return out

def fit(rows):
    data=v1.pack(rows);res=minimize(v1.objective,np.zeros(len(NAMES)),args=(data,L2),jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-10})
    require(res.success,str(res.message));return res.x,int(res.nit)

def self_test():
    require(len(set(NAMES))==len(NAMES),'Duplicate feature names')
    c=np.ones(len(CORE));x=interactions(c,'gukesh',.5,-.5,.8);y=interactions(c,'sindarov',.5,-.5,.8)
    require(len(x)==len(NAMES) and np.all(x[len(CORE):2*len(CORE)]==0) and np.all(y[len(CORE):2*len(CORE)]==1),'Player interaction')
    require(rating_edge(2600,2800)==.5 and rating_edge(None,2800)==0 and abs(entropy(np.log([.5,.5]))-1)<1e-9,'Context arithmetic')
    rows=[{'game_id':'a','moves':['a','b'],'base':np.log([.5,.5]),'x':np.vstack([x,y]),'label':1}]
    data=v1.pack(rows);t=np.zeros(len(NAMES));err=check_grad(lambda z:v1.objective(z,data,L2)[0],lambda z:v1.objective(z,data,L2)[1],t);require(err<1e-5,'Gradient')
    fit(rows);print('Positional interaction, entropy, gradient and optimizer tests passed',flush=True)

def chess_test():
    import chess
    b=chess.Board();f=b.fen();x=position_features(b,chess.Move.from_uci('e2e4'),'gukesh',0,0)
    require(b.fen()==f and not b.move_stack and x[CORE.index('pawn_double')]==1 and x[CORE.index('capture')]==0,'Pawn and board restoration')
    for u in ('e2e4','d7d5'):b.push_uci(u)
    x=position_features(b,chess.Move.from_uci('e4d5'),'gukesh',0,0)
    require(x[CORE.index('capture_last_moved_piece')]==1 and x[CORE.index('capture')]==1,'Capture response')
    b=chess.Board('4k3/P7/8/8/8/8/8/4K3 w - - 0 1');x=position_features(b,chess.Move.from_uci('a7a8q'),'sindarov',0,0)
    require(x[CORE.index('promotion')]==1 and x[CORE.index('passed_pawn_after')]==0,'Promotion')
    b=chess.Board('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1');f=b.fen();position_features(b,chess.Move.from_uci('e1g1'),'gukesh',0,0);require(b.fen()==f,'Castling restoration')
    print('Chess candidate feature self-tests passed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');args=ap.parse_args();self_test();chess_test()
    if args.self_test:return
    start=time.perf_counter();ep=ex.OUT/'weights.json';fp=v1.OUT/'weights.json';require(v1.digest(ep)==EXP_HASH and v1.digest(fp)==ex.FROZEN_WEIGHT,'Weight hash mismatch')
    w=json.loads(ep.read_text());f=json.loads(fp.read_text());cfg=f['config'];require(w['features']==v1.NAMES and w['config']['v1_config']==cfg,'Weight schema mismatch')
    require(v1.digest(Path(v1.__file__))==cfg['script_sha256'] and v1.digest(Path(ex.__file__))==w['config']['script_sha256'],'Training helper changed')
    for n,h in cfg['input_sha256'].items():require(v1.digest(v1.ROOT/n)==h,'Original dataset changed: '+n)
    for n,h in ex.EXPECTED.items():require(v1.digest(ex.DATA/n)==h,'Expanded dataset changed: '+n)
    for n,h in ex.CACHE_HASH.items():require(v1.digest(v1.OUT/(n+'_features.jsonl'))==h,'Frozen cache changed: '+n)
    old,recent,_=v1.select();hist,excluded=ex.select(v1.load(ex.DATA/'classical_historical.jsonl'),recent,v1.load(ex.DATA/'wcc_holdout.jsonl'),old)
    require(len(hist)==308 and len(recent)==107 and not excluded,'Unexpected selection')
    theta=np.asarray(w['equal_theta']);frozen=np.asarray(f['theta']);orig,by=verified_cache('historical',old,cfg);del orig
    for g in hist:
        if g['game_id'] not in by:
            rows=ex.cached(g,w['config'],ex.OUT/'game_features'/(g['game_id']+'.json'));require(rows is not None,'Missing expanded cache: '+g['game_id']);by[g['game_id']]=rows
    print('Building historical candidate features; no engine calls',flush=True);train=augment(hist,by,theta);del by
    require(len(train)==14345,'Unexpected historical positions');t,it=fit(train);del train
    rr,rb=verified_cache('recent',recent,cfg);print('Building recent candidate features',flush=True);test=augment(recent,rb,theta);del rb
    require(len(test)==len(rr)==5334 and all((a['game_id'],a['ply'],a['label'])==(b['game_id'],b['ply'],b['label']) for a,b in zip(test,rr)),'Evaluation alignment')
    def compare(indices):
        a=[rr[i] for i in indices];b=[test[i] for i in indices]
        return {'frozen_v1':v1.metrics(a,frozen),'expanded_equal':v1.metrics(a,theta),'positional':v1.metrics(b,t)}
    subsets={'all':list(range(len(rr)))}
    for p in sorted(v1.TARGETS):subsets[p]=[i for i,r in enumerate(rr) if r['player']==p]
    for name,lo,hi in [('opening',0,24),('middle_plies',24,60),('later_plies',60,10000)]:subsets[name]=[i for i,r in enumerate(rr) if lo<=r['ply']<hi]
    conf={'expanded_weights_sha256':EXP_HASH,'frozen_weights_sha256':ex.FROZEN_WEIGHT,'expanded_inputs':ex.EXPECTED,'script_sha256':v1.digest(Path(__file__)),'features':NAMES,'l2':L2}
    report={'config':conf,'historical_games':len(hist),'historical_positions':14345,'recent_games':len(recent),'recent_positions':len(test),'iterations':it,'recent_development':{k:compare(ix) for k,ix in subsets.items()},'paired_vs_expanded_equal':ex.paired(test,t,np.zeros(len(NAMES))),'wall_seconds':round(time.perf_counter()-start,2),'warnings':['Candidate features use hypothetical legal moves, not future actual moves or clocks. Attack features are pseudo-attacks, not full tactical evaluation; pawn shield and queen-capture features are proxies.','Player interactions are fitted; opponent context is rating difference only, not learned opponent identity or style.','Recent data is reused development data; no independent WCC evaluation. Expanded source metadata remains provisional.','No frozen weights or live scripts modified.']}
    OUT.mkdir(parents=True,exist_ok=True);ex.write(OUT/'weights.json',{'config':conf,'base_theta':theta.tolist(),'residual_theta':t.tolist()});ex.write(OUT/'training_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='config'},indent=2));print('Output:',OUT)

if __name__=='__main__':main()
