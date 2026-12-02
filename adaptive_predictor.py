"""Experimental spectator-only adaptive prediction runner. Replay or manual entry.
Run from ChessPredictor root. No network calls; does not modify model weights.
"""
from __future__ import annotations
import argparse, json, math, os, time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import train_personalizer_v1 as v1

OUT=Path('data/models/adaptive_v1')
PRIOR=.75
ETA=.25
RETENTION=.98
MIN_PLY=6
MAX_PLY=24
MIN_SUPPORT=2
MISS_LIMIT=2

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def now(): return datetime.now(timezone.utc).isoformat()
def softmax(z):
    z=np.asarray(z,dtype=float); p=np.exp(z-z.max()); return p/p.sum()
def logit(p): return math.log(p/(1-p))

class Adapter:
    """Per-player online expert weighting, reset at the start of each game."""
    def __init__(self): self.odds={p:logit(PRIOR) for p in v1.TARGETS}
    def weight(self,player): return 1/(1+math.exp(-self.odds[player]))
    def predict(self,player,p1,p0):
        w=self.weight(player); return w*p1+(1-w)*p0
    def reveal(self,player,p1,p0,label):
        delta=math.log(max(float(p1[label]),1e-30))-math.log(max(float(p0[label]),1e-30))
        self.odds[player]=float(np.clip(logit(PRIOR)+RETENTION*(self.odds[player]-logit(PRIOR))+ETA*delta,logit(.10),logit(.95)))

class OpeningGate:
    def __init__(self): self.misses=0; self.active=False; self.started_at=None
    def observe(self,ply,support):
        if self.active:return True
        self.misses=self.misses+1 if support<MIN_SUPPORT else 0
        if ply>=MAX_PLY or (ply>=MIN_PLY and self.misses>=MISS_LIMIT):
            self.active=True; self.started_at=ply
        return self.active

def position_key(board): return ' '.join(board.fen(en_passant='legal').split()[:4])
def opening_index(games):
    import chess
    counts=Counter()
    for g in games:
        b=chess.Board(); seen=set()
        for u in g['moves_uci'][:MAX_PLY]:
            seen.add(position_key(b)); b.push_uci(u)
        seen.add(position_key(b)); counts.update(seen)
    return counts

def prediction(board,player,clock,ratings,model,engine,theta,nodes):
    from test_human_model import probabilities
    from test_stockfish import analyze
    legal=sorted(board.legal_moves,key=lambda m:m.uci()); keys=[m.uci() for m in legal]
    require(bool(keys),'No legal moves')
    pred=model.predict(board,rating_system='fide',time_control='classical',venue='otb',use_history=None,**ratings)
    p=probabilities(pred.moves); require(set(p)==set(keys),'DSC legal move mismatch')
    base=v1.logbase([p[k] for k in keys]); infos=analyze(engine,board,nodes,count=5)
    def cp(i):
        if i['mate_in'] is not None:return 10000 if i['mate_in']>0 else -10000
        return i['centipawns'] if i['centipawns'] is not None else 0
    best=max(map(cp,infos)); sf={i['uci']:(r,float(np.clip((best-cp(i))/200,0,5))) for r,i in enumerate(infos,1)}
    x=np.asarray([v1.features(board,m,b,sf,player,clock,board.ply()) for m,b in zip(legal,base)])
    return legal,softmax(base+x@theta),softmax(base),infos

def ranking(p): return np.argsort(-p,kind='stable')
def grade(p,label):
    rank=int(np.where(ranking(p)==label)[0][0])+1
    return {'rank':rank,'probability':float(p[label]),'reward':1/rank,'log_loss':-math.log(max(float(p[label]),1e-30))}
def metrics(rows):
    if not rows:return {'positions':0}
    return { 'positions':len(rows), **{name:{'top1':sum(r[name]['rank']==1 for r in rows)/len(rows),'top3':sum(r[name]['rank']<=3 for r in rows)/len(rows),'top5':sum(r[name]['rank']<=5 for r in rows)/len(rows),'mrr':sum(r[name]['reward'] for r in rows)/len(rows),'log_loss':sum(r[name]['log_loss'] for r in rows)/len(rows)} for name in ('v1','dsc','adaptive')} }

class Journal:
    def __init__(self,path): self.f=path.open('x',encoding='utf-8')
    def append(self,row):
        self.f.write(json.dumps({'utc':now(),**row},allow_nan=False,separators=(',',':'))+'\n'); self.f.flush(); os.fsync(self.f.fileno())
    def close(self):self.f.close()

def self_test():
    a=Adapter(); p1=np.array([.8,.2]); p0=np.array([.2,.8]); p=a.predict('gukesh',p1,p0)
    require(np.allclose(p,[.65,.35]),'Mixture math')
    before=a.weight('gukesh'); a.reveal('gukesh',p1,p0,0)
    require(a.weight('gukesh')>before and a.weight('sindarov')==PRIOR,'Online update or player isolation')
    a.reveal('gukesh',p1,p0,1);require(a.weight('gukesh')<before+.05,'Negative update')
    require(grade(p,1)['rank']==2,'Ranking')
    g=OpeningGate(); require(not any(g.observe(i,5) for i in range(6)),'Early gate');require(not g.observe(6,0) and g.observe(7,0),'Gate miss rule');require(g.observe(8,100),'Gate must latch')
    g=OpeningGate();require(not any(g.observe(i,20) for i in range(MAX_PLY)) and g.observe(MAX_PLY,20),'Gate max')
    print('Adaptive mixture, ranking and opening gate self-tests passed',flush=True)

def parse_move(board):
    import chess
    while True:
        s=input('Observed move (SAN or UCI, q to end): ').strip()
        if s.lower()=='q':return None
        try:
            try:m=board.parse_san(s)
            except ValueError:m=board.parse_uci(s)
            if m not in board.legal_moves:raise ValueError('Illegal move')
            return m
        except ValueError:print('Invalid or illegal move; try again.')

def parse_clock():
    while True:
        raw=input('Observed post-move clock in seconds (Enter if unknown): ').strip()
        if not raw:return None
        try:
            val=float(raw)
            if not math.isfinite(val) or val<0:raise ValueError()
            return val
        except ValueError:print('Enter a nonnegative number of seconds, or press Enter.')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--manual',action='store_true');ap.add_argument('--white',choices=sorted(v1.TARGETS));ap.add_argument('--white-elo',type=int);ap.add_argument('--black-elo',type=int);ap.add_argument('--engine');args=ap.parse_args();self_test()
    if args.self_test:return
    if args.manual and not args.white:ap.error('--manual requires --white gukesh or --white sindarov')
    import chess, chess.engine, torch
    from chessds_dsc import DSC
    from test_stockfish import locate
    from test_human_model import rating
    from backtest_personalizer_v1 import holdout_rows
    wf=v1.OUT/'weights.json'; w=json.loads(wf.read_text(encoding='utf-8')); cfg=w['config']; theta=np.asarray(w['theta'],dtype=float)
    require(w['features']==cfg['features']==v1.NAMES and theta.shape==(len(v1.NAMES),) and np.isfinite(theta).all(),'V1 weights schema mismatch')
    require(v1.digest(Path(v1.__file__))==cfg['script_sha256'],'V1 training script changed')
    for name,sha in cfg['helper_sha256'].items():require(v1.digest(Path(name))==sha,'Helper changed: '+name)
    for name,sha in cfg['input_sha256'].items():require(v1.digest(v1.ROOT/name)==sha,'Dataset changed: '+name)
    path=locate(args.engine); require(v1.digest(path)==cfg['stockfish_sha256'],'Engine binary changed')
    mp=Path.home()/'.cache/chessds-dsc/dsc-150m/dsc-150m-v1.safetensors';require(v1.digest(mp)==cfg['dsc_weights_sha256'],'DSC weights changed')
    require(torch.__version__==cfg['torch_version'] and torch.cuda.is_available(),'Torch or CUDA mismatch')
    hist,_,_=v1.select(); index=opening_index(hist); print('Opening position index:',len(index),'positions',flush=True)
    model=DSC.load('dsc-150m',device='cuda'); OUT.mkdir(parents=True,exist_ok=True)
    run=OUT/(('manual_' if args.manual else 'replay_')+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));run.mkdir()
    journal=Journal(run/'events.jsonl'); allrows=[]; games_report=[]
    config={'mode':'manual_observation' if args.manual else 'retrospective_development_replay','v1_weights_sha256':v1.digest(wf),'script_sha256':v1.digest(Path(__file__)),'prior_v1':PRIOR,'eta':ETA,'retention':RETENTION,'min_observation_plies':MIN_PLY,'max_observation_plies':MAX_PLY,'opening_support_games':MIN_SUPPORT,'consecutive_low_support':MISS_LIMIT,'opening_index_source':'historical classical training only','adaptation_reset':'each game','nodes':cfg['nodes']}
    journal.append({'type':'config',**config}); print('Journal:',run,flush=True)
    def play(engine,g):
        b=chess.Board(); gate=OpeningGate(); adapter=Adapter(); clocks={True:None,False:None}; rows=[]
        ratings={k:v for k,v in [('white_elo',rating(g.get('white_elo'))),('black_elo',rating(g.get('black_elo')))] if v is not None}
        n=g['wcc_round']; journal.append({'type':'game_start','round':n,'white':g['white_id'],'black':g['black_id'],'ratings':ratings})
        for ply in range(10000 if args.manual else len(g['moves_uci'])):
            if not b.legal_moves.count():break
            player=g['white_id' if b.turn else 'black_id']; support=index[position_key(b)]; active=gate.observe(ply,support)
            legal,p1,p0,infos=prediction(b,player,clocks[b.turn],ratings,model,engine,theta,cfg['nodes']); pa=adapter.predict(player,p1,p0); keys=[m.uci() for m in legal]
            for p in (p1,p0,pa):require(np.isfinite(p).all() and (p>=0).all() and np.isclose(p.sum(),1),'Invalid probability vector')
            order=ranking(pa); weight=adapter.weight(player)
            # All positions are logged, but opening observation predictions are shadow-only.
            candidates=[{'uci':keys[i],'san':b.san(legal[i]),'adaptive':float(pa[i]),'v1':float(p1[i]),'dsc':float(p0[i])} for i in order]
            journal.append({'type':'prediction','round':n,'ply':ply,'player':player,'fen':b.fen(),'active':active,'historical_position_support':support,'last_own_clock_seconds':clocks[b.turn],'last_opponent_clock_seconds':clocks[not b.turn],'v1_weight':weight,'candidates':candidates,'stockfish_top5':infos})
            if args.manual:
                print(f'\nMove {b.fullmove_number} {player}: '+('PREDICTING' if active else 'OBSERVING OPENING')+f' | support {support} games | V1 weight {weight:.1%}')
                if active:
                    for c in candidates[:5]:print(f"  {c['san']:8} {c['adaptive']:.2%}")
                m=parse_move(b)
                if m is None:break
                clock=parse_clock()
            else:
                # Ground truth accessed here, after all predictions have been recorded.
                m=chess.Move.from_uci(g['moves_uci'][ply]);clock=g['post_move_clock_seconds'][ply]
            require(m in b.legal_moves,'Observed illegal move'); label=keys.index(m.uci()); actual=b.san(m)
            row={'round':n,'ply':ply,'player':player,'active':active,'actual_uci':m.uci(),'actual_san':actual,'v1':grade(p1,label),'dsc':grade(p0,label),'adaptive':grade(pa,label)}
            adapter.reveal(player,p1,p0,label); journal.append({'type':'reveal',**row,'post_move_clock_seconds':clock,'updated_v1_weight':adapter.weight(player)}); rows.append(row)
            if args.manual:print(f"Actual {actual} | {'active' if active else 'shadow'} rank {row['adaptive']['rank']} | reward {row['adaptive']['reward']:.3f}")
            clocks[b.turn]=clock;b.push(m)
        journal.append({'type':'game_end','round':n,'moves_observed':len(rows)})
        summary={'round':n,'first_active_ply':gate.started_at,'all_shadow_included':metrics(rows),'active_only':metrics([r for r in rows if r['active']]),'final_v1_weights':{p:adapter.weight(p) for p in sorted(v1.TARGETS)}}
        games_report.append(summary);allrows.extend(rows);print('Game',n, 'positions',len(rows),'opening gate ply',gate.started_at,flush=True)
    try:
        with chess.engine.SimpleEngine.popen_uci(str(path),timeout=60) as engine:
            engine.configure({k:v for k,v in {'Threads':4,'Hash':256,'UCI_ShowWDL':True}.items() if k in engine.options});engine.ping()
            if args.manual:
                play(engine,{'wcc_round':'manual','white_id':args.white,'black_id':next(p for p in v1.TARGETS if p!=args.white),'white_elo':args.white_elo,'black_elo':args.black_elo})
            else:
                for g in holdout_rows():play(engine,g)
                require(len(allrows)==446,'Expected 446 replay moves')
    finally:journal.close()
    report={'config':config,'all_shadow_included':metrics(allrows),'active_only':metrics([r for r in allrows if r['active']]),'opening_shadow_only':metrics([r for r in allrows if not r['active']]),'games':games_report,'warnings':['Replay is developmental; WCC results already inspected. Manual local timestamps do not independently establish public feed timing.','Opening gate is a historical-position support heuristic, not a verified end of theoretical opening preparation.','All expert adaptation uses only revealed moves; adaptation is mixture weighting, not neural-network retraining.','Reciprocal rank is a logged reward; updates use log likelihood.','No match-score conditioning, calibrated WDL, or blunder model yet. Clock observations are stale post-move snapshots.','Stockfish multithreading may vary slightly between runs. No live feed or resume support. Spectator use only.']}
    (run/'adaptive_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k!='games'},indent=2));print('Output:',run)

if __name__=='__main__':main()
