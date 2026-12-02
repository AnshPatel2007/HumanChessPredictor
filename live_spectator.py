"""Read-only spectator prediction runner. Default is a simulated feed replay.
No submission of moves, no account token, no online play integration.
"""
from __future__ import annotations
import argparse, hashlib, io, json, math, re, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import adaptive_predictor as a
import train_personalizer_v1 as v1

ROUND7='OZYNuhhF'
ROUND7_URL='https://lichess.org/broadcast/fide-world-chess-championship-2026/game-7/OZYNuhhF'
OUT=Path('data/models/live_spectator')
RESULTS={'1-0','0-1','1/2-1/2'}

def transition(old,new,pending):
    """Pure prefix check and eligibility; never score a move already in the snapshot."""
    if len(new)<len(old) or new[:len(old)]!=old:
        raise RuntimeError('Feed rewound or corrected moves; stop this run rather than silently rescore.')
    return [(i, pending==i) for i in range(len(old),len(new))]

def self_test():
    assert transition([],['a','b'],None)==[(0,False),(1,False)]
    assert transition(['a'],['a','b','c'],1)==[(1,True),(2,False)]
    assert transition(['a'],['a'],1)==[]
    for new in [[],['z'],['a','z']]:
        try: transition(['a','b'],new,2)
        except RuntimeError: pass
        else: raise AssertionError('Correction detection')
    a.self_test(); print('Feed sequencing self-tests passed',flush=True)

def snapshot(raw,round_number):
    import chess, chess.pgn
    from collect_lichess import identify
    from test_human_model import rating
    stream=io.StringIO(raw.decode('utf-8-sig')); matches=[]
    while (g:=chess.pgn.read_game(stream)) is not None:
        h=g.headers
        ids=[identify(h.get(s),h.get(s+'FideId')) for s in ('White','Black')]
        if set(x[0] for x in ids)!=v1.TARGETS:continue
        if any(x[1]!='fide_id' for x in ids): raise RuntimeError('Target FIDE ID not confirmed')
        if str(h.get('Round','')).split('.')[0]!=str(round_number):raise RuntimeError('Unexpected game round')
        if g.errors or g.board().fen()!=chess.Board().fen() or not g.board().is_valid() or h.get('Variant','Standard').lower()!='standard':raise RuntimeError('Invalid or nonstandard PGN')
        nodes=list(g.mainline()); clocks=[n.clock() for n in nodes]
        if any(c is not None and (not math.isfinite(c) or c<0) for c in clocks):raise RuntimeError('Invalid clock')
        ratings={k:v for k,v in [('white_elo',rating(h.get('WhiteElo'))),('black_elo',rating(h.get('BlackElo')))] if v is not None}
        matches.append({'white':ids[0][0],'black':ids[1][0],'ratings':ratings,'moves':[n.move.uci() for n in nodes],'clocks':clocks,'result':h.get('Result','*')})
    if len(matches)>1:raise RuntimeError('Multiple matching boards')
    return matches[0] if matches else None

def fetch(session,round_id):
    url=f'https://lichess.org/api/broadcast/round/{round_id}.pgn'
    while True:
        try:
            r=session.get(url,params={'clocks':'true','comments':'true'},timeout=(10,30))
        except (OSError, __import__('requests').exceptions.RequestException) as e:
            print('Connection problem:',e,flush=True);time.sleep(30);continue
        if r.status_code==429:
            retry=r.headers.get('Retry-After','60');time.sleep(max(60,int(retry) if retry.isdigit() else 60));continue
        if r.status_code>=500:
            print('Server error:',r.status_code,flush=True);time.sleep(30);continue
        r.raise_for_status();return r.content

class Runner:
    def __init__(self,journal,index,model,engine,theta,nodes,simulated):
        import chess
        self.b=chess.Board();self.j=journal;self.index=index;self.model=model;self.engine=engine;self.theta=theta;self.nodes=nodes;self.simulated=simulated
        self.gate=a.OpeningGate();self.adapter=a.Adapter();self.moves=[];self.clocks={True:None,False:None};self.pending=None;self.identity=None;self.rows=[];self.skipped=0
    def consume(self,s):
        import chess
        identity=(s['white'],s['black'],s['ratings'])
        if self.identity is None:self.identity=identity;self.j.append({'type':'game_start','white':s['white'],'black':s['black'],'ratings':s['ratings']})
        elif identity!=self.identity:raise RuntimeError('Feed identity or ratings changed; stop and inspect')
        new=s['moves']; delta=transition(self.moves,new,None if self.pending is None else self.pending['ply'])
        for i,eligible in delta:
            move=chess.Move.from_uci(new[i]);player=s['white' if self.b.turn else 'black'];san=self.b.san(move)
            if eligible:
                p=self.pending; label=p['keys'].index(new[i]);row={'type':'reveal','ply':i,'player':player,'active':p['active'],'actual_uci':new[i],'actual_san':san,'v1':a.grade(p['v1'],label),'dsc':a.grade(p['dsc'],label),'adaptive':a.grade(p['adaptive'],label)}
                self.adapter.reveal(player,p['v1'],p['dsc'],label);self.rows.append(row);self.j.append({**row,'updated_v1_weight':self.adapter.weight(player),'post_move_clock_seconds':s['clocks'][i]});self.pending=None
                print(f"Observed {san}: V1 rank {row['v1']['rank']}, adaptive rank {row['adaptive']['rank']}, reward {row['adaptive']['reward']:.3f} ({'active' if row['active'] else 'shadow'})",flush=True)
            else:
                self.gate.observe(i,self.index[a.position_key(self.b)]);self.skipped+=1
                self.j.append({'type':'skipped_already_received','ply':i,'actual_uci':new[i],'player':player});print('Not scored (already received):',san,flush=True)
            self.b.push(move);self.moves.append(new[i])
        # Reconstruct latest per-side post-move clock snapshots, including corrected clock tags.
        self.clocks={True:None,False:None}
        for i,c in enumerate(s['clocks']):self.clocks[i%2==0]=c
        if s['result'] in RESULTS or self.b.is_game_over():
            if self.pending:self.j.append({'type':'unresolved_prediction','ply':self.pending['ply']});self.pending=None
            return True
        if self.pending is not None:return False
        ply=len(self.moves);player=s['white' if self.b.turn else 'black'];support=self.index[a.position_key(self.b)];active=self.gate.observe(ply,support)
        legal,p1,p0,infos=a.prediction(self.b,player,self.clocks[self.b.turn],s['ratings'],self.model,self.engine,self.theta,self.nodes);pa=self.adapter.predict(player,p1,p0)
        for p in (p1,p0,pa):a.require(np.isfinite(p).all() and (p>=0).all() and np.isclose(p.sum(),1),'Invalid probabilities')
        keys=[m.uci() for m in legal];order=a.ranking(pa);cs=[{'uci':keys[i],'san':self.b.san(legal[i]),'v1':float(p1[i]),'dsc':float(p0[i]),'adaptive':float(pa[i])} for i in order]
        self.j.append({'type':'prediction','ply':ply,'player':player,'fen':self.b.fen(),'active':active,'historical_position_support':support,'last_own_clock_seconds':self.clocks[self.b.turn],'v1_weight':self.adapter.weight(player),'candidates':cs,'stockfish_top5':infos})
        self.pending={'ply':ply,'active':active,'keys':keys,'v1':p1,'dsc':p0,'adaptive':pa}
        print(f"Move {self.b.fullmove_number} {player} | {'PREDICTING' if active else 'OBSERVING OPENING'} | support {support}",flush=True)
        if active:
            for c in sorted(cs,key=lambda c:-c['v1'])[:5]:print(f"  {c['san']:8} V1 {c['v1']:.2%} | adaptive {c['adaptive']:.2%}",flush=True)
        return False
    def report(self):
        return {'mode':'simulated_feed' if self.simulated else 'public_feed_polling','moves_received':len(self.moves),'skipped_already_received':self.skipped,'scored_predictions':len(self.rows),'opening_gate_ply':self.gate.started_at,'all_scored':a.metrics(self.rows),'active_only':a.metrics([r for r in self.rows if r['active']]),'warnings':['V1 is the primary displayed model; adaptive mixture is a challenger.','Local prediction commit precedes later received snapshot, not necessarily actual over-the-board move or first public availability.','Polling can miss moves; already received moves are never scored retroactively.','Clock snapshots are not live countdown. No match pressure or calibrated WDL.','No resume; new run does not score previously received moves. Spectator use only.']}

def main():
    ap=argparse.ArgumentParser(description=__doc__);mode=ap.add_mutually_exclusive_group();mode.add_argument('--live',action='store_true');mode.add_argument('--check-feed',action='store_true');mode.add_argument('--self-test',action='store_true');ap.add_argument('--round-id',default=ROUND7);ap.add_argument('--round',type=int,default=7);ap.add_argument('--poll',type=int,default=15);ap.add_argument('--engine');args=ap.parse_args();self_test()
    if args.self_test:return
    if not re.fullmatch('[A-Za-z0-9]{8}',args.round_id) or args.poll<15:ap.error('Require a valid round ID and poll interval >=15 seconds')
    import requests
    session=requests.Session();session.headers['User-Agent']='ChessPredictorResearch/0.2 (spectator read-only)'
    if args.check_feed:
        raw=fetch(session,args.round_id);s=snapshot(raw,args.round);print(json.dumps({'bytes':len(raw),'matching_board':s is not None,'players':None if s is None else [s['white'],s['black']],'plies':None if s is None else len(s['moves']),'result':None if s is None else s['result']},indent=2));return
    import chess.engine,torch
    from chessds_dsc import DSC
    from test_stockfish import locate
    from backtest_personalizer_v1 import holdout_rows
    from test_human_model import rating
    wf=v1.OUT/'weights.json';w=json.loads(wf.read_text());cfg=w['config'];theta=np.asarray(w['theta'])
    a.require(v1.digest(wf)=='b2a61973a2d06ef8840e7a6b31cc9f3161af046134f726b98236942a5e1f294e','Frozen weights changed')
    a.require(v1.digest(Path(a.__file__))=='0e7534f4499b53345a802894012b24fd4f78ee9d23e64bcd11d47dc321a0b100','Adaptive runner changed')
    a.require(v1.digest(Path(v1.__file__))==cfg['script_sha256'] and w['features']==v1.NAMES,'Training code changed')
    for name,sha in cfg['helper_sha256'].items():a.require(v1.digest(Path(name))==sha,'Helper changed')
    for name,sha in cfg['input_sha256'].items():a.require(v1.digest(v1.ROOT/name)==sha,'Dataset changed')
    path=locate(args.engine);a.require(v1.digest(path)==cfg['stockfish_sha256'],'Engine changed');mp=Path.home()/'.cache/chessds-dsc/dsc-150m/dsc-150m-v1.safetensors';a.require(v1.digest(mp)==cfg['dsc_weights_sha256'],'DSC changed');a.require(torch.cuda.is_available() and torch.__version__==cfg['torch_version'],'CUDA or torch mismatch')
    hist,_,_=v1.select();index=a.opening_index(hist);model=DSC.load('dsc-150m',device='cuda')
    run=OUT/(('live_' if args.live else 'simulation_')+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));run.mkdir(parents=True);j=a.Journal(run/'events.jsonl');runner=None;status='interrupted'
    j.append({'type':'config','mode':'live' if args.live else 'simulation','round':args.round if args.live else 1,'round_id':args.round_id if args.live else None,'poll_seconds':args.poll,'primary':'v1','weights_sha256':v1.digest(wf),'script_sha256':v1.digest(Path(__file__)),'nodes':cfg['nodes']});print('Output:',run,flush=True)
    try:
        with chess.engine.SimpleEngine.popen_uci(str(path),timeout=60) as engine:
            engine.configure({k:v for k,v in {'Threads':4,'Hash':256,'UCI_ShowWDL':True}.items() if k in engine.options});engine.ping();runner=Runner(j,index,model,engine,theta,cfg['nodes'],not args.live)
            if args.live:
                i=0
                while True:
                    raw=fetch(session,args.round_id);i+=1;received=a.now();name=f'snapshot_{i:06}.pgn';(run/name).write_bytes(raw);j.append({'type':'snapshot','received_utc':received,'file':name,'sha256':hashlib.sha256(raw).hexdigest()});s=snapshot(raw,args.round)
                    if s is None:print('Waiting for confirmed board',flush=True)
                    elif runner.consume(s):status='finished';break
                    time.sleep(args.poll)
            else:
                g=holdout_rows()[0];moves=g['moves_uci'];clocks=g['post_move_clock_seconds'];ratings={k:v for k,v in [('white_elo',rating(g.get('white_elo'))),('black_elo',rating(g.get('black_elo')))] if v is not None}
                # Deliberately include a multi-move update and duplicate snapshot.
                sizes=[0,1,3,3]+list(range(4,len(moves)+1))
                for n in sizes:
                    s={'white':g['white_id'],'black':g['black_id'],'ratings':ratings,'moves':moves[:n],'clocks':clocks[:n],'result':g['result'] if n==len(moves) else '*'};j.append({'type':'simulated_snapshot','plies':n});runner.consume(s)
                a.require(len(runner.moves)==len(moves) and runner.skipped==1 and len(runner.rows)==len(moves)-1,'Simulation accounting failed');status='finished'
    except KeyboardInterrupt: print('Stopped by user',flush=True)
    finally:
        j.close()
        if runner is not None:
            report={**runner.report(),'status':status};(run/'live_report.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2),flush=True)
        print('Output:',run,flush=True)
if __name__=='__main__':main()
