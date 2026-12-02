"""Read-only WCC spectator research. Default: Game 1 simulated feed.
Frozen V1 remains primary. Clock residual, human outcome and match scenarios
are separate challengers/estimates. No moves submitted or weights modified.
"""
from pathlib import Path
from contextlib import ExitStack
from datetime import datetime, timezone
import argparse, hashlib, json, os, sys, time
import numpy as np
import live_spectator as live
import live_spectator_plus as plus
import adaptive_predictor as a
import train_personalizer_v1 as v1
import train_clock_context_v2 as clock
import train_outcome_model as outcome
import analyze_match_pressure as match
import analyze_prediction_risk as risk
from cp4.common.winpower import keep_awake

OUT=Path('data/models/live_spectator_unified')
FEED_OUT = Path('data/v4/live_v3_feed')
USER_AGENT = 'ChessPredictor-research/0.1'
CLOCK_HASH='48a92ea703c13596a1d93f9c3654860dfb0c2825ac1323c8784e22df0cc6ccb2'
OUTCOME_HASH='586d1bb6033df8fed3a33a376bcf2be35b9b24db57c4747e56dbb32e6de6b589'

def load_weights():
    cp=clock.OUT/'weights.json';op=outcome.OUT/'weights.json'
    a.require(v1.digest(cp)==CLOCK_HASH and v1.digest(op)==OUTCOME_HASH,'Context weights changed')
    c=json.loads(cp.read_text());o=json.loads(op.read_text())
    a.require(c['features']==clock.NAMES and len(c['theta'])==len(clock.NAMES),'Clock schema mismatch')
    a.require(o['context_features']==outcome.NAMES and np.asarray(o['context_theta']).shape==(19,3),'Outcome schema mismatch')
    for path,expected in [(clock.__file__,c['config']['script_sha256']),(clock.old.__file__,c['config']['helper_sha256']),(outcome.__file__,o['config']['script_sha256'])]:
        a.require(v1.digest(Path(path))==expected,'Context training script changed: '+path)
    a.require(np.isfinite(c['theta']).all() and np.isfinite(o['context_theta']).all(),'Nonfinite weights')
    return c,o

def clock_policy(board,row,clocks,theta,c):
    legal=sorted(board.legal_moves,key=lambda m:m.uci());keys=[m.uci() for m in legal]
    cs={z['uci']:z for z in row['candidates']};a.require(set(keys)==set(cs),'Clock candidate mismatch')
    base=np.log([cs[k]['dsc'] for k in keys]) # already smoothed by V1; do not smooth twice
    infos=row['stockfish_top5']
    def cp(i):
        return (10000 if i['mate_in']>0 else -10000) if i['mate_in'] is not None else (i['centipawns'] or 0)
    best=max(map(cp,infos));sf={i['uci']:(r,float(np.clip((best-cp(i))/200,0,5))) for r,i in enumerate(infos,1)}
    own,opp=clocks[board.turn],clocks[not board.turn]
    x=np.asarray([v1.features(board,m,b,sf,row['player'],own,board.ply()) for m,b in zip(legal,base)])
    z=base+x@theta
    a.require(np.allclose(a.softmax(z),[cs[k]['v1'] for k in keys],atol=1e-9,rtol=1e-7),'Reconstructed V1 differs from recorded policy')
    ex,details=clock.extra(x,own,opp,row['player'],board.ply(),clock.WCC,base)
    q=a.softmax(z+ex@np.asarray(c['theta']))
    a.require(np.isfinite(q).all() and np.isclose(q.sum(),1),'Invalid clock policy')
    return keys,q,details

def match_scenarios(human,white,state):
    p=np.asarray(human);p=p if white=='gukesh' else p[::-1]
    return {name:(p@match.branches(*state,future)).tolist() for name,future in match.SCENARIOS.items()}

def summarize(rows,key):
    r=[x[key] for x in rows if key in x]
    if not r:return {'positions':0}
    return {'positions':len(r),'top1':float(np.mean([x['rank']==1 for x in r])),'top3':float(np.mean([x['rank']<=3 for x in r])),'top5':float(np.mean([x['rank']<=5 for x in r])),'mrr':float(np.mean([x['reward'] for x in r])),'log_loss':float(np.mean([x['log_loss'] for x in r]))}

class ContextJournal(plus.RiskJournal):
    def __init__(self,journal,runner,evaluate,c,o,state):
        super().__init__(journal,evaluate);self.runner=runner;self.c=c;self.o=o;self.state=state
        self.ctx_pending=None;self.ctx_rows=[];self.errors={'clock':0,'outcome':0,'match':0};self.committed=0;self.unresolved_ctx=0
    def append(self,row):
        super().append(row)
        kind=row['type'];r=self.runner
        if kind=='prediction' and row['active']:
            a.require(self.ctx_pending is None,'Unresolved context prediction')
            f={'type':'context_forecast','ply':row['ply'],'player':row['player'],'fen':row['fen'],'score_before_gukesh_sindarov':[self.state[0]/2,self.state[1]/2],'remaining_including_current':self.state[2]}
            begin=time.perf_counter()
            def attempt(name,fn):
                try:fn()
                except Exception as e:
                    self.errors[name]+=1;f[name+'_error']=str(e);print(f'  {name} extension unavailable: {e}',flush=True)
            def do_clock():
                keys,q,details=clock_policy(r.b,row,r.clocks,r.theta,self.c)
                f['clock_context']=details;cs={z['uci']:z for z in row['candidates']}
                f['clock_candidates']=[{'uci':keys[i],'san':cs[keys[i]]['san'],'probability':float(q[i]),'v1':cs[keys[i]]['v1']} for i in a.ranking(q)]
                if self.pending is not None:
                    losses={z['uci']:z['expected_score_loss'] for z in self.pending['candidates']}
                    f['clock_risk_mass']={name:sum(float(q[i]) for i,k in enumerate(keys) if losses[k]+1e-12>=threshold) for name,threshold in risk.THRESHOLDS.items()}
                print('  Clock context:',json.dumps(details),flush=True)
                print('  Clock challenger:',', '.join(f"{z['san']} {z['probability']:.2%}" for z in f['clock_candidates'][:3]),flush=True)
            def do_outcome():
                ident=r.identity[:2];ratings=r.identity[2]
                q,wd=match.model_wdl(r.get_outcome_engine(),r.b,ident,ratings,r.clocks,self.o)
                f['human_white_draw_black']=q.tolist();f['engine_white_draw_black']=wd.tolist()
                print(f'  Human W/D/L (White): {q[0]:.1%} / {q[1]:.1%} / {q[2]:.1%}',flush=True)
            def do_match():
                if 'human_white_draw_black' in f:
                    f['match_scenarios']=match_scenarios(f['human_white_draw_black'],r.identity[0],self.state)
                    z=f['match_scenarios']['balanced'];print(f'  Balanced scenario: Gukesh title {z[0]+.5*z[1]:.1%}, Sindarov title {z[2]+.5*z[1]:.1%} (assumptions)',flush=True)
                if self.pending is not None:f['match_policy_sensitivity']=match.candidate_sensitivity(self.pending,self.state)
            attempt('clock',do_clock);attempt('outcome',do_outcome);attempt('match',do_match)
            f['analysis_seconds']=time.perf_counter()-begin;self.journal.append(f);self.ctx_pending=f;self.committed+=1
        elif kind=='reveal' and self.ctx_pending is not None:
            p=self.ctx_pending;a.require(p['ply']==row['ply'] and p['player']==row['player'],'Context reveal mismatch')
            z={'type':'context_reveal','ply':row['ply'],'player':row['player'],'actual_uci':row['actual_uci'],'v1':row['v1']}
            if 'clock_candidates' in p:
                cs=p['clock_candidates'];idx=next(i for i,c in enumerate(cs) if c['uci']==row['actual_uci']);z['clock']=a.grade(np.asarray([c['probability'] for c in cs]),idx)
            if 'human_white_draw_black' in p:z['human_white_draw_black']=p['human_white_draw_black']
            if 'match_policy_sensitivity' in p:
                cs=p['match_policy_sensitivity']['candidates'];idx=next(i for i,c in enumerate(cs) if c['uci']==row['actual_uci']);z['match_scenario']=a.grade(np.asarray([c['scenario_probability'] for c in cs]),idx)
            self.journal.append(z);self.ctx_rows.append(z);self.ctx_pending=None
        elif kind=='unresolved_prediction' and self.ctx_pending is not None:
            a.require(self.ctx_pending['ply']==row['ply'],'Context unresolved mismatch');self.journal.append({'type':'context_unresolved','ply':row['ply']});self.ctx_pending=None;self.unresolved_ctx+=1
    def context_report(self,result):
        rows=self.ctx_rows;h=[x['human_white_draw_black'] for x in rows if 'human_white_draw_black' in x];c=[x for x in rows if 'clock' in x];m=[x for x in rows if 'match_scenario' in x]
        out={'forecasts_committed':self.committed,'forecasts_scored':len(rows),'unresolved':self.unresolved_ctx+int(self.ctx_pending is not None),'errors':self.errors,'clock_paired':{'v1':summarize(c,'v1'),'clock':summarize(c,'clock')},'match_scenario_paired':{'v1':summarize(m,'v1'),'scenario':summarize(m,'match_scenario')},'human_outcome_positions':len(h),'observed_final_result':result,'mean_human_white_draw_black':np.mean(h,axis=0).tolist() if h else None,'human_game_log_loss':float(-np.log(np.maximum(np.asarray(h)[:,outcome.RESULT[result]],1e-15)).mean()) if h and result in outcome.RESULT else None,'warnings':['V1 remains primary; all context outputs experimental.','Clock snapshots may be stale or ambiguous at time-control boundaries.','Outcome calibration trained on 141 games; match scenario uses assumed future outcomes and engine candidate utility, not learned match behavior.','Simulation is development only. No resume, no independent proof of real-board timing.']}
        return out

def self_test():
    match.self_test();clock.self_test();outcome.self_test();plus.self_test()
    for w in ('gukesh','sindarov'):
        q=match_scenarios([.2,.6,.2],w,(4,8,8));assert all(np.isclose(sum(z),1) for z in q.values())
    assert summarize([{'v1':{'rank':1,'reward':1.,'log_loss':.2}}],'v1')['top1']==1
    print('Unified context arithmetic self-tests passed',flush=True)


def wrapper_args(argv):
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument('--score-gukesh', type=float)
    pre.add_argument('--score-sindarov', type=float)
    scores, rest = pre.parse_known_args(argv)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--engine')
    parser.add_argument('--round', type=int, default=7)
    parser.add_argument('--round-id')
    parser.add_argument('--poll', type=int, default=15)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--check-feed', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('-h', '--help', action='store_true')
    args, _ = parser.parse_known_args(rest)
    if args.check_feed:
        # The legacy parser treats --check-feed as its own read-only mode.
        rest = [arg for arg in rest if arg != '--live']
    if args.help or args.self_test:
        return args, rest, None

    round_number = args.round if args.live or args.check_feed else 1
    if not 1 <= round_number <= 14:
        parser.error('classical rounds 1–14 are supported. Tiebreaks require an owner decision.')
    if round_number > 7 and args.round_id is None:
        parser.error('--round-id is required for rounds 8–14')
    g, s = scores.score_gukesh, scores.score_sindarov
    if g is None and s is None and round_number <= 7:
        return args, rest, None
    if g is None or s is None:
        parser.error('provide both --score-gukesh and --score-sindarov before the round')
    if any(not 0 <= score <= round_number - 1 or not (2 * score).is_integer() for score in (g, s)):
        parser.error('scores must be in half-point increments between 0 and round minus 1')
    if g + s != round_number - 1:
        parser.error(f'the pre-game scores for round {round_number} must sum to {round_number - 1}')
    return args, rest, (int(2 * g), int(2 * s), 15 - round_number)


def feed_warning(error):
    try:
        print(f'Feed sidecar unavailable: {error}', file=sys.stderr, flush=True)
    except OSError:
        pass


class FeedJournal:
    def __init__(self, path, round_number, poll_s, *, now=None, monotonic=time.monotonic):
        self.path = path
        self.round = round_number
        self.gap_threshold = 3 * poll_s
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.monotonic = monotonic
        self.sequence = 0
        self.last_start = None
        self.last_receipt = None
        self.last_position = None

    @staticmethod
    def safe(operation, *args):
        try:
            return operation(*args)
        except Exception as error:
            feed_warning(error)

    def stamp(self):
        return self.now(), self.monotonic()

    def append(self, kind, stamp, **fields):
        ts, mono = stamp
        self.sequence += 1
        record = {'type': kind, 'seq': self.sequence, 'ts_utc': ts.isoformat(),
                  'time_origin': 'receipt', 'mono_s': mono, **fields}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')
            stream.flush()
            os.fsync(stream.fileno())

    def start_request(self):
        started = self.stamp()
        previous = self.last_start
        self.last_start = started
        if previous is not None:
            gap = (started[0] - previous[0]).total_seconds()
            if gap > self.gap_threshold:
                self.append('gap', started, gap_s=gap)
        return started

    def request_error(self, error):
        self.append('fetch_error', self.stamp(), error=str(error)[:500])

    def response(self, response, started):
        received = self.last_receipt = self.stamp()
        status = response.status_code
        fields = {'http_status': status, 'bytes': len(response.content),
                  'duration_s': None if started is None else received[1] - started[1]}
        if status >= 400:
            self.append('fetch_error', received, error=f'HTTP {status}', **fields)
        else:
            self.append('fetch_ok', received, **fields)

    def observe(self, raw):
        import chess

        snap = live.snapshot(raw, self.round)
        if snap is None:
            return
        board = chess.Board()
        last_san = None
        for uci in snap['moves']:
            move = board.parse_uci(uci)
            last_san = board.san(move)
            board.push(move)
        position = (board.ply(), hashlib.sha1(board.fen().encode('ascii')).hexdigest())
        if position == self.last_position:
            return
        white_clocks = snap['clocks'][::2]
        black_clocks = snap['clocks'][1::2]
        self.append('observation', self.last_receipt or self.stamp(), ply=position[0],
                    fen_sha1=position[1], last_san=last_san,
                    clk_white=white_clocks[-1] if white_clocks else None,
                    clk_black=black_clocks[-1] if black_clocks else None)
        self.last_position = position


def observed_fetch(original, journal=None):
    """Pass through the feed fetch and record the individual HTTP attempts it retries."""
    def fetch(session, round_id):
        class FeedSession:
            def get(self, *args, **kwargs):
                headers = {**(kwargs.get('headers') or {}), 'User-Agent': USER_AGENT}
                kwargs['headers'] = headers
                started = None if journal is None else journal.safe(journal.start_request)
                try:
                    response = session.get(*args, **kwargs)
                except Exception as error:
                    if journal is not None:
                        journal.safe(journal.request_error, error)
                    raise
                if journal is not None:
                    journal.safe(journal.response, response, started)
                return response

        raw = original(FeedSession(), round_id)
        if journal is not None:
            journal.safe(journal.observe, raw)
        return raw
    return fetch


def run_predictor(args, explicit_state):
    from backtest_personalizer_v1 import holdout_rows
    from test_stockfish import locate
    import chess.engine
    round_number = args.round if args.live else 1
    state = explicit_state if explicit_state is not None else match.before_round(holdout_rows(), round_number)
    base, oldout, original_fetch = live.Runner, live.OUT, live.fetch
    feed = None
    with ExitStack() as stack:
        if args.live:
            stack.enter_context(keep_awake())
            print('Windows system-awake request active' if os.name == 'nt' else 'Starting public feed polling', flush=True)
            try:
                stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
                feed = FeedJournal(FEED_OUT / f'round{round_number:02}_{stamp}_feed_events.jsonl',
                                   round_number, args.poll)
            except Exception as error:
                feed_warning(error)
        c,o=load_weights();path=locate(args.engine);a.require(v1.digest(path)==o['config']['engine_sha256'],'Engine changed')
        class UnifiedRunner(base):
            def __init__(self,journal,*args,**kwargs):
                super().__init__(journal,*args,**kwargs);self.risk_engine=None;self.outcome_engine=None;self.result='*';self.j=ContextJournal(journal,self,self.evaluate_risk,c,o,state)
                config = {'type':'context_config','clock_weights_sha256':CLOCK_HASH,'outcome_weights_sha256':OUTCOME_HASH,'script_sha256':v1.digest(Path(__file__)),'score_before':[state[0]/2,state[1]/2],'future_game_wdl_assumptions':match.SCENARIOS,'tiebreak_gukesh_assumption':.5,'primary':'v1'}
                if feed is not None:
                    config['feed_journal'] = feed.path.as_posix()
                journal.append(config)
            def open_engine(self):
                e=stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(path),timeout=120));e.configure({'Threads':1,'Hash':256,'UCI_ShowWDL':True});e.ping();return e
            def get_outcome_engine(self):
                if self.outcome_engine is None:self.outcome_engine=self.open_engine()
                return self.outcome_engine
            def evaluate_risk(self,row):
                a.require(row['fen']==self.b.fen() and row['ply']==self.b.ply(),'Risk board mismatch')
                if self.risk_engine is None:self.risk_engine=self.open_engine()
                return risk.analyze_position(self.risk_engine,self.b,plus.NODES)
            def consume(self,s):
                done=super().consume(s);self.result=s['result'];return done
            def report(self):
                return {**super().report(),'risk_extension':self.j.report(),'context_extension':self.j.context_report(self.result)}
        live.Runner=UnifiedRunner;live.OUT=OUT
        if args.live:
            live.fetch = observed_fetch(original_fetch, feed)
        try:
            live.main()
        finally:
            live.Runner, live.OUT, live.fetch = base, oldout, original_fetch


def main():
    args, rest, state = wrapper_args(sys.argv[1:])
    previous_argv = sys.argv
    sys.argv = [previous_argv[0], *rest]
    try:
        if args.help:
            print('Unified live rounds 8–14 also require --score-gukesh and --score-sindarov.')
            return live.main()
        if args.check_feed:
            original_fetch = live.fetch
            live.fetch = observed_fetch(original_fetch)
            try:
                return live.main()
            finally:
                live.fetch = original_fetch
        self_test()
        if not args.self_test:
            run_predictor(args, state)
    finally:
        sys.argv = previous_argv

if __name__=='__main__':main()
