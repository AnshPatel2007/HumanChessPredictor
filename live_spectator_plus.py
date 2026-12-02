"""Spectator-only risk extension for the existing live_spectator.py.
Default: simulated feed. --live: public broadcast. No changes to frozen weights.
Risk forecasts are committed before the next feed fetch, only after opening gate.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
from pathlib import Path
import math
import time
import analyze_prediction_risk as risk

NODES=1_000_000

def summarize(rows):
    if not rows: return {'positions':0}
    n=len(rows)
    return {'positions':n,
        'observed_proxy_rates':{k:sum(r['actual_expected_score_loss']+1e-12>=t for r in rows)/n for k,t in risk.THRESHOLDS.items()},
        'mean_predicted_risk':{m:{k:sum(r['metrics'][m]['risk_mass'][k] for r in rows)/n for k in risk.THRESHOLDS} for m in risk.MODELS},
        'brier_proxy':{m:{k:sum((r['metrics'][m]['risk_mass'][k]-float(r['actual_expected_score_loss']+1e-12>=t))**2 for r in rows)/n for k,t in risk.THRESHOLDS.items()} for m in risk.MODELS}}

class RiskJournal:
    def __init__(self, journal, evaluate, emit=True):
        self.journal=journal; self.evaluate=evaluate; self.emit=emit
        self.pending=None; self.rows=[]; self.forecasts=0; self.failures=0; self.unresolved=0; self.disabled=False; self.durations=[]
    def append(self,row):
        self.journal.append(row)
        kind=row['type']
        if kind=='prediction' and row['active']:
            risk.require(self.pending is None,'Unresolved risk prediction')
            if self.disabled:return
            start=time.perf_counter()
            try:
                cs={c['uci']:c for c in row['candidates']}
                risk.require(len(cs)==len(row['candidates']),'Duplicate move')
                ev=self.evaluate(row)
                metrics,loss,cat=risk.risk_distribution(cs,{k:v['wdl'] for k,v in ev.items()})
                out=[{**c,**ev[k],'expected_score_loss':loss[k],'risk_category':cat[k]} for k,c in cs.items()]
                out.sort(key=lambda c:(-c['v1'],c['uci']))
                forecast={'type':'risk_forecast','ply':row['ply'],'player':row['player'],'fen':row['fen'],'active':True,'metrics':metrics,'candidates':out,'nodes_total_per_position':NODES,'analysis_seconds':time.perf_counter()-start,'interpretation':'engine proxy, not calibrated human odds'}
            except Exception as e:
                self.failures+=1; self.disabled=True
                self.journal.append({'type':'risk_unavailable','ply':row['ply'],'error':str(e),'disabled_for_session':True})
                if self.emit: print('Risk extension disabled; original prediction continues:',e,flush=True)
                return
            self.journal.append(forecast)
            self.pending=forecast; self.forecasts+=1; self.durations.append(forecast['analysis_seconds'])
            if self.emit:
                m=metrics['v1']; w,d,l=m['weighted_engine_wdl']; q=m['risk_mass']
                print(f"  Engine W/D/L proxy (mover): {w:.1%} / {d:.1%} / {l:.1%}; mistake-or-worse {q['mistake_or_worse']:.1%}; blunder {q['blunder']:.1%}",flush=True)
                for c in out[:3]:
                    cp=c.get('cp'); mate=c.get('mate_in'); value=f'mate {mate}' if mate is not None else (f'{cp/100:+.2f}' if cp is not None else 'unknown')
                    print(f"  {c['san']}: {c['v1']:.2%}; engine {value}; {c['risk_category']}; line: {' '.join(c['pv_san'])}",flush=True)
        elif kind=='reveal' and self.pending is not None:
            p=self.pending
            risk.require(row['ply']==p['ply'] and row['player']==p['player'],'Risk reveal mismatch')
            actual=next(c for c in p['candidates'] if c['uci']==row['actual_uci'])
            record={'type':'risk_reveal','ply':row['ply'],'player':row['player'],'actual_uci':row['actual_uci'],'actual_category':actual['risk_category'],'actual_expected_score_loss':actual['expected_score_loss'],'metrics':p['metrics']}
            self.journal.append(record);self.rows.append(record);self.pending=None
        elif kind=='unresolved_prediction' and self.pending is not None:
            risk.require(row['ply']==self.pending['ply'],'Unresolved risk mismatch')
            self.journal.append({'type':'risk_unresolved','ply':row['ply']});self.pending=None;self.unresolved+=1
    def report(self):
        return {'forecasts_committed':self.forecasts,'forecasts_scored':len(self.rows),'analysis_failures':self.failures,'unresolved_forecasts':self.unresolved+int(self.pending is not None),'disabled':self.disabled,'mean_analysis_seconds':sum(self.durations)/len(self.durations) if self.durations else None,'nodes_total_per_position':NODES,'threads':1,'thresholds':risk.THRESHOLDS,'active_only':summarize(self.rows),'by_player':{p:summarize([r for r in self.rows if r['player']==p]) for p in ('gukesh','sindarov')},'warnings':['Engine WDL and mistake categories are search-dependent proxies, not calibrated human forecasts.','Risk runs only for active predictions; a failed risk engine is disabled without changing the base predictor.','Forecast is recorded before the next local feed request, not necessarily before the real board move.','Risk analysis adds latency and can increase missed broadcast moves.']}

def self_test():
    risk.self_test()
    class Sink:
        def __init__(self):self.events=[]
        def append(self,r):self.events.append(r)
    def evaluate(row):
        return {k:{'wdl':w,'san':k,'cp':0,'mate_in':None,'pv_san':[k]} for k,w in [('a',[.8,.2,0]),('b',[.4,.2,.4])]}
    s=Sink();j=RiskJournal(s,evaluate,False)
    p={'type':'prediction','ply':6,'player':'gukesh','fen':'test','active':True,'candidates':[{'uci':k,**dict.fromkeys(risk.MODELS,v)} for k,v in [('a',.7),('b',.3)]]}
    j.append({**p,'active':False}); assert j.forecasts==0
    j.append(p);assert [r['type'] for r in s.events[-2:]]==['prediction','risk_forecast']
    j.append({'type':'reveal','ply':6,'player':'gukesh','actual_uci':'b'});assert j.pending is None and len(j.rows)==1
    assert math.isclose(j.report()['active_only']['brier_proxy']['v1']['blunder'],.49)
    j.append({'type':'skipped_already_received','ply':7});assert len(j.rows)==1
    j.append({**p,'ply':8});j.append({'type':'unresolved_prediction','ply':8});assert j.report()['unresolved_forecasts']==1
    def failed(row):raise RuntimeError('test engine failure')
    j=RiskJournal(s,failed,False);j.append(p);assert j.disabled and j.failures==1 and j.forecasts==0
    j.append({**p,'ply':8});assert j.failures==1
    print('Live risk sequencing, failure isolation and aggregation self-tests passed',flush=True)

def main():
    import sys
    self_test()
    if sys.argv[1:]==['--self-test']:return
    import live_spectator as live
    import chess.engine
    from test_stockfish import locate
    import train_personalizer_v1 as v1
    ap=argparse.ArgumentParser(add_help=False);ap.add_argument('--engine');known,_=ap.parse_known_args()
    base=live.Runner
    with ExitStack() as stack:
        class ExtendedRunner(base):
            def __init__(self,journal,*args,**kwargs):
                super().__init__(journal,*args,**kwargs)
                self.risk_engine=None;self.j=RiskJournal(journal,self.evaluate_risk)
            def evaluate_risk(self,row):
                risk.require(row['fen']==self.b.fen() and row['ply']==self.b.ply(),'Risk board mismatch')
                if self.risk_engine is None:
                    path=locate(known.engine)
                    risk.require(v1.digest(path)=='45bc8e4969147db9c2eb533810637994619bff0eacc81ccfd9854394901bcbd0','Risk engine binary changed')
                    self.risk_engine=stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(path),timeout=120))
                    self.risk_engine.configure({'Threads':1,'Hash':256,'UCI_ShowWDL':True});self.risk_engine.ping()
                return risk.analyze_position(self.risk_engine,self.b,NODES)
            def report(self):
                return {**super().report(),'risk_extension':self.j.report(),'risk_extension_sha256':v1.digest(Path(__file__))}
        live.Runner=ExtendedRunner;live.OUT=Path('data/models/live_spectator_plus')
        try:live.main()
        finally:live.Runner=base

if __name__=='__main__':main()
