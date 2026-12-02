"""Stage-aware experimental clock residual. Run from project root.
Uses frozen V1 caches; fits historical games only. Recent games are development
validation. No WCC outcomes or positions used for training or evaluation.
Historical controls are parsed conservatively, not presumed to be WCC controls.
"""
from pathlib import Path
from collections import Counter
import argparse, json, math, re, time
import numpy as np
from scipy.optimize import minimize, check_grad
import train_personalizer_v1 as v1
from train_personalizer_v2 import verified_cache, write
import train_clock_context as old

OUT=Path('data/models/clock_context_v2')
L2=.03
WCC=((40,7200,0),(None,1800,30))  # moves in stage, allocated seconds, increment seconds
# Exact normalized phrases only. No inferred event-level controls or ambiguous bare minute values.
PHRASES={
 '120 minutes for the first 40 moves, followed by 30 minutes for the rest of the game with an increment of 30 seconds per move starting from move 41':WCC,
 ': 90 minutes for the first 40 moves, followed by 30 minutes for the rest of the gamewith an increment of 30 seconds per move starting from move 1':((40,5400,30),(None,1800,30)),
 '90 minutes for 40 moves + 30 minutes for the rest of the game + 30 seconds per move from move one':((40,5400,30),(None,1800,30)),
 '40/100 min, 20/50 min, 15 min for the rest, with 30s/move starting move 1':((40,6000,30),(20,3000,30),(None,900,30)),
 '90minutes+30secs increment from move no.1':((None,5400,30),),
 '90 minutes + 30 second increment from move 1':((None,5400,30),),
 '90 min per game + 30 sec per move':((None,5400,30),),
}

def parse_control(raw):
    if not isinstance(raw,str) or not raw.strip():return None
    s=' '.join(raw.lower().strip().split()).rstrip('.')
    if s in PHRASES:return PHRASES[s]
    # PGN seconds; reject short/ambiguous numbers and unsupported variants.
    parts=s.split(':'); stages=[]
    for i,p in enumerate(parts):
        m=re.fullmatch(r'(?:(\d+)/)?(\d+)(?:\+(\d+))?',p)
        if not m:return None
        n,sec,inc=m.groups(); n=int(n) if n else None; sec=int(sec); inc=int(inc or 0)
        if (i<len(parts)-1)!=(n is not None):return None
        if n is not None and not 1<=n<=100:return None
        if not 0<=inc<=120 or not 0<=sec<=18000:return None
        if i==0 and sec<1800:return None # ambiguous minute notation, or nonclassical
        stages.append((n,sec,inc))
    return tuple(stages)

def phase_for(schedule,move):
    if schedule is None:return None
    start=1
    for i,(count,seconds,inc) in enumerate(schedule):
        end=None if count is None else start+count-1
        if end is None or move<=end:
            remaining=None if end is None else end-move+1
            return {'index':i,'start':start,'end':end,'remaining':remaining,'increment':inc,
                    'grant':seconds,'next_grant':schedule[i+1][1] if remaining is not None else 0}
        start=end+1
    raise ValueError('Incomplete time control')

def at_boundary(phase,move):
    return phase is not None and phase['index']>0 and phase['start']==move

def effective_budget(clock,phase):
    if clock is None or phase is None or phase['remaining'] is None:return None
    n=phase['remaining']
    # No future stage grant is spendable now. Last move's increment arrives too late.
    return (clock+phase['increment']*(n-1))/n

def urgency(seconds):
    return 0. if seconds is None else float(np.clip(math.log(180/max(seconds,1))/math.log(180),0,1))

def context(own,opp,player,ply,schedule,x,base):
    own=old.clock_value(own);opp=old.clock_value(opp)
    move=ply//2+1
    # If White to move, both players have completed move-1. If Black to move,
    # White has already completed the current full move.
    opp_move=move+(ply%2)
    a,b=phase_for(schedule,move),phase_for(schedule,opp_move)
    # Clock snapshots immediately after a staged boundary can be recorded before
    # or after the grant, depending on source. Never guess or add the grant.
    aa=at_boundary(a,move);bb=at_boundary(b,opp_move)
    safe_own=None if aa else own; safe_opp=None if bb else opp
    if schedule is None:
        safe_own=safe_opp=None # new stage features cannot infer unknown rules
    budget=effective_budget(safe_own,a); opp_budget=effective_budget(safe_opp,b)
    p=np.exp(np.asarray(base)-np.max(base));p/=p.sum()
    entropy=float(-np.sum(p*np.log(np.maximum(p,1e-300)))/math.log(len(p))) if len(p)>1 else 0.
    x=np.asarray(x,dtype=float)
    tactical=float(np.mean((x[:,v1.NAMES.index('capture')]>0)|(x[:,v1.NAMES.index('check')]>0)))
    # Entropy and tactical opportunity are proxies for difficulty, not direct measures.
    u=urgency(budget); ou=urgency(opp_budget)
    near=float(a is not None and a['remaining'] is not None and a['remaining']<=3)
    flag=0. if safe_own is None else urgency(safe_own)
    inc=0. if a is None else min(a['increment']/30,2)
    last_stage=float(a is not None and a['remaining'] is None)
    # The increment is credited only after a legal move; it cannot prevent flagging now.
    buffer=old.pressure(safe_own) if safe_own is not None else 0.
    out=[u,ou,flag,near*u,last_stage*buffer,inc*buffer,
         u*entropy,u*tactical,flag*entropy, float(player=='sindarov')*u]
    details={'schedule_known':schedule is not None,'own_boundary_uncertain':aa,'opp_boundary_uncertain':bb,
             'budget':budget,'opp_budget':opp_budget,'move':move,'remaining':None if a is None else a['remaining'],
             'increment':None if a is None else a['increment'],'next_grant':None if a is None else a['next_grant'],
             'own_clock':own,'stage_clock_usable':safe_own is not None,'urgency':u,'entropy':entropy}
    return np.array(out),details

CTX=['deadline_budget_pressure','opponent_deadline_budget_pressure','immediate_flag_pressure',
     'last_3_moves_x_deadline_pressure','final_stage_clock_pressure','increment_x_clock_pressure',
     'deadline_x_policy_entropy','deadline_x_tactical_options','flag_x_policy_entropy','sindarov_x_deadline_pressure']
# Use V1 candidate features, and explicitly retain its listed/not-listed indicator.
# A nonlisted move's zero gap is missing information, not a proof of safety.
MOVE_COLS=['log_dsc','sf_top1','sf_top5','sf_gap_if_listed','capture','check','pawn','castle']
COLS=[v1.NAMES.index(n) for n in MOVE_COLS]
NEW_NAMES=[f'{c}_x_{m}' for c in CTX for m in MOVE_COLS]
NAMES=old.NAMES+NEW_NAMES

def extra(x,own,opp,player,ply,schedule,base):
    c,details=context(own,opp,player,ply,schedule,x,base)
    z=np.asarray(x)[:,COLS]
    new=np.column_stack([z*a for a in c])
    return np.column_stack([old.extra(x,own,opp,player),new]),details

def augment(games,by,theta):
    rows=[];coverage=Counter(); controls=Counter();unknown=Counter()
    for g in games:
        raw=g.get('time_control_raw');s=parse_control(raw);controls[str(raw)]+=1
        if s is None:unknown[str(raw)]+=1
        coverage['games']+=1;coverage['known_control_games']+=int(s is not None)
        coverage['staged_control_games']+=int(s is not None and len(s)>1)
        clocks=old.previous_clocks(g)
        for r in by[g['game_id']]:
            own,opp=clocks[r['ply']]; x=np.asarray(r['x']); b=np.asarray(r['base'])+x@theta
            ex,d=extra(x,own,opp,r['player'],r['ply'],s,r['base'])
            old.require(ex.shape==(len(b),len(NAMES)) and np.isfinite(ex).all(),'Bad features')
            coverage['positions']+=1;coverage['own_clock_known']+=int(own is not None)
            coverage['known_control_positions']+=int(d['schedule_known']);coverage['boundary_uncertain_positions']+=int(d['own_boundary_uncertain'] or d['opp_boundary_uncertain'])
            coverage['deadline_budget_known']+=int(d['budget'] is not None)
            coverage['deadline_budget_under_60s']+=int(d['budget'] is not None and d['budget']<=60)
            coverage['near_control_with_clock']+=int(d['budget'] is not None and d['remaining']<=3)
            coverage['final_stage_with_clock']+=int(d['schedule_known'] and d['remaining'] is None and d['stage_clock_usable'])
            band='missing' if own is None else '0_to_60s' if own<=60 else '61_to_300s' if own<=300 else '301_to_900s' if own<=900 else 'over_900s'
            rows.append({**r,'base':b.tolist(),'x':ex.tolist(),'original_base':r['base'],'clock_band':band,'context':d})
    return rows,dict(coverage),dict(controls),dict(unknown)

def slices(rows,t,control):
    def compare(a):
        return {'dsc':v1.metrics([{**r,'base':r['original_base']} for r in a]),'frozen_v1':v1.metrics(a),
                'absolute_clock_control':v1.metrics(a,control),'stage_aware':v1.metrics(a,t)}
    groups=[('all',rows)]+[(p,[r for r in rows if r['player']==p]) for p in sorted(v1.TARGETS)]
    groups += [(b,[r for r in rows if r['clock_band']==b]) for b in ['missing','0_to_60s','61_to_300s','301_to_900s','over_900s']]
    groups += [('known_deadline',[r for r in rows if r['context']['budget'] is not None]),
               ('deadline_under_60s',[r for r in rows if r['context']['budget'] is not None and r['context']['budget']<=60]),
               ('last_3_to_control',[r for r in rows if r['context']['budget'] is not None and r['context']['remaining']<=3]),
               ('unknown_control',[r for r in rows if not r['context']['schedule_known']]),
               ('final_stage_known_clock',[r for r in rows if r['context']['schedule_known'] and r['context']['remaining'] is None and r['context']['stage_clock_usable']])]
    return {k:compare(a) for k,a in groups}

def self_test():
    old.self_test()
    assert parse_control('40/7200:1800+30')==WCC
    assert parse_control('40/6000+30:20/3000+30:900+30')==((40,6000,30),(20,3000,30),(None,900,30))
    assert parse_control('90+30') is None and parse_control(None) is None
    assert parse_control('40/5400+30:1800+30')[0][2]==30
    assert effective_budget(300,phase_for(WCC,25))==18.75
    assert effective_budget(300,phase_for(WCC,39))==150
    assert effective_budget(10,phase_for(WCC,40))==10
    assert phase_for(WCC,41)['increment']==30 and phase_for(WCC,41)['remaining'] is None
    assert effective_budget(10,phase_for(((40,5400,30),(None,1800,30)),40))==10
    assert effective_budget(10,phase_for(((40,5400,30),(None,1800,30)),39))==20
    x=np.ones((2,len(v1.NAMES)));base=np.log([.6,.4])
    _,d=context(10,100,'gukesh',78,WCC,x,base);assert d['remaining']==1 and d['budget']==10
    _,d=context(10,100,'gukesh',79,WCC,x,base);assert d['opp_boundary_uncertain'] and d['opp_budget'] is None
    _,d=context(10,100,'gukesh',80,WCC,x,base);assert d['own_boundary_uncertain'] and not d['stage_clock_usable']
    c,d=context(10,100,'gukesh',20,None,x,base);assert np.all(c==0) and d['budget'] is None
    assert extra(x,10,100,'gukesh',78,WCC,base)[0].shape==(2,len(NAMES))
    # Check analytical gradient on a representative stage-aware feature row.
    ex,_=extra(x,10,100,'gukesh',78,WCC,base);ex[1,0]+=.5
    data=v1.pack([{'moves':['a','b'],'base':base.tolist(),'x':ex.tolist(),'label':1,'game_id':'test'}])
    t=np.zeros(len(NAMES));assert check_grad(lambda q:v1.objective(q,data)[0],lambda q:v1.objective(q,data)[1],t)<1e-5
    print('Stage parsing, move 40/41, increment, boundary, missing-clock and gradient self-tests passed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');args=ap.parse_args();self_test()
    if args.self_test:return
    start=time.perf_counter();wf=v1.OUT/'weights.json';w=json.loads(wf.read_text(encoding='utf-8'));cfg=w['config'];theta=np.asarray(w['theta'])
    old.require(v1.digest(wf)=='b2a61973a2d06ef8840e7a6b31cc9f3161af046134f726b98236942a5e1f294e','Frozen V1 weights changed')
    old.require(w['features']==v1.NAMES and v1.digest(Path(v1.__file__))==cfg['script_sha256'],'V1 schema or script changed')
    for n,hsh in cfg['input_sha256'].items():old.require(v1.digest(v1.ROOT/n)==hsh,'Dataset changed: '+n)
    h,r,_=v1.select();_,hb=verified_cache('historical',h,cfg);_,rb=verified_cache('recent',r,cfg)
    expected={'historical':'1e9a2943d12f0a144fd1f8702a0cf83ec5acd5fd4533d7a1be8052f589bf29e0','recent':'3181ba037d4108b17cd6825044be6c71e5708f25cfacc2e4a49818bb0028eadd'}
    for n,hsh in expected.items():old.require(v1.digest(v1.OUT/(n+'_features.jsonl'))==hsh,'Feature cache changed: '+n)
    hist,hcov,hctrl,hunknown=augment(h,hb,theta);recent,rcov,rctrl,runknown=augment(r,rb,theta)
    print('Historical stage coverage:',hcov,flush=True);print('Recent stage coverage:',rcov,flush=True)
    # Same rows/regularization for a fair absolute-clock residual control.
    base_rows=[{**a,'x':[z[:len(old.NAMES)] for z in a['x']]} for a in hist]
    def fit(rows,n):
        data=v1.pack(rows);f=minimize(v1.objective,np.zeros(n),args=(data,L2),jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-10});old.require(f.success,str(f.message));return f
    c=fit(base_rows,len(old.NAMES)); del base_rows
    control=np.r_[c.x,np.zeros(len(NEW_NAMES))];f=fit(hist,len(NAMES))
    cfg2={'v1_weights_sha256':v1.digest(wf),'script_sha256':v1.digest(Path(__file__)),'helper_sha256':v1.digest(Path(old.__file__)),'cache_sha256':expected,'l2':L2,'features':NAMES,'wcc_control_reference_only':WCC,'wcc_rules_source':'https://worldchampionship.fide.com/regulations'}
    report={'config':cfg2,'coverage':{'historical':hcov,'recent':rcov},'raw_controls':{'historical':hctrl,'recent':rctrl},'unparsed_controls':{'historical':hunknown,'recent':runknown},'iterations':{'absolute_clock_control':int(c.nit),'stage_aware':int(f.nit)},'historical_in_sample':slices(hist,f.x,control),'recent_development':slices(recent,f.x,control),'coefficients':dict(zip(NAMES,f.x.tolist())),'wall_seconds':round(time.perf_counter()-start,2),'warnings':['No WCC position or result used in fitting/evaluation; WCC reference schedule is not assumed for other games.','Explicit source time-control tags are parsed, not independently verified; ambiguous tags remain unknown.','Clock snapshots at immediate stage transitions are excluded from new context features; no grant invented. Old absolute-clock control features remain as comparison.','All clock inputs are previous completed moves, not exact current clocks. Entropy and tactical-option rate are difficulty proxies.','No guaranteed safety label for moves, no psychological claim, no live countdown or match-score effect.','Development benchmark reused; stage-aware weights not deployed automatically.']}
    OUT.mkdir(parents=True,exist_ok=True);write(OUT/'weights.json',{'config':cfg2,'features':NAMES,'theta':f.x.tolist(),'absolute_clock_control_theta':control.tolist()});write(OUT/'training_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('config','historical_in_sample','coefficients','raw_controls')},indent=2));print('Output:',OUT,flush=True)
if __name__=='__main__':main()
