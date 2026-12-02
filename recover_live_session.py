"""Read-only recovery audit for unified spectator sessions. Never reconnects or modifies a session.
Writes separate recovery checkpoints, not yet an automatic runner resume.
"""
from pathlib import Path
import argparse, hashlib, json, math
from datetime import datetime, timezone
import numpy as np
import adaptive_predictor as a
import train_personalizer_v1 as v1

ROOT=Path('data/models/live_spectator_unified')
OUT=Path('data/models/session_recovery_v1')
FROZEN='b2a61973a2d06ef8840e7a6b31cc9f3161af046134f726b98236942a5e1f294e'
MODELS=('v1','dsc','adaptive')
def check(ok,msg):
    if not ok: raise ValueError(msg)
def read_events(raw):
    lines=raw.splitlines(keepends=True); tail=0
    if lines and not lines[-1].endswith(b'\n'): tail=len(lines.pop())
    rows=[json.loads(x) for x in lines]
    check(all(isinstance(r,dict) and 'type' in r for r in rows),'Malformed journal row')
    return rows,tail

def reconstruct(rows,board=None,index=None,read_snapshot=None):
    """No future labels used for updates; only already committed reveals count."""
    config=None; identity=None; context=None; moves=[]; scored=[]; skipped=[]; pending=None
    adapter=a.Adapter(); gate=a.OpeningGate(); snapshots=[]; latest=None; latest_n=None
    clocks={'white':None,'black':None}; abandoned=[]; ext={}; last_obs={}; active_ply=None
    for r in rows:
        k=r['type']; ply=r.get('ply'); n=len(moves)
        if k=='config':
            check(config is None and r.get('weights_sha256')==FROZEN,'Invalid config or weights');config=r
        elif k=='context_config':
            check(context is None,'Duplicate context config');context=r
        elif k=='game_start':
            check(identity is None and {r['white'],r['black']}==v1.TARGETS,'Invalid game identity');identity=r
        elif k in ('snapshot','simulated_snapshot'):
            if k=='snapshot':
                check(read_snapshot is not None,'Need snapshot verifier')
                s=read_snapshot(r,config)
                if s is not None:
                    check(s['moves'][:n]==moves,'Snapshot conflicts with journal prefix')
                    if latest is not None:check(s['moves'][:len(latest['moves'])]==latest['moves'],'Snapshot rewound or corrected')
                    if identity:check((s['white'],s['black'],s['ratings'])==(identity['white'],identity['black'],identity['ratings']),'Snapshot identity changed')
                    latest=s;latest_n=len(s['moves'])
                snapshots.append(r)
            else:
                latest_n=r['plies'];check(latest_n>=n,'Simulated feed rewound')
        elif k in ('prediction','reveal','skipped_already_received','unresolved_prediction'):
            check(config is not None and identity is not None and ply==n,'Missing identity or noncontiguous ply')
            player=identity['white' if n%2==0 else 'black']
            if k!='unresolved_prediction':check(r['player']==player,'Wrong player')
            if k=='prediction':
                check(pending is None and latest_n==n,'Duplicate prediction or move already received')
                cs=sorted(r['candidates'],key=lambda c:c['uci']);keys=[c['uci'] for c in cs]
                check(keys and len(keys)==len(set(keys)),'Duplicate or empty candidates')
                ps={m:np.array([c[m] for c in cs],float) for m in MODELS}
                for p in ps.values():check(np.isfinite(p).all() and (p>=0).all() and np.isclose(p.sum(),1),'Invalid policy')
                check(math.isclose(r['v1_weight'],adapter.weight(player),abs_tol=1e-9),'Adaptive prior mismatch')
                check(np.allclose(ps['adaptive'],adapter.predict(player,ps['v1'],ps['dsc']),atol=1e-10),'Adaptive mixture mismatch')
                if board is not None:
                    check(r['fen']==board.fen() and set(keys)=={m.uci() for m in board.legal_moves},'FEN or legal set mismatch')
                    support=index[a.position_key(board)];check(support==r['historical_position_support'],'Opening support mismatch')
                    check(gate.observe(n,support)==r['active'],'Opening gate mismatch')
                if r['active'] and active_ply is None:active_ply=n
                check(active_ply is None or r['active'],'Opening gate unlatched')
                pending=(r,keys,ps)
            elif k=='unresolved_prediction':
                check(pending is not None,'Unresolved without prediction');abandoned.append(n);pending=None
            else:
                check(latest_n is not None and latest_n>n,'Move not received before reveal')
                actual=r['actual_uci']
                if latest is not None:check(latest['moves'][n]==actual,'Reveal differs from received PGN')
                if k=='reveal':
                    check(pending is not None,'Reveal without prediction');p,keys,ps=pending
                    check(actual in keys and r['active']==p['active'],'Invalid reveal');i=keys.index(actual)
                    for m in MODELS:
                        got=r[m]; prob=float(ps[m][i]); greater=int(np.sum(ps[m]>prob)); equal=int(np.sum(ps[m]==prob))
                        check(greater<got['rank']<=greater+equal and math.isclose(got['probability'],prob,abs_tol=1e-12) and math.isclose(got['reward'],1/got['rank'],abs_tol=1e-12) and math.isclose(got['log_loss'],-math.log(max(prob,1e-30)),abs_tol=1e-10),'Grade mismatch')
                    adapter.reveal(player,ps['v1'],ps['dsc'],i)
                    check(math.isclose(adapter.weight(player),r['updated_v1_weight'],abs_tol=1e-9),'Adaptive update mismatch');scored.append(r);pending=None
                else:
                    check(pending is None,'Skipped move has pending prediction');skipped.append(r)
                    if board is not None:gate.observe(n,index[a.position_key(board)])
                if board is not None:
                    m=board.parse_uci(actual)
                    if k=='reveal':check(board.san(m)==r['actual_san'],'SAN mismatch')
                    board.push(m)
                moves.append(actual);last_obs[n]=r
                clocks['white' if n%2==0 else 'black']=r.get('post_move_clock_seconds')
        elif k in ('risk_forecast','context_forecast','risk_reveal','context_reveal','risk_unresolved','context_unresolved','risk_unavailable'):
            group=k.split('_')[0]; bucket=ext.setdefault(group,{'forecast':{},'reveal':{},'unresolved':{},'unavailable':{}});kind=k[len(group)+1:]
            check(ply not in bucket[kind],'Duplicate extension event')
            if kind in ('forecast','unavailable'):check(pending is not None and ply==n and pending[0]['active'],'Extension has no active prediction')
            elif kind=='reveal':
                check(ply in bucket['forecast'] and ply in last_obs and last_obs[ply]['type']=='reveal' and last_obs[ply]['actual_uci']==r['actual_uci'],'Extension reveal mismatch')
            else:check(ply in bucket['forecast'] and ply in abandoned,'Extension unresolved mismatch')
            bucket[kind][ply]=r
        else:raise ValueError('Unknown journal event: '+str(k))
    check(config is not None,'No session config')
    if latest is not None:
        check(latest['moves'][:len(moves)]==moves,'Latest snapshot mismatch')
        for i,c in enumerate(latest['clocks'][:len(moves)]):clocks['white' if i%2==0 else 'black']=c
    catchup=[] if latest is None else latest['moves'][len(moves):]
    extension={g:{'committed':len(b['forecast']),'scored':len(b['reveal']),'explicit_unresolved':len(b['unresolved']),'unpaired_plies':sorted(set(b['forecast'])-set(b['reveal'])-set(b['unresolved'])),'unavailable':len(b['unavailable'])} for g,b in ext.items()}
    return {'config':config,'context_config':context,'identity':identity,'moves_uci':moves,'fen':None if board is None else board.fen(),'last_committed_clocks':clocks,'adaptive_odds':adapter.odds,'adaptive_v1_weights':{p:adapter.weight(p) for p in sorted(v1.TARGETS)},'opening_gate':{'active':gate.active,'misses':gate.misses,'started_at':gate.started_at} if board is not None else {'first_active_prediction':active_ply},'scored_rows':scored,'skipped_rows':skipped,'pending_prediction':None if pending is None else pending[0],'abandoned_prediction_plies':abandoned,'latest_received_uncommitted_moves':catchup,'latest_snapshot_result':None if latest is None else latest['result'],'latest_snapshot':snapshots[-1] if snapshots else None,'extension_counts':extension,'metrics':{'all':a.metrics(scored),'active':a.metrics([x for x in scored if x['active']])},'resume_policy':'Do not score any pending prediction after restart; consume verified catch-up moves as historical only; preserve old session unchanged.'}

def inspect(path,index):
    import chess
    import live_spectator as live
    raw=path.read_bytes();rows,tail=read_events(raw)
    def snap(r,config):
        name=r['file'];check(Path(name).name==name and name.endswith('.pgn'),'Unsafe snapshot filename')
        data=(path.parent/name).read_bytes();check(hashlib.sha256(data).hexdigest()==r['sha256'],'Snapshot hash mismatch')
        return live.snapshot(data,config['round'])
    s=reconstruct(rows,chess.Board(),index,snap);s['source_journal']=str(path);s['journal_sha256']=hashlib.sha256(raw).hexdigest();s['ignored_partial_tail_bytes']=tail
    s['checkpoint_kind']='read_only_recovery_audit_not_live_state';s['audited_utc']=datetime.now(timezone.utc).isoformat()
    return s

def self_test():
    cfg={'type':'config','weights_sha256':FROZEN,'mode':'simulation'};start={'type':'game_start','white':'gukesh','black':'sindarov','ratings':{}}
    snapshot={'type':'simulated_snapshot','plies':0};p={'type':'prediction','ply':0,'player':'gukesh','active':False,'v1_weight':.75,'candidates':[{'uci':'e2e4','v1':.8,'dsc':.4,'adaptive':.7},{'uci':'d2d4','v1':.2,'dsc':.6,'adaptive':.3}]}
    ad=a.Adapter();ad.reveal('gukesh',np.array([.8,.2]),np.array([.4,.6]),0)
    r={'type':'reveal','ply':0,'player':'gukesh','active':False,'actual_uci':'e2e4','updated_v1_weight':ad.weight('gukesh'),'post_move_clock_seconds':7100,**{k:a.grade(np.array([p['candidates'][0][k],p['candidates'][1][k]]),0) for k in MODELS}}
    seq=[cfg,start,snapshot,p,{'type':'simulated_snapshot','plies':2},r,{'type':'skipped_already_received','ply':1,'player':'sindarov','actual_uci':'e7e5'}]
    s=reconstruct(seq);assert len(s['moves_uci'])==2 and s['metrics']['all']['positions']==1 and s['adaptive_v1_weights']['sindarov']==.75
    assert reconstruct(seq[:4])['pending_prediction']==p
    assert read_events(b'{"type":"x"}\n{"bad"')[1]==6
    for bad in [seq+[r],seq[:3]+[r],seq[:4]+[p]]:
        try:reconstruct(bad)
        except ValueError:pass
        else:raise AssertionError('Invalid journal accepted')
    print('Recovery sequencing, duplicate prevention, partial-tail and adaptive state tests passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--session',type=Path);ap.add_argument('--self-test',action='store_true');args=ap.parse_args();self_test()
    if args.self_test:return
    check(v1.digest(v1.OUT/'weights.json')==FROZEN,'Frozen weights changed')
    w=json.loads((v1.OUT/'weights.json').read_text());
    for name,sha in w['config']['input_sha256'].items():check(v1.digest(v1.ROOT/name)==sha,'Frozen dataset changed: '+name)
    hist,_,_=v1.select();index=a.opening_index(hist)
    paths=[args.session/'events.jsonl' if args.session.is_dir() else args.session] if args.session else sorted(ROOT.glob('*/events.jsonl'))
    check(bool(paths),'No session journals found');out=OUT/datetime.now(timezone.utc).strftime('audit_%Y%m%dT%H%M%S_%fZ');out.mkdir(parents=True);report=[]
    for i,path in enumerate(paths):
        try:
            s=inspect(path,index);dest=out/f'checkpoint_{i:03}.json';dest.write_text(json.dumps(s,indent=2,allow_nan=False),encoding='utf-8')
            report.append({'session':str(path.parent),'status':'verified_prefix','moves':len(s['moves_uci']),'scored':len(s['scored_rows']),'skipped':len(s['skipped_rows']),'pending':s['pending_prediction'] is not None,'uncommitted_moves':len(s['latest_received_uncommitted_moves']),'partial_tail_bytes':s['ignored_partial_tail_bytes'],'adaptive_v1_weights':s['adaptive_v1_weights'],'extension_counts':s['extension_counts'],'checkpoint':dest.name})
        except Exception as e:report.append({'session':str(path.parent),'status':'rejected','error':str(e)})
    result={'sessions':report,'warnings':['Read-only audit; automatic restart not implemented.','Do not treat pending predictions as scored after downtime.','A journal prefix from a running process is only a point-in-time audit.','Snapshot arrival is not proof of real-board move timing.']};(out/'recovery_report.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2));print('Output:',out)
if __name__=='__main__':main()
