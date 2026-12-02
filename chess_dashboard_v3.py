"""Read-only local dashboard for ChessPredictor unified journals. No extra packages."""
import argparse, hashlib, io, json, math, threading, webbrowser
from datetime import datetime
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs

ROOT = Path(__file__).resolve().parent / 'data/models/live_spectator_unified'

def read_events(path):
    # Only consume complete lines, including when the producer is still writing.
    raw=path.read_bytes(); rows=[]; errors=[]
    for i,line in enumerate(raw.splitlines(keepends=True),1):
        if not line.endswith(b'\n'): break
        try: rows.append(json.loads(line))
        except (ValueError,UnicodeError): errors.append(i)
    return rows,errors

def snapshot_clocks(path, rows, players, config, moves):
    """Read verified saved PGN, not the network; never expose unjournaled moves."""
    import chess.pgn
    from collect_lichess import fide_id
    expected = {'gukesh':'46616543','sindarov':'14205483'}
    if not all(players.get(side) in expected for side in ('white','black')):
        return {}, {}
    for e in reversed(rows):
        if e.get('type') != 'snapshot': continue
        name=e.get('file','')
        if not isinstance(name,str) or Path(name).name!=name or not name.endswith('.pgn'): continue
        try:
            raw=(path.parent/name).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=e.get('sha256'): continue
            stream=io.StringIO(raw.decode('utf-8-sig')); matches=[]
            while (g:=chess.pgn.read_game(stream)) is not None:
                h=g.headers
                if any(str(fide_id(h.get(side.title()+'FideId')))!=expected[players[side]] for side in ('white','black')): continue
                if str(h.get('Round','')).split('.')[0]!=str(config.get('round')): continue
                if g.errors or g.board().fen()!=chess.Board().fen(): continue
                nodes=list(g.mainline()); ucis=[n.move.uci() for n in nodes]
                if ucis[:len(moves)]!=moves: continue
                matches.append(({i:n.clock() for i,n in enumerate(nodes[:len(moves)]) if n.clock() is not None and math.isfinite(n.clock()) and n.clock()>=0}, {"plies":len(ucis), "result":h.get("Result","*"), "received_utc":e.get("received_utc") or e.get("utc")}))
            if len(matches)==1:return matches[0]
        except (OSError,ValueError,UnicodeError):continue
        # Only inspect the most recent readable snapshot with matching moves.
    return {}, {}

def epoch(value):
    if not isinstance(value,str): return None
    try:
        dt=datetime.fromisoformat(value.replace('Z','+00:00'))
        return dt.timestamp() if dt.tzinfo is not None else None
    except (ValueError,OverflowError,OSError): return None

def live_clock_state(rows, config, report, moves, clocks, snap, positions):
    """Anchor the estimate to first receipt of the last committed move, not each poll.
    Never run an estimated clock for a replay, finished game, or uncommitted board.
    """
    if config.get('mode')!='live' or report or not moves or snap.get('result')!='*' or snap.get('plies')!=len(moves):return None
    p=positions.get(len(moves),{})
    if 'prediction' not in p or 'reveal' in p or 'unresolved' in p:return None
    last_snap=None; anchor=None
    for e in rows:
        if e.get('type')=='snapshot':last_snap=epoch(e.get('received_utc') or e.get('utc'))
        elif e.get('type') in ('reveal','skipped_already_received') and e.get('ply')==len(moves)-1 and anchor is None:
            anchor=last_snap
    fresh=epoch(snap.get('received_utc'))
    if anchor is None or fresh is None or fresh<anchor:return None
    side='white' if len(moves)%2==0 else 'black'
    base=clocks.get(side)
    if not isinstance(base,(int,float)) or not math.isfinite(base) or base<0:return None
    poll=config.get('poll_seconds',15)
    if not isinstance(poll,(int,float)) or not math.isfinite(poll):poll=15
    return {'ply':len(moves),'side':side,'anchor_epoch':anchor,'last_snapshot_epoch':fresh,
            'stale_after_seconds':max(45,3*poll),'clocks':dict(clocks)}

def clock_self_test():
    rows=[{'type':'snapshot','received_utc':'2026-12-02T12:00:00Z'}, {'type':'skipped_already_received','ply':0}, {'type':'snapshot','received_utc':'2026-12-02T12:00:15Z'}]
    cfg={'mode':'live','poll_seconds':15}; snap={'plies':1,'result':'*','received_utc':'2026-12-02T12:00:15Z'}; clocks={'white':7100,'black':7150}; pos={1:{'prediction':{}}}
    c=live_clock_state(rows,cfg,None,['e2e4'],clocks,snap,pos)
    assert c['side']=='black' and c['last_snapshot_epoch']-c['anchor_epoch']==15 and c['clocks']['black']==7150
    assert live_clock_state(rows,cfg,{'status':'finished'},['e2e4'],clocks,snap,pos) is None
    assert live_clock_state(rows,cfg,None,['e2e4'],clocks,{**snap,'plies':2},pos) is None
    assert live_clock_state(rows,{**cfg,'mode':'simulation'},None,['e2e4'],clocks,snap,pos) is None
    assert live_clock_state(rows,cfg,None,['e2e4'],{'black':None},snap,pos) is None
    assert live_clock_state(rows,cfg,None,['e2e4'],clocks,{**snap,'result':'1-0'},pos) is None
    print('Live clock anchor, stale threshold, replay and finish safeguards passed')

def build_state(path):
    import chess
    rows,errors=read_events(path)
    config={}; context={}; players={}; positions={}; skipped=[]; received=0; notices=[]; observed={}
    types={'prediction':'prediction','reveal':'reveal','risk_forecast':'risk','risk_reveal':'risk_reveal','context_forecast':'context','context_reveal':'context_reveal','unresolved_prediction':'unresolved'}
    for e in rows:
        t=e.get('type'); ply=e.get('ply')
        if t=='config':config=e
        elif t=='context_config':context=e
        elif t=='game_start':players=e
        elif t in types and isinstance(ply,int):positions.setdefault(ply,{'ply':ply})[types[t]]=e
        elif t=='skipped_already_received':skipped.append(e)
        elif 'error' in str(t) or 'correction' in str(t):notices.append(e)
        if t in ('simulated_snapshot','feed_snapshot','snapshot') and isinstance(e.get('plies'),int):received=max(received,e['plies'])
        if t in ('reveal','skipped_already_received') and isinstance(ply,int):
            received=max(received,ply+1);observed[ply]=e
    # Reconstruct from committed moves, never use a future move to generate a forecast.
    board=chess.Board(); moves=[]
    while len(moves) in observed:
        e=observed[len(moves)]
        try:
            m=chess.Move.from_uci(e['actual_uci'])
            if m not in board.legal_moves:break
            board.push(m);moves.append(m.uci())
        except (KeyError,ValueError):break
    if len(moves)!=len(observed):notices.append({'type':'history_gap_or_illegal_move'})
    recovered,snap=snapshot_clocks(path,rows,players,config,moves)
    board=chess.Board(); clocks={'white':None,'black':None}
    for i in range(len(moves)+1):
        side='white' if board.turn else 'black';other='black' if board.turn else 'white'
        p=positions.get(i);e=observed.get(i)
        if p is not None and 'prediction' in p:
            p['pre_move_clocks']=dict(clocks)
            p['pre_move_clocks'][side]=p['prediction'].get('last_own_clock_seconds')
            if p['prediction'].get('fen') and p['prediction']['fen']!=board.fen():
                notices.append({'type':'history_fen_mismatch','ply':i})
        if i==len(moves):break
        m=chess.Move.from_uci(moves[i]);san=board.san(m)
        if e.get('type')=='skipped_already_received' and not (p and 'prediction' in p):
            positions[i]={'ply':i,'historical_only':True,'observed_move':{**e,'actual_san':san},'pre_move_clocks':dict(clocks),
                'prediction':{'ply':i,'fen':board.fen(),'player':players.get(side,e.get('player')),'active':False,'candidates':[]}}
        val=e.get('post_move_clock_seconds')
        if val is None:val=recovered.get(i)
        clocks[side]=val
        board.push(m)
    report=None
    rp=path.parent/'live_report.json'
    if rp.exists():
        try:report=json.loads(rp.read_text(encoding='utf-8'))
        except (ValueError,OSError): pass
    current_clocks=dict(clocks)
    if snap.get('plies')==len(moves):
        for i in range(max(0,len(moves)-2),len(moves)):
            if i in recovered:current_clocks['white' if i%2==0 else 'black']=recovered[i]
    live_clock=live_clock_state(rows,config,report,moves,current_clocks,snap,positions)
    return {'live_clock':live_clock,'config':config,'context_config':context,'players':players,'positions':[p for _,p in sorted(positions.items()) if 'prediction' in p], 'skipped':skipped,'received':received,'notices':notices[-10:],'malformed_lines':errors,'report':report}

HTML=r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ChessPredictor | Match intelligence</title>
<style>
:root{color-scheme:dark;--bg:#10151b;--panel:#19212a;--line:#303b46;--muted:#a1aebb;--fg:#f0f3f5;--green:#81c5a5;--gold:#efc17c}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif}main{max-width:1450px;margin:auto;padding:24px}header{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}h1{font-size:27px;letter-spacing:-.8px;margin:0}h2{font-size:15px;margin:0 0 12px}p{margin:6px 0}.muted,small{color:var(--muted)}.eyebrow{font-size:11px;letter-spacing:1.7px;text-transform:uppercase;color:var(--green)}.panel{border:1px solid var(--line);background:var(--panel);border-radius:14px;padding:17px;min-width:0}.layout{display:grid;grid-template-columns:minmax(300px,1fr) minmax(420px,1.3fr);gap:16px;margin-top:16px}.stack{display:grid;gap:16px;align-content:start}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:16px}.stat b{font-size:25px;display:block;font-variant-numeric:tabular-nums}.row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}.board{display:grid;grid-template-columns:repeat(8,1fr);aspect-ratio:1;max-width:560px;margin:12px auto;position:relative;border-radius:5px;overflow:hidden}.sq{position:relative;display:grid;place-items:center;aspect-ratio:1;line-height:1;color:#141c22}.light{background:#e5d9bd}.dark{background:#8c9d82}.from,.to{box-shadow:inset 0 0 0 4px #e7bc57}.piece{font-family:'Segoe UI Symbol','DejaVu Sans',serif;font-size:clamp(22px,4vw,55px);text-shadow:0 1px 1px #000}.white{color:#fffdf2;text-shadow:0 1px 2px #111,-1px -1px 1px #222}.coord{position:absolute;font:10px system-ui;left:3px;top:2px;color:#26362c}.file{left:auto;right:3px;top:auto;bottom:2px}button,select{font:inherit;color:var(--fg);background:#252f3a;border:1px solid #465460;border-radius:7px;padding:8px 10px}button{cursor:pointer}button:hover{border-color:var(--green)}button:disabled{opacity:.4;cursor:default}input[type=range]{width:100%;accent-color:var(--green)}select{max-width:100%}table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}th,td{padding:7px 5px;border-bottom:1px solid var(--line);text-align:right}th{font-weight:500;color:var(--muted)}th:first-child,td:first-child{text-align:left}.actual{color:var(--green)}.bar{height:7px;border-radius:5px;background:#323d48;overflow:hidden;margin-top:3px}.fill{height:100%;background:var(--green)}.triple{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.triple div{background:#111920;padding:10px;border-radius:8px}.triple b{font-size:21px;display:block}.tag{font-size:12px;padding:4px 9px;border-radius:99px;border:1px solid var(--line);color:var(--gold)}.line{font-family:ui-monospace,monospace;font-size:12px;overflow-wrap:anywhere}.warning{color:var(--gold)}.moves{display:flex;gap:5px;flex-wrap:wrap;max-height:150px;overflow:auto}.moves button{padding:3px 7px;font-size:12px}.moves .selected{border-color:var(--green);background:#28483d}#status{font-size:12px;color:var(--muted)}.scroll{max-height:310px;overflow:auto}.clock{font-variant-numeric:tabular-nums;font-size:26px;font-weight:650;padding:3px 9px;border-radius:6px;background:#111920}.clock.running{color:#81c5a5;box-shadow:0 0 0 1px #81c5a5}.clock.stale{color:#efc17c}svg{width:100%;height:auto}.notes{font-size:12px;color:var(--muted)}@media(max-width:900px){.layout{grid-template-columns:1fr}.piece{font-size:clamp(28px,8vw,56px)}.stats{grid-template-columns:repeat(2,1fr)}}
</style></head><body><main><header><div><div class="eyebrow">Local spectator workspace</div><h1>ChessPredictor</h1><p class="muted">World championship · move intelligence</p></div><div><select id="runs" aria-label="Session"></select><div id="status">Connecting…</div></div></header><div id="banner" class="panel" style="margin-top:15px"></div><div class="stats" id="stats"></div><div class="layout"><section class="stack"><div class="panel"><div class="row"><h2 id="position">Position</h2><span class="tag" id="phase">Waiting</span></div><div id="black"></div><div class="board" id="board" aria-label="Board before predicted move"></div><div id="white"></div><p id="actual"></p><div class="row"><button id="prev">Previous</button><button id="next">Next</button><button id="latest">Follow latest</button></div><input id="slider" aria-label="Review position" type="range" min="0" value="0"><div class="moves" id="moves"></div><p class="notes">Board shows the position before the selected move. Gold outlines show the primary prediction, or the actual move for historical entries (H). Historical moves are not scored.</p></div><div class="panel"><h2>Time-control context</h2><div id="clock"></div></div><div class="panel"><h2>Human game outcome estimate</h2><div id="outcome"></div><p class="notes">Trained on historical game results; calibration not established independently.</p></div><div class="panel"><h2>Championship scenarios</h2><div id="match"></div><p class="notes">Assumed future game probabilities, not learned title forecasts. Tiebreak victory assumed 50% each.</p></div></section><section class="stack"><div class="panel"><div class="row"><h2>Ranked legal moves</h2><select id="model" aria-label="Rank by model"><option value="v1">V1 · primary</option><option value="adaptive">Adaptive</option><option value="dsc">DSC</option><option value="clock">Clock challenger</option><option value="match">Match scenario</option></select></div><div id="candidates" class="scroll"></div><p class="notes">Probability of selecting a move, not probability of winning. Engine evaluations and risk labels are separate.</p></div><div class="panel"><h2>Move details</h2><div id="details"></div></div><div class="panel"><h2>Risk of next move · V1</h2><div id="risk"></div><p class="notes">Experimental expected-score-loss thresholds: 10%, 20%, 30%. Categories overlap.</p></div><div class="panel"><h2>Active prediction performance</h2><div id="performance"></div><div id="trend"></div><p class="notes">Only scored active predictions up to the selected position; skipped and opening-shadow moves excluded. Compared models may have different coverage.</p></div><div class="panel"><h2>Adaptive learning</h2><div id="learning"></div></div></section></div><p class="notes">Public broadcast may lag behind the actual board. Running clocks are local estimates from the latest verified PGN clock tags and receipt time, not an official live clock. This dashboard reads journal files only and never connects to a player or submits moves. Spectator use only.</p></main>
<script>
const $=id=>document.getElementById(id),esc=s=>String(s??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=v=>Number.isFinite(v)?(v*100).toFixed(2)+'%':'—',num=(v,d=2)=>Number.isFinite(v)?v.toFixed(d):'—',time=v=>Number.isFinite(v)?[Math.floor(v/3600),Math.floor(v/60)%60,Math.floor(v)%60].map(x=>String(x).padStart(2,'0')).join(':'):'Unknown';
const name=x=>({gukesh:'Gukesh',sindarov:'Sindarov'}[x]||x||'Unknown');let state=null,selected=0,follow=true,run=new URLSearchParams(location.search).get('run')||'',detail='',busy=false,version='';
function board(fen,uci){let arr=[];for(const c of fen.split(' ')[0]){if(c==='/')continue;if(/[1-8]/.test(c))arr.push(...Array(Number(c)).fill(''));else arr.push(c)}const g={K:'♔',Q:'♕',R:'♖',B:'♗',N:'♘',P:'♙',k:'♚',q:'♛',r:'♜',b:'♝',n:'♞',p:'♟︎'};if(arr.length!==64){$('board').textContent='Invalid FEN';return} $('board').innerHTML=arr.map((p,i)=>{let file='abcdefgh'[i%8],rank=8-Math.floor(i/8),sq=file+rank;return `<div class="sq ${(i%8+Math.floor(i/8))%2?'dark':'light'} ${uci?.slice(0,2)===sq?'from':''} ${uci?.slice(2,4)===sq?'to':''}">${i%8===0?`<span class="coord">${rank}</span>`:''}${rank===1?`<span class="coord file">${file}</span>`:''}<span class="piece ${p&&p===p.toUpperCase()?'white':''}">${g[p]||''}</span></div>`}).join('')}
function triples(labels,vals,fmt=pct){return `<div class="triple">${labels.map((l,i)=>`<div><small>${esc(l)}</small><b>${fmt(vals?.[i])}</b></div>`).join('')}</div>`}
function perf(rows){let models=[['V1','v1'],['DSC','dsc'],['Adaptive','adaptive'],['Clock','clock'],['Match scenario','match_scenario']];let html='<table><thead><tr><th>Model</th><th>N</th><th>Top 1</th><th>Top 3</th><th>Top 5</th><th>Loss</th></tr></thead><tbody>';for(const [label,key] of models){let q=rows.map(p=>p.reveal?.active?(p.reveal[key]||p.context_reveal?.[key]):null).filter(Boolean),n=q.length;html+=`<tr><td>${label}</td><td>${n}</td><td>${pct(n?q.filter(x=>x.rank===1).length/n:NaN)}</td><td>${pct(n?q.filter(x=>x.rank<=3).length/n:NaN)}</td><td>${pct(n?q.filter(x=>x.rank<=5).length/n:NaN)}</td><td>${num(n?q.reduce((a,b)=>a+b.log_loss,0)/n:NaN,3)}</td></tr>`}return html+'</tbody></table>'}
function clockDisplay(p, side, live, now){
  const recorded=p?.pre_move_clocks?.[side];
  if(!live)return {value:recorded,label:'Last recorded clock · '+side,mode:''};
  const base=live.clocks?.[side];
  if(side!==live.side)return {value:base,label:'Last recorded clock · waiting',mode:''};
  if(!Number.isFinite(base))return {value:base,label:'No recorded clock available',mode:''};
  const cutoff=live.last_snapshot_epoch+live.stale_after_seconds;
  const stale=now>cutoff;
  const remaining=Math.max(0,base-Math.max(0,Math.min(now,cutoff)-live.anchor_epoch));
  return {value:remaining,label:stale?'Feed stale · estimate paused':remaining<=0?'Estimate at zero · awaiting official update':'Estimated running clock · public feed',mode:stale?'stale':'running'};
}
function tickClocks(){
  const p=state?.positions?.[selected];if(!p)return;
  const lc=state.live_clock;
  const live=follow&&selected===state.positions.length-1&&lc?.ply===p.ply&&!p.reveal&&!p.unresolved&&!p.historical_only?lc:null;
  for(const side of ['white','black']){
    const d=clockDisplay(p,side,live,Date.now()/1000),el=$(side+'-clock-value'),label=$(side+'-clock-label');
    if(el){el.textContent=time(d.value);el.className='clock '+d.mode;}
    if(label)label.textContent=d.label;
  }
}
function render(){if(!state)return;let ps=state.positions;if(!ps.length){$('banner').textContent='Waiting for first prediction.';return}selected=Math.min(Math.max(selected,0),ps.length-1);let p=ps[selected],a=p.prediction,r=p.reveal,c=p.context||{},risk=p.risk||{},cl=c.clock_context||{},cfg=state.config,players=state.players,active=ps.filter(x=>x.reveal?.active),history=ps.slice(0,selected+1),score=c.score_before_gukesh_sindarov||state.context_config.score_before;
$('banner').innerHTML=`<div class="row"><strong>Game ${esc(cfg.round)} · ${esc(cfg.mode==='simulation'?'SIMULATED REPLAY':'PUBLIC FEED SESSION')}</strong><span class="tag">${esc(state.report?.status||'Journal open')}</span></div><p class="muted">Gukesh ${esc(score?.[0])} – ${esc(score?.[1])} Sindarov before game · ${state.malformed_lines.length?'Malformed journal lines detected · ':''}${state.notices.length?'Journal notices present · ':''}V1 primary; other models experimental.</p>`;
$('stats').innerHTML=[['Moves received',state.received],['Scored moves',ps.filter(x=>x.reveal).length],['Active exact matches',pct(active.length?active.filter(x=>x.reveal.v1.rank===1).length/active.length:NaN)],['Skipped',state.skipped.length]].map(([l,v])=>`<div class="panel stat"><small>${l}</small><b>${v}</b></div>`).join('');
let white=a.fen.split(' ')[1]==='w',move=Math.floor(a.ply/2)+1,top=[...a.candidates].sort((a,b)=>b.v1-a.v1)[0];$('position').textContent=`${move}${white?'.':'...'} ${name(a.player)} · before move`;$('phase').textContent=p.historical_only?'Historical · not scored':a.active?'Predicting':'Opening observation';board(a.fen,p.historical_only?p.observed_move.actual_uci:top?.uci);
for(const side of ['white','black']){let pl=players[side];$(side).innerHTML=`<div class="row"><strong>${side==='white'?'♔':'♚'} ${esc(name(pl))}</strong><span class="clock" id="${side}-clock-value"></span></div><small id="${side}-clock-label"></small>`}tickClocks();
$('actual').innerHTML=p.historical_only?`<span class="actual">Played ${esc(p.observed_move.actual_san)}</span> · already received; no live forecast`:r?`<span class="actual">Played ${esc(r.actual_san)} · V1 rank ${esc(r.v1.rank)}</span> · reward ${num(r.v1.reward,3)}`:p.unresolved?'Unresolved forecast':'Awaiting observed move';$('slider').max=ps.length-1;$('slider').value=selected;$('prev').disabled=selected===0;$('next').disabled=selected===ps.length-1;$('latest').textContent=follow?'Following latest':'Follow latest';$('moves').innerHTML=ps.map((x,i)=>`<button data-i="${i}" class="${i===selected?'selected':''}">${Math.floor(x.ply/2)+1}${x.ply%2?'…':'.'} ${esc(x.reveal?.actual_san||x.observed_move?.actual_san||'?')}${x.historical_only?' · H':''}</button>`).join('');
$('clock').innerHTML=Object.keys(cl).length?triples(['Moves to control','Budget per move','Next bonus'],[cl.remaining,cl.budget,cl.next_grant],v=>Number.isFinite(v)?num(v,0):'—')+`<p class="muted">Budget and bonus in seconds. Increment: ${esc(cl.increment)} s · ${cl.stage_clock_usable?'clock usable for stage estimate':'clock uncertain'}</p><p>Deadline pressure feature: ${pct(cl.urgency)} · policy entropy: ${num(cl.entropy,3)}</p>`:'Not available for this position.';
$('outcome').innerHTML=c.human_white_draw_black?triples(['White wins','Draw','Black wins'],c.human_white_draw_black):'Not available for this position.';
$('match').innerHTML=c.match_scenarios?'<table><thead><tr><th>Scenario</th><th>Gukesh wins</th><th>Tiebreak</th><th>Sindarov wins</th></tr></thead><tbody>'+Object.entries(c.match_scenarios).map(([k,v])=>`<tr><td>${esc(k.replaceAll('_',' '))}</td>${v.map(x=>`<td>${pct(x)}</td>`).join('')}</tr>`).join('')+'</tbody></table>':'Not available for this position.';
let model=$('model').value,clockMap=new Map((c.clock_candidates||[]).map(x=>[x.uci,x.probability])),matchMap=new Map((c.match_policy_sensitivity?.candidates||[]).map(x=>[x.uci,x.scenario_probability])),riskMap=new Map((risk.candidates||[]).map(x=>[x.uci,x]));let get=x=>model==='clock'?clockMap.get(x.uci):model==='match'?matchMap.get(x.uci):x[model];let cs=a.candidates.filter(x=>Number.isFinite(get(x))).sort((a,b)=>get(b)-get(a));if(!cs.some(x=>x.uci===detail))detail=cs[0]?.uci||'';
$('candidates').innerHTML=cs.length?'<table><thead><tr><th>Move / rank</th><th>Selected model</th><th>Engine eval*</th><th>Category</th></tr></thead><tbody>'+cs.map((x,i)=>{let z=riskMap.get(x.uci);return `<tr><td><button data-uci="${esc(x.uci)}" class="${r?.actual_uci===x.uci?'actual':''}">${i+1}. ${esc(x.san)}</button></td><td>${pct(get(x))}<div class="bar"><div class="fill" style="width:${get(x)*100}%"></div></div></td><td>${z?(z.mate_in!==null&&z.mate_in!==undefined?'M'+esc(z.mate_in):num(z.cp/100)): '—'}</td><td>${esc(z?.risk_category?.replaceAll('_',' '))}</td></tr>`}).join('')+'</tbody></table><small>* Engine evaluation from mover perspective.</small>':(p.historical_only?'Historical move: no forecast was committed before receipt.':'This model has no forecast for this position.');
let z=riskMap.get(detail),base=a.candidates.find(x=>x.uci===detail);$('details').innerHTML=base?`<strong>${esc(base.san)}</strong><p>V1 ${pct(base.v1)} · DSC ${pct(base.dsc)} · Adaptive ${pct(base.adaptive)}</p>${z?`<p>${(z.board_facts||[]).map(esc).join(' · ')}</p><p class="line">${esc((z.pv_san||[]).join(' '))}</p><small>Hypothetical engine continuation, not verified player intention.</small>`:'<p class="muted">No deeper risk analysis for this position.</p>'}`:'Select a candidate.';
let rm=risk.metrics?.v1?.risk_mass;$('risk').innerHTML=rm?triples(['Inaccuracy+','Mistake+','Blunder'],[rm.inaccuracy_or_worse,rm.mistake_or_worse,rm.blunder])+`<p class="muted">Observed category: ${esc(p.risk_reveal?.actual_category||'Pending')}</p>`:'Not available for this position.';
$('performance').innerHTML=perf(history);let h=history.filter(x=>x.reveal?.active),cum=0;let pts=h.map((x,i)=>{cum+=x.reveal.v1.rank===1?1:0;return `${10+(i/Math.max(1,h.length-1))*480},${110-(cum/(i+1))*100}`});$('trend').innerHTML=h.length?`<svg viewBox="0 0 500 120" role="img" aria-label="Cumulative V1 top-one accuracy"><path d="M10 10 V110 H490" stroke="#586675" fill="none"/><polyline points="${pts.join(' ')}" fill="none" stroke="#81c5a5" stroke-width="2"/></svg><small>V1 cumulative top-one accuracy · 0–100%</small>`:'';
$('learning').innerHTML=p.historical_only?'Not scored; no adaptive weight update.':`<p>${esc(name(a.player))} · V1 mixture weight before prediction: <strong>${pct(a.v1_weight)}</strong></p><p>After reveal: ${pct(r?.updated_v1_weight)} · reciprocal rank reward: ${num(r?.adaptive?.reward,3)}</p><small>Weight updates occur after revealed moves; not neural retraining. Resets each game.</small>`;
}
function choose(i){follow=false;selected=i;detail='';render()}
$('prev').onclick=()=>choose(selected-1);$('next').onclick=()=>choose(selected+1);$('latest').onclick=()=>{follow=true;selected=(state?.positions.length||1)-1;detail='';render()};$('slider').oninput=e=>choose(Number(e.target.value));$('model').onchange=()=>{detail='';render()};$('moves').onclick=e=>{if(e.target.dataset.i!==undefined)choose(Number(e.target.dataset.i))};$('candidates').onclick=e=>{if(e.target.dataset.uci){detail=e.target.dataset.uci;render()}};$('runs').onchange=e=>{run=e.target.value;follow=true;version='';refresh()};
async function refresh(){if(busy)return;busy=true;try{let list=await fetch('/api/runs',{cache:'no-store'}).then(x=>x.json());if(!list.length){$('status').textContent='No unified journals yet';return}if(!run||!list.includes(run)){run=list[0];version=''}if(Array.from($('runs').options).map(x=>x.value).join('|')!==list.join('|'))$('runs').innerHTML=list.map(x=>`<option value="${esc(x)}">${esc(x)}</option>`).join('');$('runs').value=run;let res=await fetch('/api/state?run='+encodeURIComponent(run),{headers:version?{'If-None-Match':version}:{},cache:'no-store'});if(res.status!==304){if(!res.ok)throw Error(await res.text());let oldPly=state?.positions[selected]?.ply;state=await res.json();version=res.headers.get('ETag')||'';if(follow)selected=state.positions.length-1;else {let i=state.positions.findIndex(x=>x.ply===oldPly);if(i>=0)selected=i}render()}$('status').textContent='Local journal refreshed '+new Date().toLocaleTimeString()}catch(e){$('status').textContent='Read error: '+e.message}finally{busy=false}}refresh();setInterval(refresh,2000);setInterval(tickClocks,250);
</script></body></html>'''

def journal_runs(root, selected=None):
    if selected is not None:
        return {selected.parent.name or 'selected': selected.resolve()}
    def priority(path):
        name = path.parent.name
        return (name.startswith('live_'), name.startswith('simulation_'), name)
    return {path.parent.name: path for path in sorted(root.glob('*/events.jsonl'), key=priority, reverse=True)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=8765);p.add_argument('--journal',type=Path);p.add_argument('--no-browser',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--clock-test',action='store_true');args=p.parse_args()
    if args.clock_test:clock_self_test();return
    if args.self_test:
        clock_self_test()
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'events.jsonl';f.write_bytes(b'{"type":"game_start","white":"gukesh","black":"sindarov"}\n{"type":"skipped_already_received","ply":0,"player":"gukesh","actual_uci":"e2e4"}\n{"type":"skipped_already_received","ply":1,"player":"sindarov","actual_uci":"e7e5"}\n{"type":"prediction","ply":2,"last_own_clock_seconds":7080}\n{"type":');s=build_state(f);assert len(s['positions'])==3 and s['received']==2 and not s['malformed_lines'];assert s['positions'][0]['observed_move']['actual_san']=='e4' and s['positions'][1]['observed_move']['actual_san']=='e5';assert all(p.get('historical_only') and 'reveal' not in p for p in s['positions'][:2]);assert s['positions'][2]['pre_move_clocks']['white']==7080
        if args.journal:
            s=build_state(args.journal);print('Journal:',sum(not p.get('historical_only') for p in s['positions']),'predictions;',sum('reveal' in p for p in s['positions']),'reveals;',len(s['skipped']),'skipped')
        print('Dashboard journal parser self-tests passed');return
    def runs():
        return journal_runs(ROOT, args.journal)
    class Handler(BaseHTTPRequestHandler):
        def send(self,data,kind,status=200,etag=None):
            self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-cache');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Length',str(len(data)))
            if etag:self.send_header('ETag',etag)
            self.end_headers();self.wfile.write(data)
        def do_GET(self):
            u=urlsplit(self.path)
            try:
                if u.path=='/':return self.send(HTML.encode(),'text/html; charset=utf-8')
                if u.path=='/api/runs':return self.send(json.dumps(list(runs())).encode(),'application/json')
                if u.path=='/api/state':
                    path=runs().get(parse_qs(u.query).get('run',[''])[0]);
                    if path is None:return self.send(b'Unknown session','text/plain',404)
                    st=path.stat();rp=path.parent/'live_report.json';rst=rp.stat().st_mtime_ns if rp.exists() else 0;tag=f'"{st.st_mtime_ns}-{st.st_size}-{rst}"'
                    if self.headers.get('If-None-Match')==tag:return self.send(b'','application/json',304,tag)
                    return self.send(json.dumps(build_state(path),allow_nan=False).encode(),'application/json',etag=tag)
                return self.send(b'Not found','text/plain',404)
            except (OSError,ValueError) as e:return self.send(str(e).encode(),'text/plain',500)
        def log_message(self,*args):pass
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        url=f'http://127.0.0.1:{server.server_port}/';print('Dashboard:',url,flush=True);print('Read-only; Ctrl+C to stop. Start predictor separately.',flush=True)
        if not args.no_browser: threading.Thread(target=webbrowser.open,args=(url,),daemon=True).start()
        try:server.serve_forever()
        except KeyboardInterrupt:pass
if __name__=='__main__':main()
