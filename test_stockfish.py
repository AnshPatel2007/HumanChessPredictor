"""Stockfish integration smoke test; uses historical candidate games only.
Run from project root with the project's virtual environment active.
This is an in-sample plumbing test, not a model accuracy benchmark.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
import chess
import chess.engine

HIST = Path('data/prepared/v2_review/classical_historical.jsonl')
OUT = Path('data/engine/stockfish_smoke.json')
TARGETS = ('gukesh', 'sindarov')


def locate(explicit):
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f'Engine not found: {p}')
        return p.resolve()
    p = shutil.which('stockfish')
    if p:
        return Path(p).resolve()
    options = sorted(Path('engines/stockfish').rglob('stockfish*.exe'))
    if len(options) == 1:
        return options[0].resolve()
    raise SystemExit('Expected one Stockfish executable under engines/stockfish. Use --engine PATH if needed. Found: ' + str(options))


def analyze(engine, board, nodes, count=5):
    infos = engine.analyse(board, chess.engine.Limit(nodes=nodes), multipv=min(count, board.legal_moves.count()))
    out = []
    for info in infos:
        move = info['pv'][0]
        assert move in board.legal_moves
        score = info['score'].pov(board.turn)
        wdl = info.get('wdl')
        if wdl is not None:
            wdl = wdl.pov(board.turn)
        out.append({'uci': move.uci(), 'san': board.san(move), 'centipawns': score.score(), 'mate_in': score.mate(), 'wdl_engine_per_mille': list(wdl) if wdl is not None else None, 'depth': info.get('depth'), 'nodes': info.get('nodes'), 'pv_uci': [m.uci() for m in info['pv']]})
    assert len({m['uci'] for m in out}) == len(out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine')
    p.add_argument('--nodes', type=int, default=50000)
    args = p.parse_args()
    if args.nodes < 1000:
        p.error('--nodes must be at least 1000')
    path = locate(args.engine)
    if not HIST.is_file():
        raise SystemExit(f'Missing {HIST}. Run prepare_dataset_v2.py first.')
    games = [json.loads(line) for line in HIST.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    chosen = {}
    for target in TARGETS:
        # Deterministic sample, at most 2 games per player, no validation/holdout data.
        chosen[target] = [g for g in sorted(games,key=lambda g:g['game_id']) if target in (g['white_id'],g['black_id']) and len(g['moves_uci']) >= 32][:2]
        if len(chosen[target]) != 2:
            raise SystemExit(f'Insufficient historical sample for {target}')
    rows = []
    started = time.perf_counter()
    with chess.engine.SimpleEngine.popen_uci(str(path), timeout=60) as engine:
        cfg = {k:v for k,v in {'Threads':4,'Hash':256,'UCI_ShowWDL':True}.items() if k in engine.options}
        engine.configure(cfg)
        engine.ping()
        identity = dict(engine.id)
        print('Engine:', identity.get('name'), '| settings:', cfg, flush=True)
        for target, selected in chosen.items():
            for g in selected:
                board = chess.Board()
                seen_clocks = {chess.WHITE:None,chess.BLACK:None}
                moves = g['moves_uci']
                clocks = g['post_move_clock_seconds']
                if len(moves)!=len(clocks):
                    raise ValueError('Clock/move length mismatch: '+g['game_id'])
                sampled=0
                for ply, uci in enumerate(moves):
                    side = 'white' if board.turn else 'black'
                    if ply>=16 and g[side+'_id']==target and sampled<6 and (ply-16)//2 % 4 == 0:
                        before=time.perf_counter()
                        candidates = analyze(engine,board,args.nodes)
                        elapsed = time.perf_counter()-before
                        # Actual move is used only after search returns, to score the baseline.
                        rank = next((i for i,m in enumerate(candidates,1) if m['uci']==uci),None)
                        row={'game_id':g['game_id'],'player':target,'ply':ply,'fen':board.fen(),'legal_move_count':board.legal_moves.count(),'last_observed_own_clock_seconds':seen_clocks[board.turn],'last_observed_opponent_clock_seconds':seen_clocks[not board.turn],'candidates':candidates,'actual_uci':uci,'rank_if_in_top5':rank,'analysis_seconds':round(elapsed,4)}
                        rows.append(row); sampled+=1
                        print(f'{target} ply {ply}: {candidates[0]["san"]} | actual {board.san(chess.Move.from_uci(uci))} | rank {rank or ">5"} | {elapsed:.2f}s',flush=True)
                    move = chess.Move.from_uci(uci)
                    if move not in board.legal_moves:
                        raise ValueError(f'Illegal move {uci} in {g["game_id"]}')
                    # Never expose the current move's post-move clock to that prediction.
                    seen_clocks[board.turn]=clocks[ply]
                    board.push(move)
                    if sampled>=6: break
    if not rows:
        raise SystemExit('No positions were analyzed.')
    n=len(rows)
    report={'engine':identity,'engine_sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),'settings':cfg,'nodes_budget_per_search':args.nodes,'positions':n,'top1_hits':sum(r['rank_if_in_top5']==1 for r in rows),'top3_hits':sum(r['rank_if_in_top5'] in (1,2,3) for r in rows),'top5_hits':sum(r['rank_if_in_top5'] is not None for r in rows),'mean_analysis_seconds':sum(r['analysis_seconds'] for r in rows)/n,'wall_seconds':round(time.perf_counter()-started,3),'warning':'Historical smoke test only; selected small sample is not a clean or representative benchmark. Engine WDL is not a personalized human outcome probability. Last observed clocks can be stale or missing; no time-control adjustment yet. No model trained.', 'records':rows}
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2));print('Output:',OUT)

if __name__=='__main__':
    main()
