"""Smoke-test DSC on the exact Stockfish sample, using only pre-move history."""
import argparse
import json
import math
import time
from pathlib import Path
from collections.abc import Mapping
import chess
import torch
from chessds_dsc import DSC

ROOT = Path('data/prepared/v2_review')
ENGINE = Path('data/engine')


def probabilities(moves):
    result = {}
    entries = moves.items() if isinstance(moves, Mapping) else moves
    for item in entries:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            move, prob = item
        elif isinstance(item, Mapping):
            move = item.get('uci', item.get('move'))
            prob = item.get('probability', item.get('prob', item.get('p')))
        else:
            move = getattr(item, 'uci', None) or getattr(item, 'move', None)
            prob = getattr(item, 'probability', None)
            if prob is None: prob = getattr(item, 'prob', getattr(item, 'p', None))
        if callable(move): move = move()
        if isinstance(move, chess.Move): move = move.uci()
        if move is None or prob is None:
            raise TypeError(f'Unsupported DSC move output: {item!r}')
        move, prob = str(move), float(prob)
        if move in result or not math.isfinite(prob) or prob < 0:
            raise ValueError(f'Invalid probability entry {move}: {prob}')
        result[move] = prob
    return result


def rating(value):
    try:
        r = int(value)
        return r if 1000 <= r <= 3000 else None
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default='dsc-150m', choices=['dsc-23m','dsc-79m','dsc-150m'])
    ap.add_argument('--device', default='cuda', choices=['cuda','cpu'])
    args = ap.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable; use --device cpu to diagnose.')
    stock = json.loads((ENGINE/'stockfish_smoke.json').read_text(encoding='utf-8'))
    games = {g['game_id']:g for g in map(json.loads,(ROOT/'classical_historical.jsonl').read_text(encoding='utf-8-sig').splitlines())}
    print('Loading', args.model, 'on', args.device, flush=True)
    model = DSC.load(args.model, device=args.device)
    rows = []
    if args.device == 'cuda': torch.cuda.reset_peak_memory_stats()
    for ref in stock['records']:
        g = games[ref['game_id']]
        board = chess.Board()
        for uci in g['moves_uci'][:ref['ply']]: board.push_uci(uci)
        if board.fen() != ref['fen']: raise ValueError('Position mismatch')
        kw = {k:v for k,v in [('white_elo',rating(g.get('white_elo'))),('black_elo',rating(g.get('black_elo')))] if v is not None}
        if args.device == 'cuda': torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            pred = model.predict(board, rating_system='fide',time_control='classical',venue='otb',use_history=True,**kw)
        if args.device == 'cuda': torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        p = probabilities(pred.moves)
        legal = {m.uci() for m in board.legal_moves}
        if set(p) != legal: raise ValueError(f'Policy does not cover all legal moves: missing={legal-set(p)}, extra={set(p)-legal}')
        if not math.isclose(sum(p.values()),1.0,rel_tol=1e-4,abs_tol=1e-4): raise ValueError(f'Probability sum {sum(p.values())}')
        ranked = sorted(p,key=lambda m:(-p[m],m))
        actual = ref['actual_uci']
        if actual != g['moves_uci'][ref['ply']]: raise ValueError('Label mismatch')
        rank = ranked.index(actual)+1
        rows.append({'game_id':ref['game_id'],'player':ref['player'],'ply':ref['ply'],'fen':board.fen(),'ratings_supplied':kw,'actual_uci':actual,'rank':rank,'actual_probability':p[actual],'analysis_seconds':elapsed,'candidates':[{'uci':m,'san':board.san(chess.Move.from_uci(m)),'probability':p[m]} for m in ranked]})
        print(f'{ref["player"]} ply {ref["ply"]}: {rows[-1]["candidates"][0]["san"]} | actual {board.san(chess.Move.from_uci(actual))} | rank {rank} | {elapsed:.3f}s',flush=True)
    n = len(rows)
    report = {'model':args.model,'device':args.device,'torch_version':torch.__version__,'positions':n,'top1_hits':sum(r['rank']==1 for r in rows),'top3_hits':sum(r['rank']<=3 for r in rows),'top5_hits':sum(r['rank']<=5 for r in rows),'mean_reciprocal_rank':sum(1/r['rank'] for r in rows)/n,'log_loss':-sum(math.log(max(1e-30,r['actual_probability'])) for r in rows)/n,'mean_analysis_seconds':sum(r['analysis_seconds'] for r in rows)/n,'peak_torch_allocated_mib':torch.cuda.max_memory_allocated()/2**20 if args.device=='cuda' else None,'warning':'Integration only; four historical games may overlap pretrained training data. No player personalization or tournament conditioning. First inference includes warmup. WDL not used.','records':rows}
    out=ENGINE/f'{args.model}_smoke.json'
    out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2)); print('Output:',out)

if __name__=='__main__': main()
