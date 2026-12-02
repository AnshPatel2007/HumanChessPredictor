from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from datetime import timedelta
from itertools import cycle, islice, product
from queue import Queue
from time import perf_counter

import chess.engine
import numpy as np
from scipy.stats import rankdata

from cp4.common import guard
from cp4.common.runrec import utc_now
from test_stockfish import locate

from .monitor import cpu_counters, read_cpu_counters, stockfish_memory
from .sample import replay


@dataclass(frozen=True)
class Recipe:
    root_nodes: int = 250_000
    root_multipv: int = 5
    candidate_nodes: int = 60_000
    dsc_topk: int = 12
    k_max: int = 24


DEFAULT = Recipe()
GRID = tuple(Recipe(*args) for args in product((50_000, 100_000, 250_000, 500_000, 1_000_000),
                                             (1, 5), (30_000, 60_000, 100_000, 200_000), (8, 12, 16)))


class EnginePool:
    def __init__(self, available, executor):
        self.available = available
        self.executor = executor

    def apply(self, job, items):
        def execute(item):
            index, engine = self.available.get()
            started = perf_counter()
            try:
                result = job(engine, item)
                end = perf_counter()
                return index, result, end - started, end
            finally:
                self.available.put((index, engine))

        yield from self.executor.map(execute, items)


@contextmanager
def engine_pool(workers, run):
    path = locate(None)
    run.artifact(path, input=True)
    engines = Queue()
    with ExitStack() as stack:
        for index in range(workers):
            engine = stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(path), timeout=120))
            engine.configure({"Threads": 1, "Hash": 64, "UCI_ShowWDL": True})
            engine.ping()
            engines.put((index, engine))
        executor = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        yield EnginePool(engines, executor)


def search(engine, board, limit, count, moves=None):
    pv = engine.analyse(board, limit, multipv=min(count, len(moves) if moves else board.legal_moves.count()),
                        game=object(), root_moves=moves)
    lines = []
    for info in pv:
        score = info["score"].pov(board.turn)
        win, draw, loss = info["wdl"].pov(board.turn)
        lines.append({"move": info["pv"][0].uci(), "cp": max(-1500, min(1500, score.score(mate_score=100_000))),
                      "mate": score.mate(), "w": win, "d": draw, "l": loss, "es": (win + draw / 2) / 1000,
                      "depth": info.get("depth"), "seldepth": info.get("seldepth"), "nodes": info["nodes"],
                      "pv": [move.uci() for move in info["pv"][:6]]})
    if not lines:
        raise RuntimeError("Stockfish returned no analysis lines")
    return lines


def candidates(policy, shallow, root, recipe):
    ranking = sorted(policy, key=lambda move: (-policy[move], move))
    if len(ranking) <= recipe.k_max:
        return sorted(ranking)
    picked = set(ranking[:recipe.dsc_topk]) | {row["move"] for row in shallow + root}
    picked.update(move for move, prob in policy.items() if prob >= 0.01)
    return sorted([move for move in ranking if move in picked][:recipe.k_max])


def _nodes(lines):
    return max(line["nodes"] for line in lines)


def _one_candidate(engine, board, move, nodes):
    lines = search(engine, board, chess.engine.Limit(nodes=nodes), 1, [chess.Move.from_uci(move)])
    if lines[0]["move"] != move:
        raise ValueError("Stockfish searchmoves did not return the requested candidate")
    return lines[0]


def extract(engine, record, recipe=DEFAULT, retain=False):
    board = replay(record["history"])
    shallow = search(engine, board, chess.engine.Limit(depth=6), 5)
    root = search(engine, board, chess.engine.Limit(nodes=recipe.root_nodes), recipe.root_multipv)
    moves = candidates(record["policy"], shallow, root, recipe)
    deep = [_one_candidate(engine, board, move, recipe.candidate_nodes) for move in moves]
    nodes = _nodes(shallow) + _nodes(root) + sum(line["nodes"] for line in deep)
    result = {"nodes": nodes, "candidate_count": len(moves), "coverage_hit": record["played"] in moves}
    if retain:
        result.update(shallow=shallow, root=root, cand=deep, pos_id=record["pos_id"])
    return result


def _require_deadline(deadline):
    if deadline is not None and utc_now() + timedelta(minutes=2) >= deadline:
        raise guard.HeavyWindowClosed("Approaching game-day stop. Completed benchmark sections are saved.")


def throughput(records, workers, run, *, recipe=DEFAULT, seconds=None, deadline=None, label="scaling"):
    path = run.path / f"{label}_w{workers:02}_cpu.csv"
    cumulative, task_totals = [], defaultdict(lambda: [0, 0, 0.0])
    with engine_pool(workers, run) as pool, cpu_counters(path):
        started = perf_counter()
        stream = iter(records) if seconds is None else cycle(records)
        while True:
            _require_deadline(deadline)
            batch = list(islice(stream, max(4, workers * 2)))
            if not batch:
                break
            for worker, result, busy, ended in pool.apply(lambda engine, row: extract(engine, row, recipe), batch):
                task_totals[worker][0] += result["nodes"]
                task_totals[worker][1] += 1
                task_totals[worker][2] += busy
                cumulative.append((ended - started, result["nodes"]))
            if seconds is not None and perf_counter() - started >= seconds:
                break
        duration = perf_counter() - started
        rss = stockfish_memory()
    run.artifact(path)
    total_nodes = sum(x[1] for x in cumulative)
    result = {"workers": workers, "seconds": duration, "positions": len(cumulative),
              "pos_per_s": len(cumulative) / duration, "nodes_per_s": total_nodes / duration,
              "mean_nodes": total_nodes / len(cumulative), "cpu_counters": read_cpu_counters(path),
              "stockfish_working_set": rss,
              "per_worker": {str(w): {"nodes_per_busy_s": n / busy, "positions": p} for w, (n, p, busy) in task_totals.items()}}
    if seconds is not None:
        windows = []
        interval = 300 if seconds >= 300 else seconds
        for start in range(0, seconds, interval):
            end = min(seconds, start + interval)
            segment = [x for x in cumulative if start <= x[0] < end]
            windows.append({"start_s": start, "end_s": end, "positions": len(segment),
                            "pos_per_s": len(segment) / (end - start),
                            "nodes_per_s": sum(n for _, n in segment) / (end - start)})
        result["windows"] = windows
        result["theta"] = 1 - windows[-1]["pos_per_s"] / windows[0]["pos_per_s"]
    return result


def _comparison(actual, reference):
    moves = list(actual)
    estimate, expected = [np.array([mapping[m]["es"] for m in moves]) for mapping in (actual, reference)]
    ranks = rankdata(estimate), rankdata(expected)
    rho = float(np.corrcoef(*ranks)[0, 1]) if len(moves) > 1 and all(np.ptp(r) > 0 for r in ranks) else None
    best = [min(moves, key=lambda m: (-mapping[m]["es"], -mapping[m]["cp"], m)) for mapping in (actual, reference)]
    top = []
    for mapping in (actual, reference):
        best_cp = max(mapping[move]["cp"] for move in moves)
        top.append({move for move in moves if best_cp - mapping[move]["cp"] <= 25})
    return {"rho": rho, "best_match": best[0] == best[1], "abs_es": float(np.abs(estimate - expected).mean()),
            "jaccard_25cp": len(top[0] & top[1]) / len(top[0] | top[1])}


def budget_position(engine, item):
    record, reference = item
    board = replay(record["history"])
    shallow = search(engine, board, chess.engine.Limit(depth=6), 5)
    roots, candidate_sets = {}, {}
    for recipe in GRID:
        key = recipe.root_nodes, recipe.root_multipv
        if key not in roots:
            roots[key] = search(engine, board, chess.engine.Limit(nodes=key[0]), key[1])
        group_key = *key, recipe.dsc_topk
        if group_key not in candidate_sets:
            candidate_sets[group_key] = candidates(record["policy"], shallow, roots[key], recipe)
    all_moves = sorted({m for selection in candidate_sets.values() for m in selection})
    analysis = {}
    for nodes in sorted({recipe.candidate_nodes for recipe in GRID} | ({1_000_000} if reference else set())):
        analysis[nodes] = {m: _one_candidate(engine, board, m, nodes) for m in all_moves}
    measures = []
    for recipe in GRID:
        key = recipe.root_nodes, recipe.root_multipv
        moves = candidate_sets[(*key, recipe.dsc_topk)]
        selected = {m: analysis[recipe.candidate_nodes][m] for m in moves}
        result = {"nodes": _nodes(shallow) + _nodes(roots[key]) + sum(line["nodes"] for line in selected.values()),
                  "candidates": len(moves), "covered": record["played"] in selected}
        if reference:
            result.update(_comparison(selected, analysis[1_000_000]))
        measures.append(result)
    return measures


def summarize_grid(records):
    summaries = []
    for recipe, results in zip(GRID, zip(*records, strict=True), strict=True):
        reference = [r for r in results if "rho" in r]
        rho = [r["rho"] for r in reference if r["rho"] is not None]
        summaries.append({**asdict(recipe), "positions": len(results), "reference_positions": len(reference),
                          "valid_correlations": len(rho), "rho_median": float(np.median(rho)) if rho else None,
                          "best_match": float(np.mean([r["best_match"] for r in reference])),
                          "mean_abs_es": float(np.mean([r["abs_es"] for r in reference])),
                          "jaccard_25cp": float(np.mean([r["jaccard_25cp"] for r in reference])),
                          "mean_nodes": float(np.mean([r["nodes"] for r in results])),
                          "mean_candidates": float(np.mean([r["candidates"] for r in results])),
                          "coverage": float(np.mean([r["covered"] for r in results]))})
    return summaries
