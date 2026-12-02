from contextlib import contextmanager
from threading import Event, Thread
from time import perf_counter

import chess.engine
import numpy as np

from test_stockfish import locate
from .sample import replay
from .sf_bench import _one_candidate, _require_deadline, candidates, engine_pool, search


@contextmanager
def v3_load(records, enabled):
    if not enabled:
        yield
        return
    abort, failures = Event(), []
    with chess.engine.SimpleEngine.popen_uci(str(locate(None)), timeout=120) as engine:
        engine.configure({"Threads": 4, "Hash": 256, "UCI_ShowWDL": True})
        engine.ping()

        def compete():
            i = 0
            try:
                while not abort.is_set():
                    started = perf_counter()
                    board = replay(records[i % len(records)]["history"])
                    engine.analyse(board, chess.engine.Limit(nodes=50_000), multipv=min(5, board.legal_moves.count()))
                    engine.analyse(board, chess.engine.Limit(nodes=1_000_000), multipv=board.legal_moves.count())
                    i += 1
                    abort.wait(max(0.0, 15 - (perf_counter() - started)))
            except Exception as error:
                failures.append(error)

        thread = Thread(target=compete)
        thread.start()
        try:
            yield
        finally:
            abort.set()
            thread.join()
        if failures:
            raise RuntimeError("Simulated v3 load stopped unexpectedly") from failures[0]


def measure(records, dsc, workers, recipe, run, *, simulated_v3, deadline):
    times = []
    with engine_pool(workers, run) as pool, v3_load(records, simulated_v3):
        for row in records:
            _require_deadline(deadline)
            started = perf_counter()
            board = replay(row["history"])
            p = dsc.predict(board, white_elo=row["white_elo"], black_elo=row["black_elo"],
                            rating_system="fide", venue="otb", time_control=row["format"], use_history=None).moves

            def first(engine, kind):
                if kind == "shallow":
                    return search(engine, board, chess.engine.Limit(depth=6), 5)
                return search(engine, board, chess.engine.Limit(nodes=recipe.root_nodes), recipe.root_multipv)

            shallow, root = [result for _, result, _, _ in pool.apply(first, ("shallow", "root"))]
            moves = candidates(p, shallow, root, recipe)
            list(pool.apply(lambda engine, move: _one_candidate(engine, board, move, recipe.candidate_nodes), moves))
            times.append(perf_counter() - started)
    percentiles = np.percentile(times, [50, 95, 99])
    return {"workers": workers, "positions": len(times), "with_v3_load": simulated_v3,
            **{f"p{p}_s": float(v) for p, v in zip((50, 95, 99), percentiles, strict=True)}}
