"""Own and recover independently timed Stockfish subprocesses."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from queue import Queue
from time import monotonic

import chess.engine

from cp4.bench.sf_bench import _nodes, _one_candidate, search
from cp4.common.guard import HeavyWindowClosed
from cp4.common.runrec import utc_now
from .candidates import candidate_moves
from .positions import replay


class Worker:
    def __init__(self, path, settings):
        self.path = str(path)
        self.settings = settings
        self.engine = None

    def close(self):
        if self.engine is not None:
            engine, self.engine = self.engine, None
            engine.close()
            engine.returncode.result(timeout=5)

    def _search(self, budget, operation, *args):
        remaining = budget - monotonic()
        if remaining <= 0:
            raise TimeoutError("Stockfish task exhausted its time allowance")
        self.engine.timeout = remaining
        return operation(self.engine, *args)

    def analyze(self, row, policy, recipe, mode, deadline):
        for attempt in range(2):
            allowance = self.settings["task_timeout_s"]
            if deadline is not None:
                remaining = (deadline - utc_now()).total_seconds() - 6
                if remaining <= 0:
                    raise HeavyWindowClosed("Stockfish admission stopped for the game-day deadline")
                allowance = min(allowance, remaining)
            budget = monotonic() + allowance
            try:
                if self.engine is None:
                    self.engine = chess.engine.SimpleEngine.popen_uci(self.path, timeout=min(10, allowance))
                    options = {"Threads": self.settings["threads"], "Hash": self.settings["hash_mb"]}
                    if "UCI_ShowWDL" in self.engine.options and not self.engine.options["UCI_ShowWDL"].is_managed():
                        options["UCI_ShowWDL"] = True
                    self._search(budget, lambda engine: engine.configure(options))
                    self._search(budget, lambda engine: engine.ping())
                board = replay(row["history"])
                shallow = self._search(budget, search, board, chess.engine.Limit(depth=self.settings["shallow_depth"]),
                                       self.settings["shallow_multipv"])
                root = self._search(budget, search, board, chess.engine.Limit(nodes=recipe["root_nodes"]),
                                    recipe["root_multipv"])
                union = (shallow, root) if mode == "engine_union" else ((), ())
                moves = candidate_moves(policy, self.settings["candidate_settings"], *union)
                cand = [self._search(budget, _one_candidate, board, move, recipe["candidate_nodes"]) for move in moves]
                residual = []
                omitted = sorted(set(policy["moves"]) - set(moves))
                if omitted and recipe.get("residual_nodes"):
                    allowed = [chess.Move.from_uci(move) for move in omitted]
                    residual = self._search(budget, search, board, chess.engine.Limit(nodes=recipe["residual_nodes"]),
                                            len(allowed), allowed)
                nodes = (_nodes(shallow) + _nodes(root) + sum(line["nodes"] for line in cand)
                         + (_nodes(residual) if residual else 0))
                return dict(pos_id=row["pos_id"], cand_moves=moves, shallow=shallow, root=root, cand=cand,
                            residual=residual, failed=False, error=None, nodes=nodes)
            except (TimeoutError, chess.engine.EngineError) as exc:
                self.close()
                if deadline is not None and (deadline - utc_now()).total_seconds() < 12:
                    raise HeavyWindowClosed("Stockfish reached the checkpoint deadline") from exc
                if attempt == 1:
                    return empty(row, policy, self.settings, error=f"{type(exc).__name__}: {exc}")


def empty(row, policy, settings, error=None):
    return dict(pos_id=row["pos_id"], cand_moves=candidate_moves(policy, settings["candidate_settings"]),
                shallow=[], root=[], cand=[], residual=[], failed=error is not None, error=error, nodes=0)


@contextmanager
def workers(count, path, settings):
    pool = [Worker(path, settings) for _ in range(count)]
    available = Queue()
    for worker in pool:
        available.put(worker)

    def one(item):
        worker = available.get()
        try:
            return worker.analyze(*item)
        finally:
            available.put(worker)

    try:
        with ThreadPoolExecutor(max_workers=count) as executor:
            yield lambda items: executor.map(one, items)
    finally:
        for worker in pool:
            worker.close()
