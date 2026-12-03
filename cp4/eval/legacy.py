"""Aligned legacy development baselines using the frozen V1 recipe and artifacts."""

import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from queue import Queue

import chess
import chess.engine
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cp4.common.hashing import sha256_obj
from cp4.common.io import exclusive_file_lock
from cp4.common.paths import DATA
from cp4.data.dedup import canonical_game_id
from cp4.features import extract
from cp4.features.positions import replay
from cp4.features.store import read_rows, verified, write_rows
from cp4.legacy.v1_cache import load_games
from cp4.legacy.v1_det import ENGINE_SETTINGS, FreshSearch, _cp, _search, settings as frozen_settings
from cp4.legacy.v1_model import load_frozen
from train_personalizer_v1 import features, logbase


SHARED_SCHEMA = pa.schema([("pos_id", pa.string()), ("logits", pa.list_(pa.float64()))])
BASELINES = DATA / "baselines"


def shared_scores(rows, dataset, workers, window, run):
    theta, config = load_frozen(run)
    exe, _, digest, _ = frozen_settings(config, {}, run)
    if len(rows) != len(dataset) or not 1 <= workers <= 8:
        raise ValueError("V1-SHARED positions or worker count are invalid")
    path = BASELINES / "v1_shared" / sha256_obj([digest, dataset.digest])[:20]
    scores = np.full(dataset.arrays["legal_logp"].shape, -np.inf, dtype=np.float64)
    engines = Queue()
    shared = "population"

    def evaluate(item):
        i, row = item
        board = replay(row["history"])
        lines = _search(engines, board, config["nodes"])
        best = max(map(_cp, lines))
        sf = {line["uci"]: (rank, min(5.0, max(0.0, (best - _cp(line)) / 200)))
              for rank, line in enumerate(lines, 1)}
        moves = dataset.metadata[i]["legal_moves"]
        ds = logbase(np.exp(dataset.arrays["legal_logp"][i, :len(moves)].astype(np.float64)))
        x = np.asarray([features(board, chess.Move.from_uci(move), p, sf, shared, row["clock_mover_s"], row["ply"])
                        for move, p in zip(moves, ds, strict=True)])
        return {"pos_id": row["pos_id"], "logits": (ds + x @ theta).tolist()}

    with exclusive_file_lock(path / "write.lock"), ExitStack() as stack:
        executor = None
        for start in range(0, len(rows), 100):
            window.check(140)
            batch = rows[start:start + 100]
            artifact = path / f"batch_{start:05}.parquet"
            key = {"positions": extract.identities(batch), "feature": dataset.digest, "recipe": digest}
            if verified(artifact, key):
                out = read_rows(artifact, key)
            else:
                if executor is None:
                    for _ in range(workers):
                        engine = stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(exe), timeout=60))
                        engine.configure(ENGINE_SETTINGS)
                        engine.ping()
                        engines.put(FreshSearch(engine))
                    executor = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
                out = list(executor.map(evaluate, enumerate(batch, start)))
                write_rows(artifact, out, SHARED_SCHEMA, key)
            for i, result in enumerate(out, start):
                if result["pos_id"] != rows[i]["pos_id"]:
                    raise ValueError("V1-SHARED prediction was written for a different position")
                scores[i, :len(result["logits"])] = result["logits"]
    return scores


def cached_tables(run):
    _, config = load_frozen(run)
    legacy = load_games(run, config)
    aliases = DATA / "reports/near_duplicates.csv"
    run.artifact(aliases, input=True)
    with aliases.open(newline="", encoding="utf-8") as stream:
        by_id = {row["other_id"]: row["kept_id"] for row in csv.DictReader(stream)
                 if row["action"] in {"prefix", "same_broadcast_board"}}
    result = {}
    for legacy_split, new_split, games in (("recent", "TGT-DEV-C", legacy.recent), ("wcc16", "WCC-RETRO", legacy.wcc16)):
        histories = {game["game_id"]: game["moves_uci"] for game in games}
        result[new_split] = {}
        for model in ("v1_cached", "v1_det"):
            path = BASELINES / f"{model}_{legacy_split}.parquet"
            run.artifact(path, input=True)
            found = defaultdict(list)
            for row in pq.read_table(path).to_pylist():
                canonical = canonical_game_id(row["game_id"], by_id)
                found[canonical, row["ply"]].append((row, histories[row["game_id"]]))
            result[new_split][model] = found
    return result


def cached_matches(records, found):
    matches = {}
    for record in records:
        options = []
        for row, moves in found[record["game_id"], record["ply"]]:
            if list(moves[:record["ply"]]) == record["history"] and row["played_uci"] == record["played"] and not row["forced"]:
                options.append(row)
        if len(options) > 1:
            exact = [option for option in options if option["game_id"] == record["game_id"]]
            options = exact if len(exact) == 1 else []
        if options:
            matches[record["pos_id"]] = options[0]
    return matches
