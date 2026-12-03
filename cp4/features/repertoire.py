"""Versioned opening counts whose games precede the position's game date."""

from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import timedelta
from itertools import accumulate, islice

import chess
import pyarrow as pa
import pyarrow.parquet as pq

from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.io import exclusive_file_lock
from cp4.common.paths import DATA, ROOT
from cp4.data.ledger import ANCHOR
from cp4.data.sources import LICENCE, LICENCE_URL
from .sampling import games
from .store import verified, write_rows


SOURCES = ("POP-TRAIN", "TGT-TRAIN", "WCC-RETRO")
ELITE_ELO = 2650
PUBLISHED = DATA / "meta/repertoire_index"
REPERTOIRE = pa.schema([("epd", pa.string()), ("date", pa.date32()), ("player", pa.string()),
                        ("move", pa.string()), ("format", pa.string()), ("elite", pa.bool_()),
                        ("event", pa.string()), ("uncertain", pa.bool_())])
COLUMNS = ("moves_uci", "white_key", "black_key", "white_elo", "black_elo", "date_best", "date_uncertain",
           "event_key", "format", "source", "license")


def index_games(records):
    for game in records:
        if game["format"] not in {"classical", "rapid"} or game["date_best"] is None or game["source"] == "twic":
            continue
        if game["license"] != LICENCE:
            raise ValueError(f"Unapproved repertoire source license {game['license']!r}")
        board = chess.Board()
        for ply, move in enumerate(game["moves_uci"][:41]):
            side = "white" if ply % 2 == 0 else "black"
            yield dict(epd=board.epd(), date=game["date_best"], player=game[f"{side}_key"], move=move,
                       format=game["format"], elite=(game[f"{side}_elo"] or 0) >= ELITE_ELO,
                       event=game["event_key"], uncertain=game["date_uncertain"])
            board.push_uci(move)


def build(window, run):
    recipe = {"scheme": 1, "source_sha256": sha256_file(ROOT / "cp4/features/repertoire.py"),
              "split_manifest_sha256": ANCHOR.read_text(encoding="utf-8").strip(), "sources": list(SOURCES),
              "attribution": "Lichess broadcast database and broadcast API", "license": LICENCE, "license_url": LICENCE_URL}
    directory = PUBLISHED / sha256_obj(recipe)[:20]
    paths = []
    with exclusive_file_lock(directory / "write.lock"):
        for split in SOURCES:
            batches = games(split, COLUMNS)
            count = 0
            for index, batch in enumerate(iter(lambda: list(islice(batches, 1024)), [])):
                window.check(15)
                path = directory / f"{split}_{index:04d}.parquet"
                inputs = {"recipe": recipe, "split": split, "part": index}
                commit = verified(path, inputs)
                if commit is None:
                    commit = write_rows(path, list(index_games(batch)), REPERTOIRE, inputs)
                count += commit["rows"]
                paths.append(path)
                run.artifact(path, digest=commit["sha256"])
            run.log(f"Repertoire {split}: {count:,} dated positions")
    return paths


class Repertoire:
    def __init__(self, rows, requests=None):
        history = defaultdict(Counter)
        for row in rows:
            epd, player, event = row["epd"], row["player"], row["event"]
            if requests is not None and epd not in requests:
                continue
            players, events = requests[epd] if requests is not None else ({player}, {event})
            # Strict comparison on effective dates includes an uncertain row after thirty days.
            known = row["date"] + timedelta(days=29 if row["uncertain"] else 0)
            move_day = row["move"], known
            weight = .5 if row["format"] == "rapid" else 1.0
            if player is not None and player in players:
                history[epd, "player", player][move_day] += weight
            if row["elite"]:
                history[epd, "elite", None][move_day] += weight
            if event is not None and event in events:
                history[epd, "event", event][move_day] += weight
        self.index = {}
        for key, items in history.items():
            by_move = defaultdict(list)
            for (move, day), weight in sorted(items.items()):
                by_move[move].append((day, weight))
            cumulative = {}
            for move, entries in by_move.items():
                days, weights = zip(*entries)
                cumulative[move] = days, tuple(accumulate(weights))
            self.index[key] = cumulative

    @classmethod
    def from_paths(cls, paths, requests, check):
        def rows():
            for path in paths:
                check()
                for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
                    yield from batch.to_pylist()

        return cls(rows(), requests)

    def counts(self, epd, player, event, day):
        def prior(group, key):
            result = Counter()
            if day is not None:
                for move, (days, cumulative) in self.index.get((epd, group, key), {}).items():
                    index = bisect_left(days, day)
                    if index:
                        result[move] = cumulative[index - 1]
            return result

        return prior("player", player), prior("elite", None), prior("event", event)
