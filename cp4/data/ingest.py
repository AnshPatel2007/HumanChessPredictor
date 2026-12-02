"""Read-only transformation of monthly broadcast PGNs into staged game rows."""

from collections import Counter
import io
import json
import re
from pathlib import Path
from time import perf_counter
from urllib.parse import quote

import chess
import pyarrow as pa
import pyarrow.parquet as pq

from cp4.common.hashing import sha256_bytes, sha256_file, sha256_obj
from cp4.common.io import atomic_write_json, atomic_write_parquet
from cp4.common.paths import DATA, ROOT

from . import dates, identity, pgn_stream, timecontrol
from .sources import LICENCE


STAGED = DATA / "games_stage"
FINAL_RESULTS = {"1-0", "1/2-1/2", "0-1"}
UNSUPPORTED = re.compile(r"\b(simul(?:taneous)?|consultation|engine|computer|tcec)\b", re.I)
STAGE_SCHEMA = pa.schema([
    ("game_id", pa.string()), ("source", pa.string()), ("source_file", pa.string()), ("source_index", pa.int32()),
    ("license", pa.string()), ("dump_month", pa.string()), ("event", pa.string()), ("event_key", pa.string()),
    ("broadcast_slug", pa.string()), ("round_id", pa.string()), ("round_url", pa.string()),
    ("lichess_game_id", pa.string()), ("round", pa.string()), ("board", pa.string()), ("round_number", pa.int16()),
    ("white_name", pa.string()), ("white_fide", pa.string()), ("white_key", pa.string()), ("white_elo", pa.int16()),
    ("white_target", pa.string()), ("white_identity", pa.string()),
    ("black_name", pa.string()), ("black_fide", pa.string()), ("black_key", pa.string()), ("black_elo", pa.int16()),
    ("black_target", pa.string()), ("black_identity", pa.string()),
    ("format", pa.string()), ("format_evidence", pa.string()), ("venue", pa.string()),
    ("tc_raw", pa.string()), ("tc_initial_s", pa.int32()), ("tc_increment_s", pa.int32()),
    ("tc_schedule", pa.list_(pa.struct([("moves", pa.int16()), ("seconds", pa.int32()), ("increment", pa.int32())]))),
    ("pgn_date", pa.date32()), ("pgn_date_tag", pa.string()), ("quarantine_reason", pa.string()),
    ("result", pa.string()), ("n_plies", pa.int32()), ("moves_uci", pa.list_(pa.string())),
    ("clocks_s", pa.list_(pa.float32())), ("clocks_valid", pa.bool_()),
])


def game_fingerprint(moves):
    return sha256_bytes((chess.STARTING_FEN + "|" + " ".join(moves)).encode("ascii"))


def eligible(headers, sides):
    if ("FEN" in headers or "SetUp" in headers or headers.get("Variant", "Standard").casefold() != "standard"
            or UNSUPPORTED.search(" ".join(headers.get(key, "") for key in ("Event", "BroadcastName")))):
        return False
    return any(side[4] is not None for side in sides) or all(side[3] is not None and side[3] >= 2400 for side in sides)


def convert(text, source, index):
    headers = pgn_stream.headers(text)
    white, black = (identity.side_identity(headers, side) for side in ("White", "Black"))
    if not eligible(headers, (white, black)):
        return None
    moves, clocks, result = pgn_stream.mainline(text)
    slug, round_name, round_id, game_id = dates.broadcast(headers)
    round_label = headers.get("Round", "")
    round_match = re.match(r"^(\d{1,4})(?:\.|$)", round_label)
    number = int(round_match[1]) if round_match else 0
    day, day_tag = dates.pgn_date(headers)
    fmt, evidence, control, reason = timecontrol.classify(headers, clocks, slug, number, day, round_name)
    key = dates.event_key(headers, slug, day or dates.month_mid(source["month"]))
    url = f"https://lichess.org/broadcast/{quote(slug)}/{quote(round_name)}/{round_id}" if round_id else None
    row = {
        "game_id": game_fingerprint(moves), "source": source.get("source", "lichess_broadcast_dump"),
        "source_file": source["path"], "source_index": index, "license": LICENCE, "dump_month": source["month"],
        "event": headers.get("BroadcastName") or headers.get("Event", ""), "event_key": key,
        "broadcast_slug": slug, "round_id": round_id, "round_url": url, "lichess_game_id": game_id,
        "round": round_label, "board": headers.get("Board"), "round_number": number,
        "format": fmt, "format_evidence": evidence, "venue": timecontrol.venue(headers, slug),
        "tc_raw": headers.get("TimeControl"), "tc_initial_s": control[0][1] if control else None,
        "tc_increment_s": control[0][2] if control else None,
        "tc_schedule": [{"moves": m, "seconds": s, "increment": inc} for m, s, inc in control] if control else None,
        "pgn_date": day, "pgn_date_tag": day_tag, "quarantine_reason": reason,
        "result": result, "n_plies": len(moves), "moves_uci": moves, "clocks_s": clocks,
        "clocks_valid": timecontrol.clocks_valid(clocks, control),
    }
    for side, values in (("white", white), ("black", black)):
        for field, value in zip(("name", "fide", "key", "elo", "target", "identity"), values, strict=True):
            row[f"{side}_{field}"] = value
    return row


def extraction_digest():
    files = [Path(module.__file__) for module in (dates, identity, pgn_stream, timecontrol)] + [Path(__file__)]
    return sha256_obj({p.name: sha256_file(p) for p in files})


def checkpoint_paths(source, recipe):
    path = STAGED / recipe / f"{source['month']}.parquet"
    return path, path.with_suffix(".done.json")


def stage_month(source, recipe, *, resume):
    path, done = checkpoint_paths(source, recipe)
    if resume and path.exists() and done.exists():
        record = json.loads(done.read_text(encoding="utf-8"))
        if record["source_sha256"] == source["sha256"] and record["output_sha256"] == sha256_file(path):
            return record
    raw = ROOT / source["path"]
    if sha256_file(raw) != source["sha256"]:
        raise ValueError(f"Monthly archive no longer matches its verified SHA-256: {raw}")
    began = perf_counter()
    rows, count = [], Counter()
    for index, text in enumerate(pgn_stream.archive_games(raw), 1):
        count["read"] += 1
        try:
            row = convert(text, source, index)
        except ValueError:
            count["invalid"] += 1
            continue
        if row is not None:
            rows.append(row)
    table = pa.Table.from_pylist(rows, schema=STAGE_SCHEMA)
    atomic_write_parquet(path, table, compression="zstd")
    record = {"month": source["month"], "source_sha256": source["sha256"], "output_sha256": sha256_file(path),
              "read": count["read"], "invalid": count["invalid"], "rows": len(rows), "seconds": perf_counter() - began}
    atomic_write_json(done, record)
    return record


def verified_staged(source, recipe, run):
    path, done = checkpoint_paths(source, recipe)
    record = json.loads(done.read_text(encoding="utf-8"))
    if record["source_sha256"] != source["sha256"] or record["output_sha256"] != sha256_file(path):
        raise ValueError(f"Broken monthly ingest checkpoint: {path}")
    run.artifact(path, input=True, digest=record["output_sha256"])
    return pq.read_table(path).to_pylist()


def archive_wcc(run):
    state = ROOT / "configs/v4/match_state.json"
    run.artifact(state, input=True)
    verified = json.loads(state.read_text(encoding="utf-8"))["sources"]
    priority = ROOT / "data/raw/broadcasts/2026_priority/world_championship.pgn"
    run.artifact(priority, input=True)
    with priority.open(encoding="utf-8-sig") as stream:
        yield from _finished_wcc(stream, {"source": "lichess_broadcast_api", "month": "2026-11",
                                          "path": priority.relative_to(ROOT).as_posix()}, range(1, 7))
    seven = verified["7"]
    path = ROOT / seven["pgn"]
    if sha256_file(path) != seven["sha256"]:
        raise ValueError("Game 7 PGN does not match the recorded result")
    run.artifact(path, input=True)
    yield from _finished_wcc(io.StringIO(path.read_text(encoding="utf-8-sig")),
                             {"source": "lichess_broadcast_api", "month": "2026-12", "path": seven["pgn"]}, {7})


def _finished_wcc(stream, source, rounds):
    for index, text in enumerate(pgn_stream.game_texts(stream), 1):
        headers = pgn_stream.headers(text)
        if headers.get("Round", "").split(".", 1)[0] not in {str(n) for n in rounds} or headers.get("Result") not in FINAL_RESULTS:
            continue
        row = convert(text, source, index)
        if row is None or {row["white_target"], row["black_target"]} != {"gukesh", "sindarov"}:
            raise ValueError("Invalid archived World Championship identity")
        yield row
