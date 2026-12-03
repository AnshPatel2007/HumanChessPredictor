"""Archive public WCC PGN and record standings from the confirmed board."""

import argparse
import io
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import chess.pgn
import requests

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.v4_run_record import (
    ROOT, RunRecord, atomic_write_bytes, atomic_write_json, display_path, exclusive_file_lock,
    sha256_file, utc_now, utc_stamp,
)

from collect_lichess import PLAYERS
from prepare_dataset_v2 import canonical_id


USER_AGENT = "ChessPredictor-research/0.1"
RAW = ROOT / "data/v4/raw/wcc"
MATCH_STATE = ROOT / "configs/v4/match_state.json"
MATCH_LOCK = ROOT / "data/v4/locks/match_state.lock"
HOLDOUT = ROOT / "data/prepared/v2_review/wcc_holdout.jsonl"
TARGET_FIDE = {entry[0]: player for player, entry in PLAYERS.items()}
RESULT_POINTS = {"1-0": (1.0, 0.0), "0-1": (0.0, 1.0), "1/2-1/2": (0.5, 0.5)}


def read_round(raw, round_number, round_id):
    stream = io.StringIO(raw.decode("utf-8-sig"))
    matches = []
    while (game := chess.pgn.read_game(stream)) is not None:
        headers = game.headers
        players = tuple(
            TARGET_FIDE.get(canonical_id(headers.get(side + "FideId") or headers.get(side + "FIDEId")))
            for side in ("White", "Black")
        )
        if set(players) != set(PLAYERS):
            continue
        round_header = headers.get("Round", "")
        if not re.fullmatch(rf"{round_number}(?:\.\d+)?", round_header):
            raise ValueError(f"Unexpected PGN round {round_header!r} for round {round_number}")
        game_url = headers.get("GameURL")
        if game_url:
            url = urlsplit(game_url)
            path = url.path.strip("/").split("/")
            if url.hostname != "lichess.org" or not path or path[0] != "broadcast" or path[-2:-1] != [round_id]:
                raise ValueError("PGN board URL does not match the requested Lichess round")
        if game.errors or game.board().fen() != chess.STARTING_FEN or headers.get("Variant", "Standard").lower() != "standard":
            raise ValueError("The target PGN is invalid or nonstandard")
        result = headers.get("Result", "*")
        plies = game.end().ply()
        if result not in {"*", *RESULT_POINTS} or (result != "*" and not plies):
            raise ValueError(f"Invalid completed game result {result!r}")
        matches.append({"white": players[0], "black": players[1], "result": result,
                        "round_header": round_header, "plies": plies})
    if len(matches) != 1:
        raise ValueError(f"Expected one FIDE-confirmed board for round {round_number}, found {len(matches)}")
    return matches[0]


def fetch_pgn(session, url, run):
    for attempt in range(6):
        response = session.get(url, timeout=30)
        run.log(f"GET {url} returned {response.status_code} ({len(response.content):,} bytes)")
        if response.status_code != 429 or attempt == 5:
            response.raise_for_status()
            return response.content
        retry_after = response.headers.get("Retry-After", "")
        delay = max(60, int(retry_after)) if retry_after.isdigit() else 60
        run.log(f"Rate limited. Retrying in {delay} s.")
        time.sleep(delay)


def starting_state(run):
    from analyze_match_pressure import before_round
    from backtest_personalizer_v1 import holdout_rows

    run.artifact(HOLDOUT, input=True)
    g, s, _ = before_round(holdout_rows(), 7)
    return {"before_round": {"7": {"gukesh": g / 2, "sindarov": s / 2}}, "results": {}, "sources": {}}


def record_result(state, round_number, game, source):
    key = str(round_number)
    next_key = str(round_number + 1)
    result = {field: game[field] for field in ("white", "black", "result")}
    if key in state["results"]:
        if state["results"][key] != result:
            raise ValueError(f"Round {key} conflicts with its recorded result")
        return False
    before = state["before_round"].get(key)
    if before is None or sum(before.values()) != round_number - 1:
        raise ValueError(f"Verified standings before round {key} are unavailable")
    after = dict(before)
    for side, points in zip(("white", "black"), RESULT_POINTS[game["result"]], strict=True):
        after[game[side]] += points
    if sum(after.values()) != round_number:
        raise ValueError(f"Inconsistent standings after round {key}")
    if next_key in state["before_round"] and state["before_round"][next_key] != after:
        raise ValueError(f"Round {key} conflicts with the next recorded standings")
    state["before_round"][next_key] = after
    state["results"][key] = result
    state["sources"][key] = source
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--wait-for-result", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.round <= 14 or not re.fullmatch(r"[A-Za-z0-9]{8}", args.round_id):
        parser.error("require a classical round (1–14) and an eight-character Lichess round ID")

    url = f"https://lichess.org/api/broadcast/round/{args.round_id}.pgn"
    with RunRecord(Path(__file__), vars(args)) as run, requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        while True:
            raw = fetch_pgn(session, url, run)
            pgn = RAW / f"round{args.round:02}_{args.round_id}_{utc_stamp(utc_now())}.pgn"
            atomic_write_bytes(pgn, raw)
            checksum = sha256_file(pgn)
            checksum_file = pgn.with_suffix(".pgn.sha256")
            atomic_write_bytes(checksum_file, f"{checksum}  {pgn.name}\n".encode("ascii"))
            run.artifact(pgn, digest=checksum)
            run.artifact(checksum_file)

            game = read_round(raw, args.round, args.round_id)
            run.log(json.dumps(game))
            if game["result"] != "*":
                break
            if not args.wait_for_result:
                return
            run.log("Round is unfinished. Checking again in 10 minutes.")
            time.sleep(600)

        if args.round < 7:
            return  # The six-game baseline standings come from the preserved archive.
        source = {"pgn": display_path(pgn), "sha256": checksum, "url": url,
                  "license": "CC BY-SA 4.0 (Lichess broadcast)"}
        with exclusive_file_lock(MATCH_LOCK):
            if MATCH_STATE.exists():
                run.artifact(MATCH_STATE, input=True)
                state = json.loads(MATCH_STATE.read_text(encoding="utf-8"))
            else:
                state = starting_state(run)
            if record_result(state, args.round, game, source):
                atomic_write_json(MATCH_STATE, state)
            run.artifact(MATCH_STATE)
        run.log(f"Standings after round {args.round}: {state['before_round'][str(args.round + 1)]}")


if __name__ == "__main__":
    main()
