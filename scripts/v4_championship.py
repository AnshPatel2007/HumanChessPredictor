"""Supervise the frozen classical spectator workflow on this Windows laptop."""

import argparse
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import sleep
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chess
import requests

from cp4.common import guard
from cp4.common.hashing import sha256_bytes, sha256_file, sha256_obj
from cp4.common.io import atomic_write_bytes, atomic_write_json, atomic_write_text, exclusive_file_lock, read_jsonl
from cp4.common.journal import HashChainedJournal
from cp4.common.paths import DATA, ROOT, display_path
from cp4.common.runrec import RunRecord, utc_now, utc_stamp
from cp4.common.winpower import keep_awake
from cp4.eval import v3_live
from cp4.legacy import v3_freeze
from recover_live_session import read_events
from scripts import v4_championship_io as local
from scripts import v4_fetch_round as archive
from scripts import v4_score_v3_live as scorer


STATE = guard.CHAMPIONSHIP
HEAVY_SCRIPTS = {"v4_benchmark.py", "v4_exp_dsc_precision.py", "v4_extract_features.py", "v4_assemble.py",
                 "v4_train.py", "v4_s1.py", "v4_continue_population.py"}


def schedule():
    working = guard._read(guard.SCHEDULE)
    committed = v3_freeze._git("show", f"HEAD:{display_path(guard.SCHEDULE)}")
    if working != json.loads(committed):
        raise ValueError("Commit the verified official calendar before scheduling a predictor")
    return working


def start_time(config, day):
    local_start = datetime.combine(date.fromisoformat(day["date"]), time.fromisoformat(day["start"]),
                                   ZoneInfo(config["timezone"]))
    return local_start.astimezone(timezone.utc)


def verified_standings(config, day, state, run):
    previous = {row["round"]: row for row in config["completed_rounds_at_handoff"] + config["game_days"]}
    standings = archive.starting_state(run)
    for number in range(7, day["round"]):
        entry = previous[number]
        source = state["sources"][str(number)]
        path = (ROOT / source["pgn"]).resolve()
        if not path.is_relative_to(archive.RAW.resolve()) or source["url"] != local.PGN.format(entry["round_id"]):
            raise ValueError(f"Game {number} does not have a verified public archive")
        raw = path.read_bytes()
        if sha256_bytes(raw) != source["sha256"]:
            raise ValueError(f"Game {number} PGN hash differs from the standings record")
        game = local.verify_pgn(raw, entry)
        archive.record_result(standings, number, game, source)
        if standings["results"][str(number)] != state["results"][str(number)]:
            raise ValueError(f"Game {number} result differs from its public archive")
    score = standings["before_round"][str(day["round"])]
    if score != state["before_round"].get(str(day["round"])) or max(score.values()) >= 7.5:
        raise ValueError("Verified pre-game standings do not describe an active classical round")
    return score


def verify_freeze(number, round_id, start, score, run, now):
    record, commit, prospective = v3_freeze.freeze(number, run, late=now >= start - timedelta(minutes=30))
    valid, _ = HashChainedJournal.verify(v3_freeze.LEDGER)
    if (not valid or record["round_id"] != round_id or v3_live.timestamp(record["game_start_utc"]) != start
            or record["score_before"] != score or sha256_obj(record["pipeline"]) != record["pipeline_sha256"]
            or record["model_id"] != v3_freeze.VERSION):
        raise ValueError("The immutable freeze does not match the scheduled round and standings")
    if v3_freeze._pipeline(run) != record["pipeline"]:
        raise ValueError("The running V3 release does not match the frozen code, weights, engine and data")
    return record, commit, prospective


def process_args(day, score):
    return ("--live", "--round", str(day["round"]), "--round-id", day["round_id"],
            "--score-gukesh", str(score["gukesh"]), "--score-sindarov", str(score["sindarov"]))


def matching_process(process, day, score):
    values = {}
    for flag in ("--round", "--round-id", "--score-gukesh", "--score-sindarov"):
        if process.args.count(flag) != 1 or process.args.index(flag) + 1 == len(process.args):
            return False
        values[flag] = process.args[process.args.index(flag) + 1]
    try:
        return ("--live" in process.args and values["--round"] == str(day["round"])
                and values["--round-id"] == day["round_id"]
                and (float(values["--score-gukesh"]), float(values["--score-sindarov"])) == (score["gukesh"], score["sindarov"]))
    except ValueError:
        return False


def read_session(path):
    rows, _ = read_events(path.read_bytes())
    return rows


def find_session(day, process=None):
    for path in sorted(guard.LIVE_RUNS.glob("live_*/events.jsonl"), reverse=True):
        try:
            stamp = datetime.strptime(path.parent.name, "live_%Y%m%dT%H%M%S_%fZ").replace(tzinfo=timezone.utc)
            if process is not None and stamp < process.started - timedelta(seconds=2):
                break
            with path.open("rb") as fd:
                config = json.loads(fd.readline())
            if (config.get("type"), config.get("mode"), config.get("round"), config.get("round_id")) == (
                    "config", "live", day["round"], day["round_id"]):
                return path
        except (ValueError, OSError):
            continue
    return None


def valid_prediction(row, game):
    if row.get("ply") != len(game["moves"]):
        return False
    board = chess.Board()
    for uci in game["moves"]:
        board.push_uci(uci)
    expected = game["white" if board.turn else "black"]
    candidates = {entry["uci"]: entry["v1"] for entry in row["candidates"]}
    return (row["fen"] == board.fen() and row["player"] == expected and bool(row.get("stockfish_top5"))
            and len(candidates) == len(row["candidates"]) and set(candidates) == {move.uci() for move in board.legal_moves}
            and all(math.isfinite(p) and p >= 0 for p in candidates.values())
            and math.isclose(sum(candidates.values()), 1, abs_tol=1e-6))


def verify_restart_prefix(day, game, session):
    if session is None:
        return
    for row in reversed(read_session(session)):
        if row["type"] != "snapshot":
            continue
        name = row["file"]
        if not isinstance(name, str) or not re.fullmatch(r"snapshot_[0-9]+\.pgn", name):
            raise ValueError("Invalid saved spectator snapshot name")
        raw = (session.parent / name).read_bytes()
        if sha256_bytes(raw) != row["sha256"]:
            raise ValueError("The latest spectator snapshot failed its checksum")
        prior = local.verify_pgn(raw, day)["moves"]
        if game["moves"][:len(prior)] != prior:
            raise ValueError("The public feed is behind the prior spectator session. Restart held.")
        return


def rejected_before_extraction(queue, root):
    """A queue pinned before a code upgrade can restart if the worker never entered WP-15."""
    campaign = queue["config"].get("campaign")
    if not campaign or (DATA / "wp15" / campaign[:16]).exists():
        return False
    for path in sorted(root.glob("*/run.json"), reverse=True):
        attempt = guard._read(path)
        if attempt["start_utc"] < queue["start_utc"]:
            break
        if attempt["config"] == {"campaign": campaign, "mode": "worker"}:
            return (attempt["status"] == "failed" and attempt.get("error") ==
                    "ValueError: Queued feature, training or manifest inputs changed. The saved checkpoints were retained.")
    return False


class Championship:
    def __init__(self, run, http, *, clock=utc_now):
        self.run, self.http, self.clock = run, http, clock
        self.status = STATE / "status.json"
        self.current = None
        self.verified = None
        self.board = None
        self.poll_at = None
        self.retry_at = None
        self.last_process = None
        self.spawned = None
        self.training = None
        self.training_status = None
        self.previous_notice = None

    def report(self, phase, message, day=None, **fields):
        payload = {"phase": phase, "message": message, "updated_utc": self.clock().isoformat(), "v4": self.training_status,
                   "round": day["round"] if day else None, "round_id": day["round_id"] if day else None, **fields}
        atomic_write_json(self.status, payload)
        notice = (payload["round"], phase, message)
        if notice != self.previous_notice:
            self.run.log(f"{'Game ' + str(day['round']) + ' ' if day else ''}{phase}. {message}")
            self.previous_notice = notice
        return payload

    def ensure_training(self, processes):
        if any(row.script == local.TRAINER for row in processes):
            return "coordinator active"
        if self.training is not None and self.training.poll() is None:
            return "coordinator starting"
        history = DATA / "wp15/history.jsonl"
        if history.exists() and any(row.get("state") in {"complete", "gate review"} for row in read_jsonl(history)):
            return "experiment stopped at its terminal gate"
        runs = DATA / "runs/v4_scale_population"
        for path in sorted(runs.glob("*/run.json"), reverse=True):
            record = guard._read(path)
            if record["config"].get("mode") == "queue":
                if record["status"] == "failed" and not rejected_before_extraction(record, runs):
                    return "WP-15 experiment failed. Checkpoints retained."
                break
        if self.training is not None and self.training.poll() not in (None, 0):
            raise RuntimeError("The launched WP-15 queue exited. Its logs and checkpoints have been retained.")
        self.training = local.launch(local.TRAINER, (), STATE / "logs")
        return "coordinator starting"

    def verify_round(self, config, day, state, start, now):
        score = verified_standings(config, day, state, self.run)
        url = f"{local.BROADCAST}/game-{day['round']}/{day['round_id']}"
        local.verify_broadcast(local.get_public(self.http, url), day, start)
        record, commit, prospective = verify_freeze(day["round"], day["round_id"], start, score, self.run, now)
        self.verified = record, commit, prospective, now
        self.run.log(f"Verified Game {day['round']} public schedule, standings and freeze {commit}")

    def receipts(self, day):
        return HashChainedJournal(STATE / f"round{day['round']:02}_receipts.jsonl")

    def observe(self, day, now, *, force=False):
        if not force and self.board is not None and now < self.poll_at:
            return self.board
        raw = local.get_public(self.http, local.PGN.format(day["round_id"]))
        received = self.clock()
        game = local.verify_pgn(raw, day)
        journal = self.receipts(day)
        history = list(read_jsonl(journal.path)) if journal.path.is_file() else []
        previous = history[-1] if history else None
        moves = game["moves"]
        if previous is not None and (previous["round_id"] != day["round_id"] or moves[:len(previous["moves"])] != previous["moves"]
                                     or previous["result"] in guard.FINAL_RESULTS and game["result"] != previous["result"]):
            raise ValueError("The public board rewound, changed its identity or revised a final result")
        if previous is None or (moves, game["result"]) != (previous["moves"], previous["result"]):
            board = chess.Board()
            for move in moves:
                board.push_uci(move)
            journal.append({"ts_utc": received.isoformat(), "round_id": day["round_id"], "moves": moves,
                            "result": game["result"], "pgn_sha256": sha256_bytes(raw),
                            "fen_sha1": hashlib.sha1(board.fen().encode("ascii")).hexdigest()})
            observed = received
        else:
            observed = v3_live.timestamp(previous["ts_utc"])
        self.board = raw, game, observed
        self.poll_at = now + timedelta(seconds=45)
        return self.board

    def postgame(self, day, score, raw, game, session):
        number, round_id = day["round"], day["round_id"]
        source_key = str(number)
        played = local.verify_pgn(raw, day)
        if played != game or game["result"] not in guard.FINAL_RESULTS:
            raise ValueError("Final official PGN did not verify")
        with exclusive_file_lock(archive.MATCH_LOCK):
            state = guard._read(guard.MATCH_STATE)
            if state["before_round"][source_key] != score:
                raise ValueError("The match standings changed during the verified game")
            path = archive.RAW / f"round{number:02}_{round_id}_{utc_stamp(self.clock())}.pgn"
            checksum = sha256_bytes(raw)
            source = {"pgn": display_path(path), "sha256": checksum, "url": local.PGN.format(round_id),
                      "license": "CC BY-SA 4.0 (Lichess broadcast)"}
            if archive.record_result(state, number, game, source):
                atomic_write_bytes(path, raw)
                atomic_write_text(path.with_suffix(".pgn.sha256"), f"{checksum}  {path.name}\n")
                atomic_write_json(guard.MATCH_STATE, state)
        archived = scorer.final_game(number, self.run)
        if any(archived[key] != game[key] for key in ("white", "black", "result", "moves")):
            raise ValueError("The archived game disagrees with the official final PGN")
        _, commit, prospective, _ = self.verified
        if prospective:
            result = scorer.strict_scores(number, archived, self.run)
        else:
            result = {"round": number, "version": v3_freeze.VERSION, "result": game["result"],
                      "classification": "no-prospective-freeze", "freeze_commit": commit, "metrics": v3_live.summarize([]),
                      "predictions": []}
        result.update(final_plies=len(game["moves"]), round_id=round_id,
                      plies_without_eligible_prediction=len(game["moves"]) - result["metrics"]["n"])
        if session is not None and (session.parent / "live_report.json").is_file():
            report = guard._read(session.parent / "live_report.json")
            if report.get("status") == "finished" and report["context_extension"]["observed_final_result"] not in ("*", game["result"]):
                raise ValueError("The spectator report disagrees with the final public result")
        output = DATA / "reports" / f"v3_live_round{number:02}.json"
        atomic_write_json(output, result)
        scorer.cumulative(self.run)
        self.run.artifact(output)
        counts = result["metrics"]
        final = f"{counts['hits']}/{counts['n']} strict Top-1" if counts["n"] else "No eligible predictions"
        atomic_write_json(STATE / f"round{number:02}_complete.json",
                          {"round": number, "round_id": round_id, "result": game["result"],
                           "pgn_sha256": state["sources"][source_key]["sha256"], "report_sha256": sha256_file(output),
                           "completed_utc": self.clock().isoformat()})
        self.record_completion(day, game["result"], final, output)
        return self.report("game completed", f"{game['result']}. {final}. V4 admission released.",
                           day, session=session.parent.name if session else None, accuracy=counts)

    def record_completion(self, day, result, accuracy, output):
        journal = ROOT / "docs/v4/PROGRESS.md"
        with exclusive_file_lock(DATA / "wp15/progress.lock"):
            stamp = self.clock().astimezone(ZoneInfo("America/Chicago")).strftime("%Y-%m-%d %H:%M %Z")
            with journal.open("a", encoding="utf-8") as stream:
                stream.write(f"\n- {stamp}. Game {day['round']} completed {result}. {accuracy}. "
                             f"See `{display_path(output)}`. V4 admission released.\n")
                stream.flush()
                os.fsync(stream.fileno())

    def health(self, day, process, session, game, observed, now):
        if session is not None:
            rows = read_session(session)
            context = next((row for row in rows if row["type"] == "context_config"), {})
            record = self.verified[0]
            if context and (context.get("script_sha256") != record["pipeline"]["code"][local.PREDICTOR]
                            or rows[0].get("weights_sha256") != record["pipeline"]["weights_sha256"]
                            or context.get("score_before") != [record["score_before"][name] for name in ("gukesh", "sindarov")]):
                raise ValueError("The active journal does not match the verified V3 pipeline")
            forecasts = [row for row in rows if row["type"] == "prediction"]
            feed = (ROOT / context.get("feed_journal", "")).resolve()
            last_contact = datetime.fromtimestamp(feed.stat().st_mtime, timezone.utc) if (
                feed.is_relative_to(scorer.FEED.resolve()) and feed.is_file()) else process.started
            current = forecasts[-1] if forecasts else None
            if current and valid_prediction(current, game) and now - last_contact < timedelta(minutes=4):
                return self.report("predicting", "Verified current-position forecast and fresh public-feed receipts.",
                                   day, session=session.parent.name, predictor_pid=process.pid,
                                   ply=current["ply"], forecasts=len(forecasts))
        else:
            last_contact = process.started
        age = now - max(observed, process.started)
        if now - last_contact >= timedelta(minutes=6) or age >= timedelta(minutes=3):
            _, fresh, _ = self.observe(day, now, force=True)
            if fresh["moves"] != game["moves"] or fresh["result"] != "*":
                return self.report("awaiting forecast", "The public board advanced. Checking the new position.", day,
                                   session=session.parent.name if session else None, predictor_pid=process.pid)
            self.run.log(f"Game {day['round']} stalled at public ply {len(game['moves'])}. Restarting the verified predictor.")
            local.terminate(process)
            self.retry_at = now + timedelta(seconds=35)
            return self.report("restart pending", "The stalled predictor was stopped after its journal was saved.", day)
        return self.report("awaiting forecast", "Predictor is running and catching up to the verified public position.",
                           day, session=session.parent.name if session else None, predictor_pid=process.pid,
                           ply=len(game["moves"]))

    def tick(self, config, now):
        state = guard._read(guard.MATCH_STATE)
        processes = local.inventory()
        try:
            self.training_status = self.ensure_training(processes)
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
            self.training_status = f"WP-15 requires attention. {error}"
        candidates = list(guard._eligible_days(config, state))
        day = next((item for item in candidates if not guard._finished(item, state)), None)
        if day is None:
            last = candidates[-1] if candidates else None
            journal = find_session(last) if last else None
            return self.report("championship complete", "Verified classical result settled the championship.",
                               last, session=journal.parent.name if journal else None)
        if day["round"] > 14:
            return self.report("conditional tiebreak", "A tiebreak requires a verified schedule and a rapid-play release.", day)
        start = start_time(config, day)
        if now < start - timedelta(minutes=80):
            today = now.astimezone(ZoneInfo(config["timezone"])).date().isoformat()
            phase = "rest day" if today in config["rest_days"] else "off hours"
            completed = [item for item in candidates if item["round"] < day["round"]]
            shown = completed[-1] if completed else day
            journal = find_session(shown) if completed else None
            return self.report(phase, f"Game {day['round']} is scheduled for {day['date']} at {day['start']} Central.",
                               shown, session=journal.parent.name if journal else None, next_round=day["round"])
        if day["round"] != self.current:
            self.current = day["round"]
            self.verified = self.board = self.retry_at = self.last_process = self.spawned = None
        if self.verified is None:
            self.verify_round(config, day, state, start, now)
        record, _, prospective, _ = self.verified
        score = record["score_before"]
        predictors = local.roots([row for row in processes if row.script == local.PREDICTOR and "--live" in row.args])
        if len(predictors) > 1 or any(not matching_process(row, day, score) for row in predictors):
            if self.spawned is not None:
                owned = next((row for row in predictors if row.pid == self.spawned.pid and matching_process(row, day, score)), None)
                if owned is not None:
                    local.terminate(owned)
            return self.report("blocked", "Duplicate predictor or conflicting live round detected. Check the local processes.", day)
        process = predictors[0] if predictors else None
        raw, game, observed = self.observe(day, now, force=not process and self.last_process is not None)
        if process is not None:
            session = find_session(day, process)
            self.last_process = process
            if game["result"] in guard.FINAL_RESULTS:
                if now - observed > timedelta(minutes=4):
                    local.terminate(process)
                return self.report("finishing", "Public result is final. Waiting for the spectator to flush its journal.",
                                   day, session=session.parent.name if session else None, predictor_pid=process.pid)
            return self.health(day, process, session, game, observed, now)
        if game["result"] in guard.FINAL_RESULTS:
            return self.postgame(day, score, raw, game, find_session(day))
        if now < start - timedelta(minutes=35):
            return self.report("preflight passed", "Schedule, standings, freeze and board identities verified.", day)
        if any(row.script in HEAVY_SCRIPTS or row.script == local.TRAINER and "--worker-pin" in row.args for row in processes):
            return self.report("waiting for V4 checkpoints", "The compute worker is still exiting. V3 launch is held.", day)
        if self.spawned is not None and self.spawned.poll() is None:
            return self.report("starting predictor", "The spectator process is initializing.", day, predictor_pid=self.spawned.pid)
        if self.last_process is not None:
            self.run.log(f"Game {day['round']} predictor exited. Preserving the old journal and using the current public prefix.")
            self.last_process = None
        if self.retry_at is not None and now < self.retry_at:
            return self.report("restart pending", "Waiting for the bounded predictor retry interval.", day)
        if now - self.verified[3] >= timedelta(minutes=2):
            self.verify_round(config, day, state, start, now)
        _, game, _ = self.observe(day, now, force=True)
        if game["result"] in guard.FINAL_RESULTS:
            return self.postgame(day, score, self.board[0], game, find_session(day))
        verify_restart_prefix(day, game, find_session(day))
        self.spawned = local.launch(local.PREDICTOR, process_args(day, score), STATE / "logs")
        self.retry_at = now + timedelta(seconds=45)
        phase = "starting predictor" if prospective else "late freeze"
        return self.report(phase, f"Launching the verified V3 predictor at public ply {len(game['moves'])}.",
                           day, predictor_pid=self.spawned.pid, ply=len(game["moves"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--headless", action="store_true", help="Publish status through Analysis Studio without opening a separate port.")
    args = parser.parse_args()
    if sys.stdout is None:
        (STATE / "logs").mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = (STATE / "logs" / "service.log").open("a", encoding="utf-8", buffering=1)
    with exclusive_file_lock(STATE / "supervisor.lock"), RunRecord(Path(__file__), vars(args)) as run:
        config = schedule()
        dashboard = None if args.headless else local.serve_dashboard(args.port, STATE / "status.json", guard.LIVE_RUNS)
        try:
            atomic_write_json(STATE / "enabled.json", {"enabled_utc": utc_now().isoformat(), "pid": os.getpid(),
                                                       "run": display_path(run.path), "port": dashboard.server_port if dashboard else None})
            with keep_awake(), requests.Session() as http:
                supervisor = Championship(run, http)
                while True:
                    try:
                        value = supervisor.tick(config, utc_now())
                    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError, requests.RequestException) as error:
                        day = next((item for item in config["game_days"] if item["round"] == supervisor.current), None)
                        value = supervisor.report("attention required", str(error), day)
                    sleep(45 if value["phase"] in {"off hours", "rest day", "championship complete", "conditional tiebreak"}
                          else 12)
        finally:
            if dashboard is not None:
                dashboard.shutdown()
                dashboard.server_close()


if __name__ == "__main__":
    main()
