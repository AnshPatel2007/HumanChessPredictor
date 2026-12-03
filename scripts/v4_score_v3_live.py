"""Verify and score actual v3 live commits against the archived public feed."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.v4_run_record import RunRecord

from cp4.common import guard
from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.io import atomic_write_json, read_jsonl
from cp4.common.journal import HashChainedJournal
from cp4.common.paths import CONFIGS, DATA, LEGACY_MODELS, ROOT
from cp4.eval import v3_live
from cp4.legacy.v3_freeze import VERSION, freeze_path, immutable_record
from live_spectator import snapshot
from recover_live_session import read_events


LIVE_RUNS = LEGACY_MODELS / "live_spectator_unified"
FEED = DATA / "live_v3_feed"


def final_game(number, run):
    if number <= 6:
        from backtest_personalizer_v1 import holdout_rows
        from cp4.legacy.v1_model import load_frozen
        from cp4.common.paths import LEGACY_PREPARED

        _, config = load_frozen(run)
        holdout = LEGACY_PREPARED / "v2_review/wcc_holdout.jsonl"
        checksum = sha256_file(holdout)
        if checksum != config["input_sha256"][holdout.name]:
            raise ValueError("Frozen WCC replay archive hash mismatch")
        run.artifact(holdout, input=True, digest=checksum)
        row = holdout_rows()[number - 1]
        return {"white": row["white_id"], "black": row["black_id"],
                "result": row["result"], "moves": row["moves_uci"]}
    path = CONFIGS / "match_state.json"
    run.artifact(path, input=True)
    state = json.loads(path.read_bytes())
    key = str(number)
    source = state["sources"].get(key)
    if source is None:
        raise ValueError(f"Round {number} has no archived verified final result")
    pgn = ROOT / source["pgn"]
    if sha256_file(pgn) != source["sha256"]:
        raise ValueError("Archived final PGN SHA-256 mismatch")
    run.artifact(pgn, input=True, digest=source["sha256"])
    game = snapshot(pgn.read_bytes(), number)
    if game is None or game["result"] == "*" or {key: game[key] for key in ("white", "black", "result")} != state["results"][key]:
        raise ValueError("Final PGN does not match the confirmed players and result")
    return game


def sessions(number, run):
    for journal in sorted(LIVE_RUNS.glob("live_*/events.jsonl")):
        with journal.open("rb") as stream:
            first = stream.readline()
        try:
            config = json.loads(first)
        except ValueError:
            continue
        if config.get("type") != "config" or config.get("mode") != "live" or config.get("round") != number:
            continue
        events, partial = read_events(journal.read_bytes())
        run.artifact(journal, input=True)
        yield journal, config, events, partial


def eligible_freeze(number, run):
    record, commit, commit_time, checksum = immutable_record(number)
    run.artifact(freeze_path(number), input=True, digest=checksum)
    prospective = (record["prospective"] and commit_time < v3_live.timestamp(record["deadline_utc"])
                   and v3_live.timestamp(record["recorded_at_utc"]) < v3_live.timestamp(record["deadline_utc"]))
    if record["model_id"] != VERSION or not prospective or sha256_obj(record["pipeline"]) != record["pipeline_sha256"]:
        raise ValueError("The v3 freeze does not verify as a pre-game release")
    return record, commit


def strict_scores(round_number, game, run):
    freeze, commit = eligible_freeze(round_number, run)
    pipeline = freeze["pipeline"]
    counts, selected, details, candidates = Counter(), {}, [], []
    known_receipts = []
    supervision = guard.CHAMPIONSHIP / f"round{round_number:02}_receipts.jsonl"
    if supervision.is_file():
        if not HashChainedJournal.verify(supervision)[0]:
            raise ValueError("The supervisor's public receipt history failed its hash-chain verification")
        run.artifact(supervision, input=True)
        for row in read_jsonl(supervision):
            if row["round_id"] != freeze["round_id"]:
                raise ValueError("The supervisor's receipt is for a different game")
            known_receipts.append((v3_live.timestamp(row["ts_utc"]), len(row["moves"]), row["fen_sha1"]))
    for path, config, rows, partial in sessions(round_number, run):
        context = next((row for row in rows if row.get("type") == "context_config"), {})
        scores = freeze["score_before"]
        if (config["round_id"] != freeze["round_id"] or config["weights_sha256"] != pipeline["weights_sha256"]
                or context.get("script_sha256") != pipeline["code"]["live_spectator_unified.py"]
                or context.get("score_before") != [scores["gukesh"], scores["sindarov"]]
                or not context.get("feed_journal")):
            details.append({"session": path.parent.name, "status": "unverified_session"})
            continue
        feed = (ROOT / context["feed_journal"]).resolve()
        if not feed.is_relative_to(FEED.resolve()) or not feed.is_file():
            details.append({"session": path.parent.name, "status": "missing_feed_journal"})
            continue
        run.artifact(feed, input=True)
        try:
            raw = feed.read_bytes()
            lines = raw.splitlines(keepends=True)
            if lines and not lines[-1].endswith(b"\n"):
                lines.pop()
            receipts = [json.loads(line) for line in lines]
            known_receipts.extend(v3_live.observations(receipts))
        except (KeyError, ValueError) as error:
            details.append({"session": path.parent.name, "status": "invalid_feed_journal", "error": str(error)})
            continue
        candidates.append((path, rows, receipts, partial))
    for path, rows, receipts, partial in candidates:
        try:
            scored, status = v3_live.score(rows, receipts, game, known_receipts=known_receipts)
        except (KeyError, ValueError) as error:
            details.append({"session": path.parent.name, "status": "invalid_session", "error": str(error)})
            continue
        counts.update(status)
        for row in scored:
            prior = selected.get(row["ply"])
            if prior is not None:
                counts["duplicate_across_runs"] += 1
            if prior is None or row["committed_at"] < prior["committed_at"]:
                selected[row["ply"]] = {**row, "session": path.parent.name}
        details.append({"session": path.parent.name, "status": "verified", "prediction_counts": dict(status),
                        "incomplete_tail_bytes": partial})
    rows = [selected[ply] for ply in sorted(selected)]
    return {"classification": "strict-public-receipt", "round": round_number, "version": VERSION,
            "pipeline_sha256": freeze["pipeline_sha256"], "freeze_commit": commit,
            "result": game["result"], "metrics": v3_live.summarize(rows),
            "active_only": v3_live.summarize([row for row in rows if row["active"]]),
            "by_player": {player: v3_live.summarize([row for row in rows if row["player"] == player])
                          for player in ("gukesh", "sindarov")},
            "prediction_counts": dict(counts), "sessions": details, "predictions": rows}


def archived_scores(number, game, run):
    report = []
    forced = {ply for ply, (_, _, _, _, legal) in enumerate(v3_live.final_positions(game)) if len(legal) == 1}
    for path, _, rows, partial in sessions(number, run):
        scored = [r for r in rows if r.get("type") == "reveal"]
        if any(not 0 <= r["ply"] < len(game["moves"]) or r["actual_uci"] != game["moves"][r["ply"]] for r in scored):
            raise ValueError(f"Archived reveal does not match the official PGN: {path.parent.name}")
        active = [row for row in scored if row["active"]]
        nonforced = [row for row in active if row["ply"] not in forced]
        report.append({"session": path.parent.name, "archived_all": len(scored),
                       "archived_all_hits": sum(row["v1"]["rank"] == 1 for row in scored),
                       "archived_active": len(active), "archived_active_hits": sum(r["v1"]["rank"] == 1 for r in active),
                       "archived_active_nonforced": len(nonforced),
                       "archived_active_nonforced_hits": sum(r["v1"]["rank"] == 1 for r in nonforced),
                       "incomplete_tail_bytes": partial})
    return {"classification": "legacy-unverified", "round": number, "sessions": report, "result": game["result"]}


def cumulative(run):
    grouped = defaultdict(lambda: {"rounds": [], "rows": [], "version": None})
    for path in sorted((DATA / "reports").glob("v3_live_round[0-9][0-9].json")):
        value = json.loads(path.read_bytes())
        if value["classification"] != "strict-public-receipt":
            continue
        run.artifact(path, input=True)
        group = grouped[value["pipeline_sha256"]]
        group["version"] = value["version"]
        group["rounds"].append(value["round"])
        group["rows"].extend(value["predictions"])
    result = {key: {"version": group["version"], "rounds": group["rounds"],
                    "metrics": v3_live.summarize(group["rows"])} for key, group in grouped.items()}
    path = DATA / "reports/v3_live_cumulative.json"
    atomic_write_json(path, result)
    run.artifact(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.round <= 14:
        parser.error("a classical round between 1 and 14 is required")
    with RunRecord(Path(__file__), vars(args)) as run:
        target = DATA / "reports" / f"v3_live_round{args.round:02}.json"
        published = guard.CHAMPIONSHIP / f"round{args.round:02}_complete.json"
        if published.is_file():
            if sha256_file(target) != guard._read(published)["report_sha256"]:
                raise ValueError("The published championship accuracy report has changed")
            run.artifact(target, input=True)
            run.log(f"Game {args.round} already has a verified postgame report at {target}")
            return
        game = final_game(args.round, run)
        report = strict_scores(args.round, game, run) if args.round >= 8 else archived_scores(args.round, game, run)
        atomic_write_json(target, report)
        run.artifact(target)
        if args.round >= 8:
            cumulative(run)
        run.log(f"Round {args.round}: {report['classification']}. {report.get('metrics', report['sessions'])}")


if __name__ == "__main__":
    main()
