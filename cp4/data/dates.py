"""Chronology from published schedules, broadcast metadata, and archive dates."""

from collections import defaultdict
from datetime import date, datetime, timezone
import json
import re
from urllib.parse import unquote, urlsplit

import requests

from collect_lichess import normalize
from cp4.common.io import atomic_write_json, read_jsonl
from cp4.common.paths import CONFIGS, DATA, ROOT

from .sources import USER_AGENT, public_get
from .timecontrol import WCC_SLUG


ROUND_ID = re.compile(r"[A-Za-z0-9]{8}")
WCC_TOUR_ID = "qfkdt8mn"
AUDIT = ROOT / "data/audit/audit_records.jsonl"
ROUND_CACHE = DATA / "meta/rounds"


def pgn_date(headers):
    for tag in ("UTCDate", "Date"):
        try:
            return date.fromisoformat(headers.get(tag, "").replace(".", "-")), tag
        except ValueError:
            continue
    return None, None


def month_mid(month):
    return date.fromisoformat(month + "-15")


def broadcast(header):
    for value in (header.get("GameURL"), header.get("BroadcastURL"), header.get("Site")):
        if not value:
            continue
        parsed = urlsplit(value)
        parts = parsed.path.strip("/").split("/")
        if parsed.hostname not in {"lichess.org", "www.lichess.org"} or parts[0] != "broadcast":
            continue
        if len(parts) in (4, 5) and ROUND_ID.fullmatch(parts[3]):
            game_id = parts[4] if len(parts) == 5 and ROUND_ID.fullmatch(parts[4]) else None
            return unquote(parts[1]), unquote(parts[2]), parts[3], game_id
    return "", "", None, None


def event_key(headers, slug, day):
    name = slug or headers.get("BroadcastName") or headers.get("Event", "")
    return f"{normalize(name)}|{day.year}"


def wcc_dates(run):
    path = CONFIGS / "schedule.json"
    run.artifact(path, input=True)
    schedule = json.loads(path.read_text(encoding="utf-8"))
    return {row["round_id"]: date.fromisoformat(row["date"])
            for row in schedule["completed_rounds_at_handoff"] + schedule["game_days"]}


def _round_list(html, expected_id):
    for match in re.finditer(r'"rounds"\s*:\s*', html):
        try:
            rounds, _ = json.JSONDecoder().raw_decode(html[match.end():])
        except ValueError:
            continue
        if not isinstance(rounds, list) or not all(isinstance(row, dict) for row in rounds):
            continue
        if not any(row.get("id") == expected_id for row in rounds):
            continue
        return {row["id"]: row["startsAt"] for row in rounds
                if ROUND_ID.fullmatch(str(row.get("id"))) and isinstance(row.get("startsAt"), int)}
    return {}


def _tour_id(html):
    match = re.search(r'"tour"\s*:\s*\{\s*"id"\s*:\s*"([A-Za-z0-9]{8})"', html)
    return match[1] if match else None


def fetch_target_rounds(rows, run):
    """Fetch one public round list per target event and cache only timing metadata."""
    events = defaultdict(dict)
    for row in rows:
        if row["round_id"] and row["broadcast_slug"] != WCC_SLUG and (row["white_target"] or row["black_target"]):
            events[row["event_key"]][row["round_id"]] = row["round_url"]
    known, tours = {}, {}
    failures = 0
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        for rounds in (events[key] for key in sorted(events)):
            remaining = set(rounds)
            for round_id, url in sorted(rounds.items()):
                if round_id not in remaining:
                    continue
                path = ROUND_CACHE / f"{round_id}.json"
                if path.exists():
                    cached = json.loads(path.read_text(encoding="utf-8"))
                    starts = cached["starts_at_ms"]
                    tour_id = cached.get("tour_id")
                    run.artifact(path, input=True)
                else:
                    try:
                        with public_get(session, url, run) as response:
                            response.raise_for_status()
                            starts = _round_list(response.text, round_id)
                            tour_id = _tour_id(response.text) if starts else None
                    except requests.RequestException:
                        starts, tour_id = {}, None
                    atomic_write_json(path, {"url": url, "starts_at_ms": starts, "tour_id": tour_id})
                    run.artifact(path)
                if not starts:
                    failures += 1
                    # Historical broadcasts can be gone. Fall back to audited PGN dates.
                    break
                remaining.difference_update(starts)
                known.update({key: datetime.fromtimestamp(value / 1000, timezone.utc).date()
                              for key, value in starts.items()})
                if tour_id:
                    tours.update(dict.fromkeys(starts, tour_id))
    run.log(f"Target round dates: {len(known):,} scheduled rounds resolved, {failures:,} event lookups fell back")
    return known, tours


def twic_dates(run):
    """Read only date metadata keyed by the prior audit's game identifiers."""
    run.artifact(AUDIT, input=True)
    reported = defaultdict(set)
    open_ids, twic_ids = set(), set()
    for row in read_jsonl(AUDIT):
        fingerprint = row.get("move_fingerprint")
        if not fingerprint:
            continue
        if row.get("source") == "twic":
            twic_ids.add(fingerprint)
            day, _ = pgn_date(row["headers"])
            if day is not None:
                reported[fingerprint].add(day)
        else:
            open_ids.add(fingerprint)
    return reported, len(twic_ids - open_ids)


def assign(rows, verified, target_rounds, cross_check, *, tours=None):
    tours = tours or {}
    groups = defaultdict(set)
    for row in rows:
        known_tour = WCC_TOUR_ID if row["broadcast_slug"] == WCC_SLUG else tours.get(row["round_id"])
        if known_tour:
            groups[row["event_key"]].add(known_tour)
    months, dates, rounds = {}, defaultdict(set), defaultdict(set)
    for row in rows:
        group = groups.get(row["event_key"], set())
        tour_id = tours.get(row["round_id"]) or (next(iter(group)) if len(group) == 1 else None)
        row["tour_id"] = tour_id
        if tour_id:
            row["event_key"] = tour_id
        key = row["event_key"]
        months[key] = min(row["dump_month"], months.get(key, row["dump_month"]))
        if row["pgn_date"]:
            dates[key].add(row["pgn_date"])
        rounds[key].add(row["round_id"] or row["round"])
    for row in rows:
        key, round_id = row["event_key"], row["round_id"]
        row["event_month"] = months[key]
        if round_id in verified:
            row["date_best"], row["date_source"] = verified[round_id], "fide_schedule"
        elif round_id in target_rounds:
            row["date_best"], row["date_source"] = target_rounds[round_id], "lichess_round_schedule"
        elif row["pgn_date"] is not None:
            row["date_best"], row["date_source"] = row["pgn_date"], row["pgn_date_tag"]
        else:
            row["date_best"], row["date_source"] = month_mid(row["dump_month"]), "dump_month"
        day = row["date_best"]
        external = cross_check.get(row["game_id"], ())
        conflict = bool(external) and all(abs((day - other).days) > 3 for other in external)
        row["twic_date_conflict"] = conflict
        row["date_uncertain"] = conflict or (row["date_source"] not in {"fide_schedule", "lichess_round_schedule"}
                                             and (row["pgn_date"] is None or abs((day - month_mid(row["dump_month"])).days) > 31
                                                  or (len(dates[key]) == 1 and len(rounds[key]) > 1)))
        row["in_dsc_window"] = day < date(2026, 9, 1)
