"""Enforce the match compute windows using local dates and verified results."""

from datetime import date, datetime, time
import json
from zoneinfo import ZoneInfo

from .hashing import sha256_file
from .io import append_jsonl_fsync
from .paths import CONFIGS, DATA, LEGACY_MODELS, ROOT
from .runrec import utc_now


SCHEDULE = CONFIGS / "schedule.json"
MATCH_STATE = CONFIGS / "match_state.json"
LIVE_RUNS = LEGACY_MODELS / "live_spectator_unified"
OVERRIDE_LOG = DATA / "logs/heavy_window_overrides.jsonl"
CHAMPIONSHIP = DATA / "championship"
FINAL_RESULTS = {"1-0", "0-1", "1/2-1/2"}


class HeavyWindowClosed(RuntimeError):
    pass


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _inputs(now):
    schedule = _read(SCHEDULE)
    now = utc_now() if now is None else now
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("Pass a timezone-aware datetime")
    local = now.astimezone(ZoneInfo(schedule["timezone"]))
    state = _read(MATCH_STATE) if MATCH_STATE.exists() else {}
    return schedule, local, state


def _eligible_days(schedule, state):
    standings = state.get("before_round", {})
    clinch = min((int(k) for k, score in standings.items() if max(score.values()) >= 7.5), default=16)
    for day in schedule["game_days"]:
        if day["round"] < clinch:
            yield day
    if clinch > 15 and schedule.get("tiebreak"):
        yield schedule["tiebreak"]


def _finished(day, state):
    result = state.get("results", {}).get(str(day["round"]), {}).get("result")
    if result not in FINAL_RESULTS:
        return False
    if championship_managed():
        try:
            receipt = _read(CHAMPIONSHIP / f"round{day['round']:02}_complete.json")
            source = state["sources"][str(day["round"])]
            report = DATA / "reports" / f"v3_live_round{day['round']:02}.json"
            return (receipt["round_id"] == day["round_id"] and receipt["result"] == result
                    and receipt["pgn_sha256"] == source["sha256"]
                    and sha256_file(ROOT / source["pgn"]) == source["sha256"]
                    and sha256_file(report) == receipt["report_sha256"])
        except (OSError, ValueError, KeyError):
            return False
    for path in LIVE_RUNS.glob("live_*/live_report.json"):
        try:
            with path.with_name("events.jsonl").open(encoding="utf-8") as stream:
                config = json.loads(stream.readline())
            if config.get("mode") != "live" or config.get("round_id") != day["round_id"] or config.get("round") != day["round"]:
                continue
            report = _read(path)
            if (report.get("status") == "finished"
                    and report.get("context_extension", {}).get("observed_final_result") == result):
                return True
        except (OSError, ValueError):
            continue
    return False


def championship_managed():
    return (CHAMPIONSHIP / "enabled.json").is_file()


def is_game_day(now=None):
    schedule, local, state = _inputs(now)
    return any(day["date"] == local.date().isoformat() for day in _eligible_days(schedule, state))


def in_blackout(now=None):
    schedule, local, state = _inputs(now)
    start = time.fromisoformat(schedule["blackout_start"])
    today = local.date().isoformat()
    managed = championship_managed()
    return any((day["date"] == today and local.time() >= start or managed and day["date"] < today)
               and not _finished(day, state) for day in _eligible_days(schedule, state))


def stop_deadline(now=None):
    schedule, local, state = _inputs(now)
    stop = time.fromisoformat(schedule["stop_jobs_by"])
    days = (date.fromisoformat(day["date"]) for day in _eligible_days(schedule, state)
            if day["date"] >= local.date().isoformat() and not _finished(day, state))
    next_day = min(days, default=None)
    return None if next_day is None else datetime.combine(next_day, stop, local.tzinfo)


def require_heavy_window(now=None, *, override_window=None):
    now = utc_now() if now is None else now
    if not in_blackout(now):
        return
    if not override_window or not override_window.strip():
        raise HeavyWindowClosed("Game-day compute blackout is active")
    append_jsonl_fsync(OVERRIDE_LOG, {"utc": now.isoformat(), "reason": override_window.strip()})
