"""Resolve format and clock evidence from broadcast metadata."""

import math
import re

from recover_event_metadata import RULES
from train_clock_context_v2 import parse_control


WCC_SLUG = "fide-world-chess-championship-2026"
WCC_CONTROL = [(40, 7200, 0), (None, 1800, 30)]
FAST = re.compile(r"\b(armageddon|bullet|blitz|rapid|tie[- ]?breaks?)\b", re.I)
ONLINE = re.compile(r"\bonline\b|chess\.com|titled tuesday|lichess titled|bullet|cct online", re.I)


def _clock_format(seconds):
    if seconds >= 3600:
        return "classical"
    if seconds >= 600:
        return "rapid"
    return "blitz"


def _schedule(raw):
    delegated = parse_control(raw)
    if delegated:
        return list(delegated)
    match = re.fullmatch(r"(\d+)\s*(?:m|min)\s*(?:\+\s*(\d+)\s*s)?", raw.strip().lower())
    if match:
        return [(None, int(match[1]) * 60, int(match[2] or 0))]
    match = re.fullmatch(r"(\d{3,4})(?:\s*\+\s*(\d+))?", raw.strip())
    if match and int(match[1]) >= 180:
        return [(None, int(match[1]), int(match[2] or 0))]
    return None


def classify(headers, clocks, slug, round_number, day, round_name=""):
    raw = headers.get("TimeControl", "")
    if slug == WCC_SLUG and round_number in range(1, 15):
        return "classical", "fide_wcc_regulations", WCC_CONTROL, None
    text = " ".join((slug, round_name, headers.get("Event", ""), headers.get("BroadcastName", "")))
    tags = {match.lower().replace("-", "").replace(" ", "") for match in FAST.findall(text)}
    first = [next((clock for clock in clocks[color::2] if clock is not None), None) for color in (0, 1)]
    clock_vote = None
    if all(clock is not None for clock in first) and _clock_format(first[0]) == _clock_format(first[1]):
        clock_vote = _clock_format(first[0])
    schedule = _schedule(raw)
    if "armageddon" in tags:
        return "armageddon", "broadcast_label", schedule, None
    if "bullet" in tags or "blitz" in tags or "rapid" in tags:
        explicit = "blitz" if tags & {"blitz", "bullet"} else "rapid"
        conflict = "format_conflict" if clock_vote and clock_vote != explicit else None
        return explicit, "broadcast_label", schedule, conflict
    if tags & {"tiebreak", "tiebreaks"}:
        if clock_vote in {"blitz", "rapid"}:
            return clock_vote, "tiebreak_and_clocks", schedule, None
        return "unknown", "tiebreak_label", schedule, "format_conflict" if clock_vote else None
    if clock_vote:
        return clock_vote, "first_clocks", schedule, None
    if schedule:
        return _clock_format(schedule[0][1]), "time_control", schedule, None
    for year, _, event_slug, last_round, control, _, _, _ in RULES:
        if day and day.year == year and slug == event_slug and 1 <= round_number <= last_round:
            return "classical", "verified_event_rules", _schedule(control or ""), None
    return "unknown", "insufficient_evidence", None, None


def venue(headers, slug):
    site = headers.get("Site", "")
    if ONLINE.search(" ".join((slug, site, headers.get("Event", ""), headers.get("BroadcastName", "")))):
        return "online"
    if slug == WCC_SLUG:
        return "otb"
    if not site or site == "?" or site.startswith(("http://", "https://")):
        return "unknown"
    return "otb"


def clocks_valid(clocks, schedule):
    if not clocks or sum(clock is None for clock in clocks) > 0.05 * len(clocks):
        return False
    previous = [None, None] if schedule is None else [schedule[0][1]] * 2
    unexplained = 0
    for ply, clock in enumerate(clocks):
        side = ply % 2
        before, previous[side] = previous[side], clock
        if clock is None:
            continue
        if clock < 0 or not math.isfinite(clock):
            return False
        if before is None:
            continue
        grant = increment = 0
        if schedule is not None:
            move = ply // 2 + 1
            for i, (count, _, increment) in enumerate(schedule):
                if count is None or move <= count:
                    if count == move and i + 1 < len(schedule):
                        grant = schedule[i + 1][1]
                    break
                move -= count
        unexplained += clock > before + increment + grant
        if schedule is not None and clock > before + increment + grant + 5:
            return False
    return unexplained <= 3
