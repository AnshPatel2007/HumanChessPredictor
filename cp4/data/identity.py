from collections import defaultdict
import re

from collect_lichess import PLAYERS, normalize
from prepare_dataset_v2 import canonical_id


TARGET_BY_ID = {fide: player for player, (fide, _) in PLAYERS.items()}


def side_identity(headers, side):
    name = headers.get(side, "")
    given = headers.get(side + "FideId") or headers.get(side + "FIDEId") or ""
    fide = canonical_id(given)
    if fide in ("0", "00000000"):
        fide = None
    normalized = normalize(re.sub(r"\s*\((?:IND|UZB)\)\s*$", "", name, flags=re.I))
    try:
        elo = int(headers.get(side + "Elo", "?"))
    except ValueError:
        elo = None
    if elo is not None and not 1 <= elo <= 4000:
        elo = None
    if fide is not None:
        confidence = "fide_id" if given.strip().isdigit() else "fide_url"
        return name, fide, f"fide:{fide}", elo, TARGET_BY_ID.get(fide), confidence

    candidate = None
    for player, (_, aliases) in PLAYERS.items():
        if normalized in aliases:
            candidate = player
            break
    if candidate is None:
        tokens = set(normalized.split())
        if "gukesh" in tokens:
            candidate = "gukesh"
        elif "sindarov" in tokens and tokens & {"javokhir", "javohir", "javokhirbek", "j"}:
            candidate = "sindarov"
    return name, None, f"name:{normalized}", elo, candidate, "name_loose" if candidate else "none"


def _trajectory(entries, when):
    earlier = next(((day, elo) for day, elo in reversed(entries) if day <= when), None)
    later = next(((day, elo) for day, elo in entries if day >= when), None)
    if earlier is None or later is None:
        day, elo = earlier or later
        return elo if abs((day - when).days) <= 60 else None
    if earlier[0] == later[0]:
        return earlier[1]
    span = (later[0] - earlier[0]).days
    return earlier[1] + (later[1] - earlier[1]) * (when - earlier[0]).days / span


def corroborate_targets(rows):
    evidence, ratings = set(), defaultdict(dict)
    for row in rows:
        for side in ("white", "black"):
            player = row[f"{side}_target"]
            elo = row[f"{side}_elo"]
            if player and row[f"{side}_identity"] in {"fide_id", "fide_url"}:
                evidence.add((player, row["event_key"]))
                if elo is not None:
                    ratings[player].setdefault(row["date_best"], elo)
    trajectories = {name: sorted(entries.items()) for name, entries in ratings.items()}
    for row in rows:
        for side in ("white", "black"):
            player = row[f"{side}_target"]
            if row[f"{side}_identity"] != "name_loose" or (player, row["event_key"]) not in evidence:
                continue
            alias = row[f"{side}_key"].removeprefix("name:")
            fide, aliases = PLAYERS[player]
            if alias not in aliases or len(alias.split()) < 2 or not trajectories.get(player):
                continue
            elo = row[f"{side}_elo"]
            expected = _trajectory(trajectories[player], row["date_best"])
            if elo is not None and expected is not None and abs(elo - expected) <= 150:
                row[f"{side}_key"] = f"fide:{fide}"
                row[f"{side}_identity"] = "name_strict"
    return trajectories
