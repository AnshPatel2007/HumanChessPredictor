"""Game deduplication with retained provenance and an explicit decision log."""

from collections import defaultdict


def _quality(row):
    return (
        row["result"] in {"1-0", "0-1", "1/2-1/2"},
        row["n_plies"],
        sum(clock is not None for clock in row["clocks_s"]),
        row["source"] == "lichess_broadcast_api",
        row["white_fide"] is not None and row["black_fide"] is not None,
    )


def _prefix(a, b):
    short, long = sorted((a["moves_uci"], b["moves_uci"]), key=len)
    return len(short) >= 12 and len(short) < len(long) and long[:len(short)] == short


def _decision(winner, loser, action):
    return {"action": action, "kept_id": winner["game_id"], "other_id": loser["game_id"],
            "kept_file": winner["source_file"], "kept_index": winner["source_index"],
            "other_file": loser["source_file"], "other_index": loser["source_index"]}


def reduce_games(rows):
    exact = {}
    decisions, aliases = [], {}
    for row in rows:
        game_id = row["game_id"]
        existing = exact.get(game_id)
        if existing is None:
            exact[game_id] = row
            continue
        winner, loser = sorted((existing, row), key=_quality, reverse=True)
        targets = {name for side in ("white", "black") for name in (winner[f"{side}_target"], loser[f"{side}_target"]) if name}
        winner_targets = {winner[f"{side}_target"] for side in ("white", "black")} - {None}
        if targets != winner_targets:
            winner["quarantine_reason"] = "exact_duplicate_target_conflict"
        exact[game_id] = winner
        decisions.append(_decision(winner, loser, "exact"))

    by_site, by_board = defaultdict(list), defaultdict(list)
    for row in exact.values():
        if row["lichess_game_id"]:
            by_site[row["lichess_game_id"]].append(row)
        if row["round"] not in ("", "?") and row["event_key"]:
            key = (row["event_key"], row["round"], row["white_key"], row["black_key"])
            by_board[key].append(row)

    for bucket, same_uid in ((by_site, True), (by_board, False)):
        for group in bucket.values():
            ordered = sorted(group, key=_quality, reverse=True)
            for i, winner in enumerate(ordered[:-1]):
                if winner["game_id"] not in exact:
                    continue
                for loser in ordered[i + 1:]:
                    other_id = loser["game_id"]
                    if other_id not in exact:
                        continue
                    if same_uid or _prefix(winner, loser):
                        action = "prefix" if _prefix(winner, loser) else "same_broadcast_board"
                        decisions.append(_decision(winner, loser, action))
                        if winner["white_target"] != loser["white_target"] or winner["black_target"] != loser["black_target"]:
                            winner["quarantine_reason"] = "dedup_identity_conflict"
                        aliases[other_id] = winner["game_id"]
                        del exact[other_id]
                    elif winner["lichess_game_id"] is None or loser["lichess_game_id"] is None:
                        decisions.append(_decision(winner, loser, "possible_duplicate_retained"))
    return list(exact.values()), decisions, aliases


def canonical_game_id(game_id, aliases):
    while game_id in aliases:
        game_id = aliases[game_id]
    return game_id
