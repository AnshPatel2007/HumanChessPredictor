from collections.abc import Iterable
import math

import chess


TARGETS = {"gukesh", "sindarov"}


def replay(history: Iterable[str]) -> chess.Board:
    board = chess.Board()
    for move in history:
        board.push_uci(move)
    return board


def has_choice(board):
    moves = iter(board.legal_moves)
    next(moves, None)
    return next(moves, None) is not None


def stage_for(schedule, move):
    if not schedule:
        return None, 0, 0
    for index, stage in enumerate(schedule):
        length = stage["moves"]
        if length is None:
            return None, stage["increment"], 0
        if move <= length:
            bonus = schedule[index + 1]["seconds"] if move == length and index + 1 < len(schedule) else 0
            return length - move + 1, stage["increment"], bonus
        move -= length
    return None, schedule[-1]["increment"], 0


class ClockHistory:
    """Clocks and think times from the prefix visible before the current move."""

    def __init__(self, schedule):
        start = schedule[0]["seconds"] if schedule else None
        self.schedule = schedule
        self.clocks = [start, start]
        self.thinks = [None, None]
        self.missing = 0
        self.increases = 0
        self.bad = False

    def before(self, ply):
        side = ply % 2
        mover, opp = self.clocks[side], self.clocks[1 - side]
        to_control, _, _ = stage_for(self.schedule, ply // 2 + 1)
        valid = (not self.bad and self.increases <= 3 and self.missing <= .05 * ply
                 and mover is not None and opp is not None)
        return dict(clock_mover_s=mover if valid else None, clock_opp_s=opp if valid else None,
                    moves_to_control=to_control, clock_missing=not valid,
                    own_think_s=self.thinks[side] if valid else None,
                    opp_think_s=self.thinks[1 - side] if valid else None)

    def observe(self, ply, clock):
        side = ply % 2
        before = self.clocks[side]
        self.clocks[side], self.thinks[side] = clock, None
        if clock is None:
            self.missing += 1
            return
        if not math.isfinite(clock) or clock < 0:
            self.bad = True
            return
        if before is not None:
            _, increment, bonus = stage_for(self.schedule, ply // 2 + 1)
            think = before - clock + increment + bonus
            self.increases += think < 0
            self.bad |= think < -5
            self.thinks[side] = max(0, think)


def position_rows(game, selected, match_before):
    if not all(game[f"{side}_elo"] and game[f"{side}_elo"] > 0 for side in ("white", "black")):
        raise ValueError(f"Missing Elo for selected game {game['game_id']}")
    moves = game["moves_uci"]
    snapshots = game["clocks_s"] or []
    clock = ClockHistory(game["tc_schedule"])
    board = chess.Board()
    plies = set(selected)
    for ply, played in enumerate(moves[:max(plies) + 1]):
        if ply in plies:
            side = "white" if board.turn else "black"
            match = match_before.get(game["round_number"]) if game["split"] == "WCC-RETRO" else None
            date = game["date_best"]
            yield {
                "pos_id": f"{game['game_id']}:{ply}", "game_id": game["game_id"], "ply": ply,
                "split": game["split"], "event_key": game["event_key"], "date": date.isoformat() if date else None,
                "player": game[f"{side}_key"], "target": game[f"{side}_target"], "white_elo": game["white_elo"],
                "black_elo": game["black_elo"], "format": game["format"], "in_dsc_window": game["in_dsc_window"],
                "history": list(moves[:ply]), "played": played, "forced": not has_choice(board),
                "match_round": game["round_number"] if match else None,
                "match_games_left": match[1] if match else None,
                "match_score_diff": (match[0] if board.turn else -match[0]) if match else None,
                **clock.before(ply),
            }
        clock.observe(ply, snapshots[ply] if ply < len(snapshots) else None)
        board.push_uci(played)


def earlier_match_scores(games):
    """The first result affects round two onwards, and never its own features."""
    scores = {}
    gukesh_diff = 0
    for game in sorted(games, key=lambda game: game["round_number"]):
        number = game["round_number"]
        white_is_gukesh = game["white_target"] == "gukesh"
        scores[number] = (gukesh_diff if white_is_gukesh else -gukesh_diff, 15 - number)
        result = game["result"]
        if result not in {"1-0", "0-1", "1/2-1/2"}:
            raise ValueError(f"Unknown WCC result in completed round {number}")
        change = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}[result]
        gukesh_diff += change if white_is_gukesh else -change
    return scores
