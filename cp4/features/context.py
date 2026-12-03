from math import log, log1p

import chess
import numpy as np


PIECE_VALUE = dict(zip(chess.PIECE_TYPES, (1, 3, 3, 5, 9, 0), strict=True))


def material(board):
    counts = {color: sum(PIECE_VALUE[piece] * len(board.pieces(piece, color))
                         for piece in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN))
              for color in (board.turn, not board.turn)}
    balance = counts[board.turn] - counts[not board.turn]
    balance += len(board.pieces(chess.PAWN, board.turn)) - len(board.pieces(chess.PAWN, not board.turn))
    return sum(counts.values()), balance


def context(record, board, probs, deep, root, shallow, dsc_best):
    nonpawn, balance = material(board)
    opening = record["ply"] < 20
    endgame = not opening and nonpawn <= 26
    to_control, remaining = record["moves_to_control"], record["clock_mover_s"]
    pressure = remaining is not None and to_control is not None and remaining <= 300 and to_control >= 5
    mover, opp = (record["white_elo"], record["black_elo"]) if board.turn else (record["black_elo"], record["white_elo"])
    lead, games_left = record["match_score_diff"], record["match_games_left"]
    best_es = root[0]["es"] if root else 0
    max_cp = max((line["cp"] for line in deep), default=0)
    within = sum(max_cp - line["cp"] <= 25 for line in deep)
    return dict(mover_elo=mover, opp_elo=opp, elo_diff=(mover - opp) / 100,
                format_classical=record["format"] == "classical", format_rapid=record["format"] == "rapid",
                format_blitz=record["format"] == "blitz", ply=record["ply"] / 100,
                phase_opening=opening, phase_middle=not (opening or endgame), phase_end=endgame,
                nonpawn_material=nonpawn / 62, material_balance=balance / 10,
                dsc_entropy=-float(np.sum(probs * np.log(probs))), dsc_maxp=float(probs.max()),
                n_legal=len(probs) / 50, in_check=board.is_check(), in_dsc_window=record["in_dsc_window"],
                clock_mover=log1p((remaining or 0) / 60), clock_opp=log1p((record["clock_opp_s"] or 0) / 60),
                moves_to_control=(to_control or 0) / 40, budget_per_move=log(max(1, remaining / to_control))
                if remaining is not None and to_control else 0, own_think=log1p(record["own_think_s"] or 0),
                opp_think=log1p(record["opp_think_s"] or 0), clock_missing=record["clock_missing"],
                sudden_death=to_control is None and remaining is not None, time_pressure=pressure,
                is_match=games_left is not None, score_diff=(lead or 0) / 2, games_left=(games_left or 0) / 14,
                must_win=lead is not None and lead <= -1 and games_left <= 4, has_player_embedding=False,
                es_root_best=best_es, eval_losing=bool(root and best_es < .30),
                eval_equal=bool(root and .30 <= best_es <= .70), eval_winning=bool(root and best_es > .70),
                dsc_sf_top1_agree=bool(deep and deep[0]["move"] == dsc_best), n_within_25cp=within,
                es_shallow_best=shallow[0]["es"] if shallow else 0,
                shallow_gap_es=shallow[0]["es"] - shallow[1]["es"] if len(shallow) > 1 else 0,
                complexity_high=within >= 3, sh_deep_best_disagree=bool(deep and shallow and
                                                                      shallow[0]["move"] != deep[0]["move"]))
