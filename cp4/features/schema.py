import numpy as np


MOVE = {
    "H": ("dsc_logp", "dsc_p", "dsc_rank", "dsc_gap_to_top", "is_dsc_top1"),
    "ED": ("es_deep", "regret_es", "regret_cp", "cp_deep", "deep_rank", "is_deep_best", "within_10cp",
           "within_25cp", "within_50cp", "mate_for", "mate_against", "deep_missing"),
    "ER": ("root_listed", "root_rank", "root_regret_cp", "is_root_best"),
    "ES": ("sh_listed", "sh_rank", "sh_regret_cp", "is_sh_best"),
    "EX": ("sh_minus_deep", "hidden_good", "tempting_bad", "only_move", "refutation_is_capture", "refutation_is_check"),
    "M": ("is_capture", "captured_value", "is_recapture", "gives_check", "is_promotion", "is_castle", "piece_pawn",
          "piece_knight", "piece_bishop", "piece_rook", "piece_queen", "piece_king", "same_piece_as_last_own_move",
          "is_retreat", "move_distance", "centrality", "pawn_advance_rank", "pawn_storm", "king_move_noncastle",
          "queen_trade_offer", "queen_trade_accept", "equal_exchange", "creates_threat", "rook_to_open_file",
          "rook_to_semi_open_file", "loses_castling_rights", "repeats_position", "reverses_last_own_move"),
    "R": ("player_move_count", "player_freq_m", "player_position_count", "elite_move_count", "elite_freq_m",
          "elite_position_count", "match_move_count"),
}
CONTEXT = {
    "board": ("mover_elo", "opp_elo", "elo_diff", "format_classical", "format_rapid", "format_blitz", "ply",
              "phase_opening", "phase_middle", "phase_end", "nonpawn_material", "material_balance", "dsc_entropy",
              "dsc_maxp", "n_legal", "in_check", "in_dsc_window"),
    "clock": ("clock_mover", "clock_opp", "moves_to_control", "budget_per_move", "own_think", "opp_think",
              "clock_missing", "sudden_death", "time_pressure"),
    "match": ("is_match", "score_diff", "games_left", "must_win", "has_player_embedding"),
    "ER": ("es_root_best", "eval_losing", "eval_equal", "eval_winning", "dsc_sf_top1_agree"),
    "ED": ("n_within_25cp", "complexity_high"),
    "ES": ("es_shallow_best", "shallow_gap_es"),
    "EX": ("sh_deep_best_disagree",),
}
OTHER = ("n_outside", "log_mass", "outside_maxp", "outside_captures", "outside_checks")
MOVE_NAMES = tuple(name for names in MOVE.values() for name in names)
CONTEXT_NAMES = tuple(name for names in CONTEXT.values() for name in names)
ENGINE_GROUPS = {"ED", "ER", "ES", "EX"}
VARIANTS = {"full": ENGINE_GROUPS, "gated": ENGINE_GROUPS, "deep": {"ED", "ER", "EX"},
            "shallow": {"ES"}, "noeng": set()}


def select(values, names):
    return np.array([values[name] for name in names], dtype=np.float32)


def specification():
    return {space: [{"name": name, "group": group, "normalization": "POP-TRAIN z-score"}
                    for group, names in groups.items() for name in names]
            for space, groups in (("X", MOVE), ("Cx", CONTEXT), ("U", {"OTHER": OTHER}))}
