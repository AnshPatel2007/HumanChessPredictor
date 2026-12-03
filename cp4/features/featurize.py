from datetime import date
from math import log1p

import chess
import numpy as np
from scipy.special import logsumexp

from . import schema
from .candidates import candidate_moves
from .context import PIECE_VALUE, context


def board_and_past(history):
    board, past = chess.Board(), set()
    for move in history:
        past.add(board._transposition_key())
        board.push_uci(move)
    return board, past


def _king_pressure(board, move, mover):
    own, foe = board.king(mover), board.king(not mover)
    if own is None or foe is None:
        return False
    own_file, foe_file, move_file = map(chess.square_file, (own, foe, move.to_square))
    return abs(move_file - foe_file) <= 1 or ((own_file < 4) != (foe_file < 4) and (move_file < 4) == (foe_file < 4))


def semantics(board, move, past, reply_uci):
    turn, source, destination = board.turn, move.from_square, move.to_square
    piece = board.piece_type_at(source)
    capture = board.is_capture(move)
    victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(destination) if capture else None
    castle = board.is_castling(move)
    previous = board.peek() if board.move_stack else None
    own = board.move_stack[-2] if len(board.move_stack) >= 2 else None
    rights = board.castling_rights & board.occupied_co[turn]
    file = chess.square_file(destination)
    rank = chess.square_rank(destination)
    advanced = rank if turn else 7 - rank
    delta = advanced - (chess.square_rank(source) if turn else 7 - chess.square_rank(source))
    storm = piece == chess.PAWN and delta > 0 and _king_pressure(board, move, turn)
    board.push(move)
    try:
        recaptured = victim is not None and victim == piece and any(
            reply.to_square == destination for reply in board.generate_legal_captures())
        own_queen = tuple(board.pieces(chess.QUEEN, turn))
        queen_offer = piece == chess.QUEEN and destination in own_queen and board.is_attacked_by(turn, destination) and any(
            board.is_legal(chess.Move(square, destination)) for square in board.pieces(chess.QUEEN, not turn))
        threat = False
        moved_piece = board.piece_type_at(destination)
        if moved_piece is not None:
            for victim_square in board.attacks(destination) & board.occupied_co[not turn]:
                attack_value = PIECE_VALUE[board.piece_type_at(victim_square)]
                if attack_value and (attack_value > PIECE_VALUE[moved_piece] or
                                     not board.is_attacked_by(not turn, victim_square)):
                    threat = True
                    break
        rook = moved_piece == chess.ROOK and (piece == chess.ROOK or move.promotion == chess.ROOK)
        file_mask = chess.BB_FILES[file]
        own_pawn = bool(file_mask & board.pawns & board.occupied_co[turn])
        enemy_pawn = bool(file_mask & board.pawns & board.occupied_co[not turn])
        reply = chess.Move.from_uci(reply_uci) if reply_uci else None
        if reply and not board.is_legal(reply):
            raise ValueError("Illegal Stockfish reply for feature position")
        move_flags = dict(is_capture=capture, captured_value=PIECE_VALUE.get(victim, 0) / 9,
                          is_recapture=bool(capture and previous and previous.to_square == destination),
                          gives_check=board.is_check(), is_promotion=move.promotion is not None, is_castle=castle,
                          same_piece_as_last_own_move=bool(own and own.to_square == source), is_retreat=delta < 0,
                          move_distance=chess.square_distance(source, destination) / 7,
                          centrality=1 - max(abs(3.5 - file), abs(3.5 - rank)) / 3.5,
                          pawn_advance_rank=advanced / 7 if piece == chess.PAWN else 0, pawn_storm=storm,
                          king_move_noncastle=piece == chess.KING and not castle, queen_trade_offer=queen_offer,
                          queen_trade_accept=piece == chess.QUEEN and victim == chess.QUEEN,
                          equal_exchange=recaptured, creates_threat=threat, rook_to_open_file=rook and not (own_pawn or enemy_pawn),
                          rook_to_semi_open_file=rook and not own_pawn and enemy_pawn,
                          loses_castling_rights=bool(rights & ~board.castling_rights),
                          repeats_position=board._transposition_key() in past,
                          reverses_last_own_move=bool(own and own.to_square == source and own.from_square == destination))
        move_flags.update({f"piece_{chess.piece_name(kind)}": piece == kind for kind in chess.PIECE_TYPES})
        return move_flags, (bool(reply and board.is_capture(reply)), bool(reply and board.gives_check(reply)))
    finally:
        board.pop()


def ranks(lines):
    return {line["move"]: (index, line) for index, line in enumerate(lines, 1)}


def search_features(prefix, lookup, lines, move):
    if not lines:
        return {f"{prefix}_listed": False, f"{prefix}_rank": 0, f"{prefix}_regret_cp": 0, f"is_{prefix}_best": False}
    rank, line = lookup.get(move, (6, None))
    score = line["cp"] if line else lines[-1]["cp"] - 50
    return {f"{prefix}_listed": line is not None, f"{prefix}_rank": rank,
            f"{prefix}_regret_cp": np.clip(lines[0]["cp"] - score, 0, 1000) / 100,
            f"{'is_root_best' if prefix == 'root' else 'is_sh_best'}": rank == 1}


def engine_features(move, deep, deep_lookup, root, root_lookup, sh, sh_lookup, best_cp, only_move):
    rank, line = deep_lookup.get(move, (0, None))
    regret_es = deep[0]["es"] - line["es"] if line else 0
    gap = best_cp - line["cp"] if line else 0
    cp_regret = min(gap, 1000) / 100
    mate = (line["mate"] or 0) if line else 0
    s = search_features("sh", sh_lookup, sh, move)
    r = search_features("root", root_lookup, root, move)
    pv = line["pv"] if line else []
    values = dict(es_deep=line["es"] if line else 0, regret_es=regret_es, regret_cp=cp_regret,
                  cp_deep=line["cp"] / 100 if line else 0, deep_rank=log1p(rank), is_deep_best=rank == 1,
                  within_10cp=bool(line and gap <= 10), within_25cp=bool(line and gap <= 25),
                  within_50cp=bool(line and gap <= 50), mate_for=mate > 0, mate_against=mate < 0,
                  deep_missing=line is None, sh_minus_deep=s["sh_regret_cp"] - cp_regret if line and sh else 0,
                  hidden_good=bool(sh and line and regret_es <= .02 and (not s["sh_listed"] or s["sh_regret_cp"] >= 1)),
                  tempting_bad=bool(sh and line and s["sh_rank"] <= 2 and regret_es >= .10),
                  only_move=move == only_move, **s, **r)
    return values, pv[1] if len(pv) > 1 else None


def inputs(record, raw, repertoire, settings, mode, variant):
    board, past = board_and_past(record["history"])
    legal = raw["moves"]
    if set(legal) != {move.uci() for move in board.legal_moves}:
        raise ValueError(f"Stored legality mismatch for {record['pos_id']}")
    logp = np.asarray(raw["logp"], dtype=np.float64)
    logp -= logsumexp(logp)
    probs = np.exp(logp)
    ordered = sorted(range(len(legal)), key=lambda i: (-logp[i], legal[i]))
    prior_ranks = {index: rank for rank, index in enumerate(ordered, 1)}
    dsc_best = legal[ordered[0]]
    enabled = schema.VARIANTS[variant]
    root, shallow = raw["root"] if "ER" in enabled else [], raw["shallow"] if "ES" in enabled else []
    cand = (raw["cand_moves"] if mode == "shared_dsc_only" or variant in {"full", "gated"}
            else candidate_moves(raw, settings, shallow, root))
    cset = set(cand)
    deep = sorted((line for line in raw["cand"] if line["move"] in cset),
                  key=lambda line: (-line["es"], -line["cp"], line["move"])) if "ED" in enabled else []
    idx = [index for index, move in enumerate(legal) if move in cset]
    missing = [index for index, move in enumerate(legal) if move not in cset]
    other_logmass = float(logsumexp(logp[missing])) if missing else -np.inf
    omitted_moves = [chess.Move.from_uci(legal[index]) for index in missing]
    other = np.asarray((len(missing) / 50, other_logmass if missing else 0, max(probs[missing], default=0),
                        sum(board.is_capture(move) for move in omitted_moves),
                        sum(board.gives_check(move) for move in omitted_moves)), dtype=np.float32)
    day = date.fromisoformat(record["date"]) if record["date"] else None
    key = board.epd()
    book = repertoire.counts(key, record["player"], record["event_key"], day)
    own, elite, match = book
    own_total, elite_total = own.total(), elite.total()
    features = []
    best_cp = max((line["cp"] for line in deep), default=0)
    only = deep[0]["move"] if len(deep) >= 2 and deep[0]["es"] - deep[1]["es"] >= .15 else None
    deep_lookup, root_lookup, sh_lookup = ranks(deep), ranks(root), ranks(shallow)
    for index in idx:
        uci = legal[index]
        search, reply = engine_features(uci, deep, deep_lookup, root, root_lookup, shallow, sh_lookup, best_cp, only)
        board_values, replies = semantics(board, chess.Move.from_uci(uci), past, reply)
        p = probs[index]
        x = dict(dsc_logp=logp[index], dsc_p=p, dsc_rank=log1p(prior_ranks[index]),
                 dsc_gap_to_top=logp[ordered[0]] - logp[index], is_dsc_top1=uci == dsc_best,
                 player_move_count=log1p(own[uci]), player_freq_m=(own[uci] + 2*p) / (own_total + 2),
                 player_position_count=log1p(own_total), elite_move_count=log1p(elite[uci]),
                 elite_freq_m=(elite[uci] + 2*p) / (elite_total + 2), elite_position_count=log1p(elite_total),
                 match_move_count=log1p(match[uci]), refutation_is_capture=replies[0], refutation_is_check=replies[1],
                 **search, **board_values)
        features.append(schema.select(x, schema.MOVE_NAMES))
    cx = context(record, board, probs, deep, root, shallow, dsc_best)
    categories = category_labels(record, raw["cand"], board, dsc_best, cx, own_total, elite_total)
    return np.asarray(features), schema.select(cx, schema.CONTEXT_NAMES), other, logp, idx, other_logmass, categories


def category_labels(record, engine, board, dsc_best, context_values, own_total, elite_total):
    ply = record["ply"]
    group = ["K-OPEN" if ply < 20 else "K-MID" if ply < 60 else "K-LATE"]
    conditions = {"K-FAM": own_total >= 1, "K-BOOK": elite_total >= 5 and own_total == 0,
                  "K-UNSEEN": ply <= 30 and elite_total < 5, "K-END": context_values["nonpawn_material"] * 62 <= 26,
                  "K-TIME": context_values["time_pressure"], "K-DSCHI": context_values["dsc_maxp"] >= .9,
                  "K-DSCLO": context_values["dsc_maxp"] < .5, "K-MUSTWIN": context_values["must_win"],
                  "K-FORCED": record["forced"]}
    if len(engine) > 1:
        ordered = sorted(engine, key=lambda line: (-line["es"], -line["cp"], line["move"]))
        best, second = ordered[:2]
        scores = sorted((row["cp"] for row in engine), reverse=True)
        gaps = [scores[0] - score for score in scores]
        checks = [chess.Move.from_uci(row["move"]) for row in ordered[:3]]
        conditions.update({"K-TACT": gaps[1] >= 150 or best["es"] - second["es"] >= .15,
                           "K-QUIET": len(gaps) >= 3 and gaps[2] <= 25 and not any(
                               board.is_capture(move) or board.gives_check(move) for move in checks),
                           "K-MULTI": gaps[1] <= 15, "K-AGREE": dsc_best == best["move"],
                           "K-DISAG": dsc_best != best["move"]})
    return group + [name for name, present in conditions.items() if present]
