"""Serve exact positions and recorded forecasts for the analysis workspace."""

from collections import defaultdict
from io import StringIO
import json
import math
from pathlib import Path
import re

import chess
import chess.pgn
import chess.svg

from chess_dashboard_v3 import epoch, live_clock_state, snapshot_clocks
from cp4.common import guard
from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.journal import HashChainedJournal
from cp4.common.paths import DATA
from cp4.eval.v3_live import timestamp
from cp4.features.context import material
from scripts import v4_score_v3_live as scorer


PLAYER_NAMES = {"gukesh": "Gukesh D", "sindarov": "Javokhir Sindarov"}
MAX_NODES = 1_600
STANDARD_FEN = chess.STARTING_FEN
PGN_COLORS = {"rose": "red", "gold": "yellow", "cyan": "blue", "green": "green"}


def position_key(board):
    return sha256_obj([board.root().fen(), [move.uci() for move in board.move_stack], board.fen()])


def pgn_annotations(node):
    names = {value: name for name, value in PGN_COLORS.items()}
    return [{"from": chess.square_name(arrow.tail), "to": chess.square_name(arrow.head), "color": names[arrow.color]}
            for arrow in node.arrows() if arrow.color in names]


def set_pgn_annotations(node, notes):
    if not isinstance(notes, list):
        raise ValueError("Invalid position annotations.")
    arrows = []
    for mark in notes[:128]:
        color = PGN_COLORS.get("cyan" if mark["color"] == "lilac" else mark["color"])
        if color is not None:
            arrows.append(chess.svg.Arrow(chess.parse_square(mark["from"]), chess.parse_square(mark["to"]), color=color))
    node.set_arrows(arrows)


def import_pgn_notes(record, node):
    arrows = pgn_annotations(node)
    if arrows:
        record["annotations"] = arrows
        node.set_arrows([])
    record["comment"] = node.comment


def json_file(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def board_from(fen):
    if not isinstance(fen, str) or len(fen) > 120:
        raise ValueError("Enter a standard chess FEN.")
    board = chess.Board(fen)
    if not board.is_valid():
        raise ValueError("The FEN does not describe a legal standard chess position.")
    return board


def replay(fen, moves):
    if not isinstance(moves, list) or len(moves) > MAX_NODES:
        raise ValueError("The position history is too large.")
    board = board_from(fen)
    for move in moves:
        board.push(parse_move(board, move))
    return board


def view(board, *, move=None, parent=None, name="0"):
    king = board.king(board.turn) if board.is_check() else None
    outcome = board.outcome(claim_draw=False)
    return {"id": str(name), "parent": parent, "children": [], "fen": board.fen(), "move": move,
            "position_key": position_key(board),
            "legal": [item.uci() for item in board.legal_moves] if outcome is None else [],
            "turn": "w" if board.turn else "b", "ply": board.ply(), "check": chess.square_name(king) if king is not None else None,
            "result": outcome.result() if outcome else None}


def parse_move(board, uci):
    if not isinstance(uci, str) or not re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?", uci):
        raise ValueError("Choose a legal UCI move.")
    return board.parse_uci(uci)


def take_move(board, uci):
    move = parse_move(board, uci)
    if board.outcome(claim_draw=False) is not None:
        raise ValueError("The selected move cannot be played from this position.")
    record = {"uci": move.uci(), "san": board.san(move), "number": board.fullmove_number,
              "side": "w" if board.turn else "b"}
    board.push(move)
    return record


def position(request):
    board = replay(request["root"], request["moves"])
    move = take_move(board, request["move"])
    return view(board, move=move)


def import_study(kind, text):
    if not isinstance(text, str) or not text.strip() or len(text) > 150_000:
        raise ValueError("Paste a valid FEN or one PGN game under 150,000 characters.")
    text = text.lstrip("\ufeff")
    game, headers = None, {}
    if kind == "fen":
        board = board_from(text.strip())
    elif kind == "pgn":
        source = StringIO(text)
        game = chess.pgn.read_game(source)
        if game is None or game.errors or chess.pgn.read_game(source) is not None:
            raise ValueError("Import one valid standard PGN game at a time.")
        board = game.board()
        if type(board) is not chess.Board or board.chess960 or not board.is_valid():
            raise ValueError("Import a PGN for standard chess.")
        headers = dict(game.headers)
    else:
        raise ValueError("Choose PGN or FEN.")
    root = board.fen()
    nodes = {"0": view(board)}
    if game is not None:
        import_pgn_notes(nodes["0"], game)
        pending = [(game, "0", iter(game.variations))]
        while pending:
            branch, parent, variations = pending[-1]
            child = next(variations, None)
            if child is None:
                pending.pop()
                if branch is not game:
                    board.pop()
                continue
            if len(nodes) >= MAX_NODES:
                raise ValueError("That PGN has too many positions for this workspace.")
            name = str(len(nodes))
            nodes[name] = view(board, move=take_move(board, child.move.uci()), parent=parent, name=name)
            nodes[name].update(starting_comment=child.starting_comment, nags=sorted(child.nags))
            import_pgn_notes(nodes[name], child)
            nodes[parent]["children"].append(name)
            pending.append((child, name, iter(child.variations)))
    return {"root": root, "root_id": "0", "nodes": nodes, "headers": headers}


def export_study(request):
    nodes, root_id = request["nodes"], request["root_id"]
    if not isinstance(nodes, dict) or not 1 <= len(nodes) <= MAX_NODES or root_id not in nodes:
        raise ValueError("Invalid move tree.")
    game = chess.pgn.Game()
    game.setup(board_from(request["root"]))
    game.comment = pgn_comment(nodes[root_id].get("comment"))
    if "annotations" in nodes[root_id]:
        set_pgn_annotations(game, nodes[root_id]["annotations"])
    for key in ("Event", "Site", "Date", "Round", "White", "Black", "Result", "WhiteElo", "BlackElo"):
        value = request.get("headers", {}).get(key)
        if isinstance(value, str) and len(value) <= 120 and not any(char in value for char in '"\r\n\\'):
            if key != "Result" or value in {"1-0", "0-1", "1/2-1/2", "*"}:
                game.headers[key] = value
    pending = [(game, root_id, game.board())]
    visited = {root_id}
    while pending:
        parent, name, board = pending.pop()
        for child in nodes[name]["children"]:
            if child in visited or child not in nodes:
                raise ValueError("The move tree contains an invalid branch.")
            visited.add(child)
            branch = board.copy(stack=True)
            record = nodes[child]
            move = take_move(branch, record["move"]["uci"])
            nags = [value for value in record.get("nags", []) if type(value) is int and 0 <= value <= 255]
            variation = parent.add_variation(chess.Move.from_uci(move["uci"]), comment=pgn_comment(record.get("comment")),
                                             starting_comment=pgn_comment(record.get("starting_comment")), nags=nags)
            if "annotations" in record:
                set_pgn_annotations(variation, record["annotations"])
            pending.append((variation, child, branch))
    if len(visited) != len(nodes):
        raise ValueError("The move tree has detached positions.")
    stream = StringIO()
    game.accept(chess.pgn.FileExporter(stream, headers=True, variations=True, comments=True))
    return stream.getvalue()


def pgn_comment(value):
    return value[:8_000].replace("{", "").replace("}", "") if isinstance(value, str) else ""


def lines_for(board, candidates):
    output = []
    sign = 1 if board.turn else -1
    for item in candidates:
        if item.get("uci") not in item.get("pv_uci", [])[:1]:
            continue
        board_copy = board.copy(stack=False)
        pv = []
        for uci in item["pv_uci"][:16]:
            try:
                move = take_move(board_copy, uci)
            except ValueError:
                break
            pv.append(move)
        if not pv:
            continue
        wdl = item.get("wdl_engine_per_mille")
        if isinstance(wdl, list) and len(wdl) == 3 and sum(wdl) > 0 and all(value >= 0 for value in wdl):
            wdl = [value / sum(wdl) for value in (wdl if sign == 1 else wdl[::-1])]
        else:
            wdl = None
        cp, mate = item.get("centipawns"), item.get("mate_in")
        output.append({"uci": pv[0]["uci"], "san": pv[0]["san"], "centipawns": cp * sign if cp is not None else None,
                       "mate": mate * sign if mate is not None else None, "wdl": wdl, "pv": pv, "depth": item.get("depth"),
                       "nodes": item.get("nodes")})
    return output


def policy(board, candidates, key):
    legal = {move.uci() for move in board.legal_moves}
    result = {}
    for row in candidates:
        if row.get("uci") not in legal or not isinstance(row.get(key), (float, int)):
            return []
        value = row[key]
        if not math.isfinite(value) or value < 0:
            return []
        result[row["uci"]] = {"uci": row["uci"], "san": board.san(board.parse_uci(row["uci"])), "probability": value}
    if len(result) != len(candidates) or result.keys() != legal or not math.isclose(sum(row["probability"] for row in result.values()), 1, abs_tol=1e-6):
        return []
    return sorted(result.values(), key=lambda item: (-item["probability"], item["uci"]))


def outcome_values(values):
    if isinstance(values, list) and len(values) == 3 and all(math.isfinite(value) and 0 <= value <= 1 for value in values):
        if math.isclose(sum(values), 1, abs_tol=1e-6):
            return values
    return None


def ready_events(path):
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            yield json.loads(line)


def prediction_time(value):
    try:
        return timestamp(value)
    except (TypeError, ValueError):
        return None


def verified_forecasts(journals, path, rows, claims):
    by_session = defaultdict(dict)
    for ply, claim in claims.items():
        session = claim.get("session") or ""
        moment = prediction_time(claim.get("committed_at"))
        if moment is not None and re.fullmatch(r"live_[0-9TZ_]+", session):
            by_session[session][ply] = moment
    matched, contexts = {}, {}
    for session, commits in by_session.items():
        try:
            events = rows if session == path.parent.name else list(ready_events(journals / session / "events.jsonl"))
        except (OSError, ValueError):
            continue
        active = set()
        for row in events:
            ply = row.get("ply")
            if ply not in commits:
                continue
            if row["type"] == "prediction":
                active.discard(ply)
                if ply not in matched and prediction_time(row.get("utc")) == commits[ply]:
                    matched[ply] = row
                    active.add(ply)
            elif row["type"] == "context_forecast" and ply in active:
                contexts.setdefault(ply, row)
    return matched, contexts


def scorecard_entry(board, node, claim, forecast, played):
    legal = node["legal"]
    if claim["played_uci"] != played:
        return None
    actual = board.san(board.parse_uci(played))
    predicted = claim["predicted_uci"]
    if predicted not in legal:
        return None
    entry = {**claim, "node": node["id"], "position_key": node["position_key"], "move_number": board.fullmove_number,
             "side": node["turn"], "actual_san": actual, "predicted_san": board.san(board.parse_uci(predicted)),
             "phase": "opening" if board.ply() < 20 else "endgame" if material(board)[0] <= 26 else "middlegame",
             "played_probability": None, "comparison": None}
    if forecast is None or not forecast["v1"]:
        return entry
    v1 = forecast["v1"]
    rank = claim["rank"]
    if not 1 <= rank <= len(v1) or v1[rank - 1]["uci"] != played or v1[0]["uci"] != predicted:
        return entry
    probability = v1[rank - 1]["probability"]
    if not math.isclose(-math.log(max(probability, 1e-30)), claim["log_loss"], abs_tol=1e-10):
        return entry
    entry["played_probability"] = probability
    dsc = forecast["dsc"]
    engine = [line["uci"] for line in forecast["engine"][:5]]
    if not dsc or len(engine) != min(5, len(legal)) or len(set(engine)) != len(engine):
        return entry
    dsc_rank = next(index for index, candidate in enumerate(dsc, 1) if candidate["uci"] == played)
    entry["comparison"] = {
        "v1": {"rank": rank, "log_loss": claim["log_loss"], "confidence": v1[0]["probability"]},
        "dsc": {"rank": dsc_rank, "log_loss": -math.log(max(dsc[dsc_rank - 1]["probability"], 1e-30)),
                "confidence": dsc[0]["probability"]},
        "stockfish": {"rank": engine.index(played) + 1 if played in engine else None},
    }
    return entry


def scorecard_metrics(rows):
    n = len(rows)
    hits = sum(row["rank"] == 1 for row in rows)
    bins = [[] for _ in range(5)]
    for row in rows:
        if "confidence" in row:
            bins[min(4, int(row["confidence"] * 5))].append(row)
    reliability = [{"n": len(bucket),
                    "confidence": sum(row["confidence"] for row in bucket) / len(bucket),
                    "accuracy": sum(row["rank"] == 1 for row in bucket) / len(bucket)}
                   for bucket in bins if bucket]
    return {"n": n, "hits": hits,
            **{f"top{k}": sum(row["rank"] is not None and row["rank"] <= k for row in rows) / n if n else None
               for k in (1, 3, 5)},
            "log_loss": sum(row["log_loss"] for row in rows) / n if n and "log_loss" in rows[0] else None,
            "ece": sum(item["n"] * abs(item["accuracy"] - item["confidence"]) for item in reliability) / n
            if reliability else None, "reliability": reliability}


def scorecard_report(entries, evidence, moves):
    groups = {}
    for group in ("all", *PLAYER_NAMES, "opening", "middlegame", "endgame"):
        selected = [entry for entry in entries if group in ("all", entry["player"], entry["phase"])]
        matched = [entry["comparison"] for entry in selected if entry["comparison"] is not None]
        groups[group] = {"verified": scorecard_metrics(selected), "matched": len(matched),
                         "models": {model: scorecard_metrics([row[model] for row in matched])
                                    for model in ("v1", "dsc", "stockfish")}}
    counts = evidence.get("prediction_counts")
    recorded = sum(n for label, n in counts.items() if label != "duplicate_across_runs") if counts is not None else None
    return {"records": entries, "groups": groups, "played": moves, "recorded": recorded,
            "classification": evidence.get("classification"),
            "version": evidence.get("version"), "pipeline_sha256": evidence.get("pipeline_sha256"),
            "freeze_commit": evidence.get("freeze_commit")}


class ReadOnlyRecord:
    def artifact(self, *_args, **_kwargs):
        pass


class LiveGames:
    def __init__(self, status=guard.CHAMPIONSHIP / "status.json", journals=guard.LIVE_RUNS, reports=DATA / "reports"):
        self.status, self.journals, self.reports = status, journals, reports
        self.cached_stamp = None
        self.cached_value = None

    def receipt_time(self, state, moves):
        """Use the original public receipt when the predictor starts a new session."""
        path = self.status.parent / f"round{state['round']:02}_receipts.jsonl"
        try:
            if not path.is_file() or not HashChainedJournal.verify(path)[0]:
                return None
            return next((epoch(row.get("ts_utc")) for row in ready_events(path)
                         if row.get("round_id") == state["round_id"] and row.get("moves") == moves
                         and row.get("result") == "*"), None)
        except (OSError, ValueError):
            return None

    def get(self):
        state = json_file(self.status)
        session = state.get("session") or ""
        if not re.fullmatch(r"live_[0-9TZ_]+", session):
            return {**import_study("fen", STANDARD_FEN), "round": state.get("round"), "phase": state.get("phase", "waiting"),
                    "message": state.get("message", "Waiting for the championship watcher"),
                    "next_round": state.get("next_round"), "latest": "0", "review": "0", "players": {}, "accuracy": {}}
        path = self.journals / session / "events.jsonl"
        stamp = path.stat()
        report_path = self.reports / f"v3_live_round{state['round']:02}.json"
        report_stamp = report_path.stat().st_mtime_ns if report_path.exists() else None
        key = (session, stamp.st_mtime_ns, stamp.st_size, report_stamp, state.get("phase"), state.get("next_round"))
        if key != self.cached_stamp:
            value = self.build(state, path, report_path)
            self.cached_stamp, self.cached_value = key, value
        return self.cached_value

    def build(self, state, path, report_path):
        rows = list(ready_events(path))
        if not rows:
            raise ValueError("The verified live session is still initializing.")
        config = rows[0]
        if (config.get("mode"), config.get("round"), config.get("round_id")) != ("live", state["round"], state["round_id"]):
            raise ValueError("The selected journal does not match the championship round.")
        start = next((row for row in rows if row["type"] == "game_start"), {})
        forecast_config = next((row for row in rows if row["type"] == "context_config"), {})
        scores = forecast_config.get("score_before") or []
        pipeline = {key: config.get(key) for key in ("primary", "weights_sha256", "script_sha256", "nodes")}
        pipeline.update({key: forecast_config.get(key) for key in ("clock_weights_sha256", "outcome_weights_sha256", "score_before")})
        players = {side: {"key": start.get(side), "name": PLAYER_NAMES.get(start.get(side), side.title()),
                          "rating": start.get("ratings", {}).get(side + "_elo"),
                          "score": scores[("gukesh", "sindarov").index(start[side])]
                          if len(scores) == 2 and start.get(side) in PLAYER_NAMES else None}
                   for side in ("white", "black")}
        played, prediction_rows, contexts, clocks = {}, {}, {}, {}
        for row in rows:
            kind, ply = row["type"], row.get("ply")
            if kind in {"reveal", "skipped_already_received"}:
                played[ply] = row["actual_uci"]
                clocks[ply] = row.get("post_move_clock_seconds")
            elif kind == "prediction":
                prediction_rows[ply] = row
            elif kind == "context_forecast":
                contexts[ply] = row
        moves = []
        while len(moves) in played:
            moves.append(played[len(moves)])
        clock_tags, snapshot = snapshot_clocks(path, rows, start, config, moves)
        clocks.update(clock_tags)
        live_report = json_file(path.with_name("live_report.json"))
        final = live_report.get("context_extension", {}).get("observed_final_result", "*")
        archived = json_file(report_path)
        completion = json_file(guard.CHAMPIONSHIP / f"round{state['round']:02}_complete.json")
        if (archived.get("round_id") != state["round_id"]
                or completion.get("report_sha256") != (sha256_file(report_path) if report_path.exists() else None)):
            archived = {}
        if final in guard.FINAL_RESULTS and archived:
            saved = scorer.final_game(state["round"], ReadOnlyRecord())
            if (saved["moves"][:len(moves)] != moves or final != saved["result"]
                    or any(saved[side] != start.get(side) for side in ("white", "black"))):
                raise ValueError("The recorded session conflicts with the archived game.")
            moves = saved["moves"]
            if len(saved.get("clocks", [])) == len(moves):
                clocks = dict(enumerate(saved["clocks"]))
        game = {"white": start.get("white"), "black": start.get("black"), "moves": moves, "result": final}
        evidence = archived
        if not evidence and moves and set((game["white"], game["black"])) == PLAYER_NAMES.keys():
            try:
                evidence = scorer.strict_scores(state["round"], game, ReadOnlyRecord())
            except (OSError, ValueError, KeyError):
                evidence = {}
        strict = {row["ply"]: row for row in evidence.get("predictions", [])}
        verified, verified_contexts = verified_forecasts(self.journals, path, rows, strict)
        entries = []
        nodes, game_board = {}, chess.Board()
        move, observed_clocks = None, {"white": None, "black": None}
        for ply in range(len(moves) + 1):
            name = str(ply)
            node = view(game_board, name=name, move=move, parent=str(ply - 1) if ply else None)
            node["clocks"] = observed_clocks.copy()
            claim = strict.get(ply)
            analysis = (verified if claim else prediction_rows).get(ply, {})
            context = (verified_contexts if claim else contexts).get(ply, {})
            if (analysis.get("fen") == node["fen"]
                    and analysis.get("player") == game["white" if game_board.turn else "black"]):
                engine = lines_for(game_board, analysis["stockfish_top5"])
                human = outcome_values(context.get("human_white_draw_black")) if context.get("fen") == node["fen"] else None
                node["analysis"] = {"fen": node["fen"], "position_key": node["position_key"],
                                    "engine": engine, "v1": policy(game_board, analysis["candidates"], "v1"),
                                    "dsc": policy(game_board, analysis["candidates"], "dsc"),
                                    "wdl": human or (engine[0]["wdl"] if engine else None),
                                    "wdl_source": "Human outcome model" if human else "Stockfish WDL", "source": "Recorded forecast",
                                    "active": analysis.get("active", False),
                                    "recorded_at": claim["committed_at"] if claim else analysis.get("utc")}
            if ply < len(moves):
                if claim:
                    entry = scorecard_entry(game_board, node, claim, node.get("analysis"), moves[ply])
                    if entry:
                        entries.append(entry)
                    claim = {**claim, "forecast_verified": entry["played_probability"] is not None} if entry else None
                    if not claim or not claim["forecast_verified"]:
                        node.pop("analysis", None)
                move = take_move(game_board, moves[ply])
                node["played"] = move
                node["children"].append(str(ply + 1))
                if clocks.get(ply) is not None:
                    observed_clocks["white" if move["side"] == "w" else "black"] = clocks[ply]
            node["comparison"] = claim
            nodes[name] = node
        latest = str(len(moves))
        review = next((key for key, node in reversed(nodes.items()) if node.get("analysis") and node["comparison"]), latest)
        clock = None
        node = nodes[latest]
        if state["phase"] in {"predicting", "awaiting forecast"} and node.get("analysis"):
            clock = live_clock_state(rows, config, live_report, moves, node["clocks"], snapshot,
                                     {len(moves): {"prediction": node["analysis"]}})
            if clock:
                original = self.receipt_time(state, moves)
                if original is not None:
                    clock["anchor_epoch"] = min(clock["anchor_epoch"], original)
                clock["position_key"] = node["position_key"]
        headers = {"Event": "FIDE World Chess Championship", "Round": str(state["round"]),
                   "White": players["white"]["name"], "Black": players["black"]["name"], "Result": final}
        return {"root": STANDARD_FEN, "root_id": "0", "nodes": nodes, "headers": headers,
                "round": state["round"], "round_id": state["round_id"], "phase": state["phase"], "message": state.get("message"),
                "next_round": state.get("next_round"), "latest": latest, "review": review, "result": final, "players": players,
                "pipeline": pipeline, "live_clock": clock,
                "clocks": {"white": next((value for ply, value in reversed(clocks.items()) if ply % 2 == 0 and value is not None), None),
                           "black": next((value for ply, value in reversed(clocks.items()) if ply % 2 == 1 and value is not None), None)},
                "accuracy": evidence.get("metrics", {}), "scores": list(strict.values()),
                "scorecard": scorecard_report(entries, evidence, len(moves))}
