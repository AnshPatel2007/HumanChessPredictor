"""Read the existing development evidence and licensed player game sample for Studio."""

from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
from statistics import mean

from cp4.common.hashing import sha256_file
from cp4.common.paths import ROOT
from cp4.data.dedup import canonical_game_id


SPLIT = "TGT-DEV-C"
S1_RUN = "20261203T112800_026333Z"
S1_REPORT = f"data/v4/reports/S1_{S1_RUN}.json"
E0_REPORT = "data/v4/reports/E0_20261202T231636_444637Z.json"
PINNED = {
    S1_REPORT: "8baf111bbbaa63d5950144bacc103735d13159c78807adceaaabf18eb8537d1a",
    E0_REPORT: "d85b0314f127bc3e5afa957dbfa3caea84409ca37e57270022c5a8e79b1f96e1",
    f"data/v4/runs/v4_s1/{S1_RUN}/run.json": "9cac4d0bf9d492173b74a623278ed8bde334102ae30a54076c01b90992ac23ce",
    "data/v4/manifests/splits_v1.json": "57a7764ec062b1453272af6fbcc594e758f6b4c50a8c7c868d435e8149833591",
}
PLAYERS = {"gukesh": "Gukesh Dommaraju", "sindarov": "Javokhir Sindarov"}
PHASES = ("opening", "middlegame", "endgame")
SCORES = ("top1", "top3", "top5", "ll", "ece")


def checked(root, relative, digest):
    path = root / relative
    if sha256_file(path) != digest:
        raise ValueError(f"Studio evidence hash mismatch for {relative}")
    return path


def read_pinned(root, relative):
    return json.loads(checked(root, relative, PINNED[relative]).read_bytes())


def read_rows(root, relative, digest, columns=None):
    import pyarrow.parquet as pq

    return pq.ParquetFile(checked(root, relative, digest)).read(columns=columns, use_threads=False).to_pylist()


def open_games(root, manifest, name, columns=None):
    relative = f"data/v4/games/{name}/part-000.parquet"
    source = manifest["splits"][name]
    if name in manifest["sealed"] or source["path"] != relative:
        raise ValueError("Studio evidence only reads registered open game shards")
    return read_rows(root, relative, source["sha256"], columns)


def paired_legacy(reference, rows, legacy_histories, canonical_histories, aliases):
    by_position = defaultdict(list)
    for row in rows:
        if row["status"] == "ok" and not row["forced"]:
            by_position[canonical_game_id(row["game_id"], aliases), row["ply"]].append(row)
    result = []
    for position in reference:
        game, ply = position["game_id"], position["ply"]
        history = canonical_histories[game][:ply]
        options = [row for row in by_position[game, ply]
                   if row["player"] == position["target"] and row["played_uci"] == position["played"]
                   and legacy_histories[row["game_id"]][:ply] == history]
        if len(options) > 1:
            options = [row for row in options if row["game_id"] == game]
        if len(options) != 1:
            raise ValueError(f"Studio could not match the legacy forecast for {position['pos_id']}")
        row = options[0]
        result.append({"rank": row["rank_played"], "confidence": row["p_top1"] if row["distribution_complete"] else None,
                       "nll": -row["logp_played"] if row["distribution_complete"] else None})
    return result


def policy_metrics(rows):
    n = len(rows)
    if not n:
        return dict.fromkeys(("n", *SCORES)) | {"n": 0}
    ranks = [row["rank"] for row in rows]
    out = {"n": n, "ll": None, "ece": None}
    for k in (1, 3, 5):
        out[f"top{k}"] = sum(rank is not None and rank <= k for rank in ranks) / n
    if all(row["confidence"] is not None and row["nll"] is not None for row in rows):
        import numpy as np
        from cp4.eval.metrics import summarize

        calibrated = summarize({"top1": np.array([rank == 1 for rank in ranks]), "rank": np.array(ranks),
                                "confidence": np.array([row["confidence"] for row in rows]),
                                "nll": np.array([row["nll"] for row in rows])})
        out.update(ll=calibrated["log_loss"], ece=calibrated["ece"])
    return out


def position_phase(ply, low_material):
    return "opening" if ply < 20 else "endgame" if low_material else "middlegame"


def model_summary(key, label, seeds, groups):
    def aggregate(indices):
        per_seed = [policy_metrics([rows[index] for index in indices]) for rows in seeds]
        return {"n": len(indices), **{
            score: mean(summary[score] for summary in per_seed) if per_seed[0][score] is not None else None
            for score in SCORES}}

    return {"key": key, "label": label, "overall": aggregate(groups["overall"]),
            "by_player": {player: aggregate(groups[player]) for player in PLAYERS},
            "by_phase": {phase: aggregate(groups[phase]) for phase in PHASES},
            "by_player_phase": {player: {phase: aggregate(groups[player, phase]) for phase in PHASES}
                                for player in PLAYERS}}


def development_evaluation(root, manifest, games):
    s1 = read_pinned(root, S1_REPORT)
    e0 = read_pinned(root, E0_REPORT)
    run = read_pinned(root, f"data/v4/runs/v4_s1/{S1_RUN}/run.json")
    columns = ["pos_id", "game_id", "ply", "target", "categories", "played", "rank", "nll", "confidence"]

    def predictions(model):
        relative = f"data/v4/predictions/{model}/{SPLIT}.parquet"
        return read_rows(root, relative, run["output_sha256"][relative], columns)

    reference = predictions("dsc")
    seeds = [predictions(model) for model in s1["model_ids"]]
    canonical = {game["game_id"]: game["moves_uci"] for game in games}
    identities = [(row["pos_id"], row["played"], row["target"]) for row in reference]
    if (len({row[0] for row in identities}) != len(identities)
            or any([(row["pos_id"], row["played"], row["target"]) for row in seed] != identities for seed in seeds)
            or any(canonical[row["game_id"]][row["ply"]] != row["played"] for row in reference)):
        raise ValueError("Archived Studio comparisons disagree on the evaluated positions")
    groups = {"overall": range(len(reference))}
    groups.update({player: [index for index, row in enumerate(reference) if row["target"] == player] for player in PLAYERS})
    phases = [position_phase(row["ply"], "K-END" in row["categories"]) for row in reference]
    groups.update({phase: [index for index, assigned in enumerate(phases) if phase == assigned] for phase in PHASES})
    groups.update({(player, phase): [index for index in groups[player] if phases[index] == phase]
                   for player in PLAYERS for phase in PHASES})
    models = [model_summary("s1", "S1 MLP · three-seed mean", seeds, groups),
              model_summary("dsc", "DSC · human policy", [reference], groups)]

    legacy_path = "data/prepared/v2_review/classical_recent_validation.jsonl"
    with checked(root, legacy_path, run["input_sha256"][legacy_path]).open(encoding="utf-8") as stream:
        legacy = {row["game_id"]: row["moves_uci"] for row in map(json.loads, stream)}
    aliases_path = "data/v4/reports/near_duplicates.csv"
    with checked(root, aliases_path, run["input_sha256"][aliases_path]).open(encoding="utf-8", newline="") as stream:
        aliases = {row["other_id"]: row["kept_id"] for row in csv.DictReader(stream)
                   if row["action"] in {"prefix", "same_broadcast_board"}}
    for model, label in (("v1_cached", "V1 · cached personalized"), ("v1_det", "V1 · deterministic baseline"),
                         ("sf50k_cached", "Stockfish · cached 50k nodes")):
        relative = f"data/v4/baselines/{model}_recent.parquet"
        rows = read_rows(root, relative, e0["predictions_sha256"][relative])
        models.append(model_summary(model, label, [paired_legacy(reference, rows, legacy, canonical, aliases)], groups))
    if any(abs(model["overall"]["top1"] - expected) > 1e-12 for model, expected in zip(
            models[:2], [s1["results"][SPLIT]["top1"], s1["baselines"][SPLIT]["dsc"]["top1"]], strict=True)):
        raise ValueError("Archived Studio comparisons disagree with the S1 report")
    return {"split": SPLIT, "scope": "Inspected classical development", "source": S1_REPORT, "baseline_source": E0_REPORT,
            "n": len(reference), "games": len(canonical), "models": models,
            "phases": {phase: len(groups[phase]) for phase in PHASES}, "paired_vs_dsc": s1["paired_vs_dsc"][SPLIT],
            "phase_method": "Opening through move 10. Later positions with up to 26 non-pawn material points are endgame.",
            "calibration_method": "ECE uses up to 15 equal-frequency confidence bins. Stockfish is a ranking-only baseline.",
            "independent_target_games": manifest["splits"]["TGT-TEST"]["games"]}


def player_profiles(games, head_games):
    import chess
    from cp4.features.context import material
    from cp4.features.positions import ClockHistory

    def empty_profile(name):
        return {"name": name, "games": 0, "dates": {"from": None, "to": None},
                "results": {side: {"games": 0, "wins": 0, "draws": 0, "losses": 0} for side in ("white", "black")},
                "phases": {phase: {"n": 0, "captures": 0, "checks": 0} for phase in PHASES},
                "clock": {"recorded": 0, "under_five_minutes": 0}, "head_to_head": []}

    profiles = {key: empty_profile(name) for key, name in PLAYERS.items()}
    openings = {player: {"white": Counter(), "black": Counter()} for player in PLAYERS}
    for game in games:
        if game["format"] != "classical":
            continue
        board, clock = chess.Board(), ClockHistory(game["tc_schedule"])
        dates = game["date_best"].isoformat()
        for side, victory in (("white", "1-0"), ("black", "0-1")):
            if (player := game[f"{side}_target"]) not in profiles:
                continue
            profile, result = profiles[player], profiles[player]["results"][side]
            profile["games"] += 1
            profile["dates"]["from"] = min(profile["dates"]["from"] or dates, dates)
            profile["dates"]["to"] = max(profile["dates"]["to"] or dates, dates)
            result["games"] += 1
            result["draws" if game["result"] == "1/2-1/2" else "wins" if game["result"] == victory else "losses"] += 1
        clocks = game["clocks_s"] or []
        first = None
        for ply, uci in enumerate(game["moves_uci"]):
            move = board.parse_uci(uci)
            side = "white" if board.turn else "black"
            player = game[f"{side}_target"]
            if ply == 0:
                first = board.san(move)
            if player in profiles:
                profile = profiles[player]
                if ply < 2:
                    opening = first if ply == 0 else (first, board.san(move))
                    openings[player][side][opening] += 1
                phase = position_phase(ply, ply >= 20 and material(board)[0] <= 26)
                tally = profile["phases"][phase]
                tally["n"] += 1
                tally["captures"] += board.is_capture(move)
                tally["checks"] += board.gives_check(move)
                seconds = clock.before(ply)["clock_mover_s"]
                if seconds is not None:
                    profile["clock"]["recorded"] += 1
                    profile["clock"]["under_five_minutes"] += seconds < 300
            clock.observe(ply, clocks[ply] if ply < len(clocks) else None)
            board.push(move)

    head = [{"date": game["date_best"].isoformat(), "event": game["event"], "white": game["white_target"],
             "black": game["black_target"], "result": game["result"], "source_url": game["round_url"]}
            for game in sorted(head_games, key=lambda item: item["date_best"], reverse=True)
            if {game["white_target"], game["black_target"]} == PLAYERS.keys()]
    for player, profile in profiles.items():
        profile["opening"] = {
            "white": [{"move": move, "games": n} for move, n in openings[player]["white"].most_common(6)],
            "black": [{"against": against, "move": move, "games": n}
                      for (against, move), n in openings[player]["black"].most_common(6)],
        }
        profile["head_to_head"] = head
    return profiles


@lru_cache(maxsize=1)
def load_evidence(root=ROOT):
    """Build a read-only display from pinned, previously inspected or training inputs."""
    root = Path(root)
    manifest = read_pinned(root, "data/v4/manifests/splits_v1.json")
    games = open_games(root, manifest, SPLIT)
    historical = open_games(root, manifest, "TGT-TRAIN")
    head_games = games + open_games(root, manifest, "WCC-RETRO")
    return {"evaluation": development_evaluation(root, manifest, games),
            "players": player_profiles(historical, head_games),
            "profile_source": {"split": "TGT-TRAIN", "format": "classical", "games": sum(row["format"] == "classical" for row in historical),
                               "source": "Lichess broadcast archive", "license": "CC BY-SA 4.0",
                               "url": "https://database.lichess.org/#broadcasts",
                               "head_to_head_scope": "TGT-DEV-C and WCC retrospective Games 1–7"},
            "limitations": ["Offline comparisons use the same inspected positions. Independent target results are unavailable.",
                            "G1 passed. The 50,000-position evaluation and championship promotion gates remain open.",
                            "Player summaries are observations from the historical sample. Clock coverage varies by player."]}
