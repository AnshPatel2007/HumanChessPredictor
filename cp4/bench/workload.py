"""Resource projections from measured benchmark rates and full validation workloads."""

import chess

from cp4.data.ledger import ANCHOR, load_split, read_manifest


FALLBACK_TARGET_POSITIONS = {"TGT-TRAIN + TGT-VAL planning proxy": 14_345, "TGT-DEV-C planning proxy": 5_190,
                             "WCC-RETRO planning proxy": 540}


def pick_workers(result):
    candidates = [row for row in result if row["workers"] <= 14]
    best = max(row["pos_per_s"] for row in candidates)
    return min((row for row in candidates if row["pos_per_s"] >= 0.95 * best), key=lambda row: row["workers"])


def choose_recipe(results):
    per_key = {(r["root_nodes"], r["root_multipv"], r["candidate_nodes"], r["dsc_topk"]): r for r in results}
    eligible = []
    for row in results:
        key = row["root_nodes"], row["root_multipv"], row["candidate_nodes"]
        middle = per_key[(*key, 12)]
        if row["dsc_topk"] == 12 or (row["dsc_topk"] == 8 and middle["mean_nodes"] > 1.4 * row["mean_nodes"]
                                     and middle["coverage"] - row["coverage"] < 0.003):
            eligible.append(row)
    qualified = [row for row in eligible if (row["rho_median"] or 0) >= 0.85
                 and row["best_match"] >= 0.85 and row["mean_abs_es"] <= 0.03]
    if qualified:
        return min(qualified, key=lambda row: row["mean_nodes"]), True

    def gate_efficiency(row):
        fidelity = min((row["rho_median"] or 0) / 0.85, row["best_match"] / 0.85,
                       0.03 / max(row["mean_abs_es"], 1e-9))
        return fidelity / row["mean_nodes"]

    return max(eligible, key=gate_efficiency), False


def _eligible_positions(name):
    records = load_split(name, "benchmark_workload").to_dict(orient="records")
    n = 0
    for game in records:
        if game["format"] != "classical":
            continue
        board = chess.Board()
        for move in game["moves_uci"]:
            side = "white" if board.turn else "black"
            if game[f"{side}_target"] in {"gukesh", "sindarov"} and board.legal_moves.count() > 1:
                n += 1
            board.push_uci(move)
    return n


def evaluation_workloads():
    counts = {"POP-VAL": 10_000, "POSTWIN-DEV": 10_000}
    if ANCHOR.exists():
        manifest = read_manifest()
        for name in list(counts):
            # The sampled population workload uses at most ten positions per game.
            counts[name] = min(counts[name], 10 * manifest["splits"][name]["formats"].get("classical", 0))
        for name in ("TGT-TRAIN", "TGT-VAL", "TGT-DEV-C", "WCC-RETRO"):
            counts[name] = _eligible_positions(name)
    else:
        counts.update(FALLBACK_TARGET_POSITIONS)
    return counts


def project(recipe, scaling, sustained, dsc_rate, workloads, *, train_count=20_000):
    throttle = max(0.0, sustained["theta"])
    sustainable_rate = min(scaling["nodes_per_s"] * (1 - throttle), sustained["nodes_per_s"])
    if sustainable_rate <= 0 or dsc_rate <= 0:
        raise ValueError("Measured feature throughput must be positive")
    result = {}
    for name, positions in {**{f"POP-TRAIN {n:,}": n for n in (20_000, 50_000, 100_000, 250_000, 500_000)},
                            **workloads, "S1 total": train_count + sum(workloads.values())}.items():
        engine = positions * recipe["mean_nodes"] / sustainable_rate
        dsc = positions / dsc_rate
        result[name] = {"positions": positions, "engine_h": engine / 3600, "dsc_h": dsc / 3600,
                        "serial_h": (engine + dsc) / 3600}
    return result
