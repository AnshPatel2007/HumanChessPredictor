"""Controlled alternatives to V1's encoding of moves outside Stockfish's top five."""

import numpy as np
from scipy.optimize import minimize

from cp4.eval.bootstrap import paired_mean_delta
from train_personalizer_v1 import NAMES, objective, pack

from .v1_model import score


VARIANTS = {"ENC-0": None, "ENC-1": 50, "ENC-2": 0}
RECIPROCAL_RANK = NAMES.index("sf_recip_rank")
GAP = NAMES.index("sf_gap_if_listed")


def encode(row, extra_cp):
    if extra_cp is None:
        return row
    moves, listed = row["moves"], row["sf_order"]
    unlisted = np.array([move not in listed for move in moves])
    x = np.zeros((len(moves), len(NAMES) + 1), dtype=np.float64)
    x[:, :-1] = row["x"]
    if unlisted.any():
        fifth_gap = x[moves.index(listed[-1]), GAP]
        x[unlisted, RECIPROCAL_RANK] = 1 / 6
        x[unlisted, GAP] = min(5.0, fifth_gap + extra_cp / 200)
        x[unlisted, -1] = 1.0
    return {**row, "x": x}


def fit(rows, extra_cp):
    prepared = rows if extra_cp is None else [encode(row, extra_cp) for row in rows]
    data = pack(prepared)
    result = minimize(objective, np.zeros(data[0].shape[1]), args=(data, 0.03), jac=True,
                      method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(f"V1 optimization failed: {result.message}")
    return result.x, int(result.nit)


def evaluate(rows, theta, extra_cp):
    hits, losses = [], []
    for row in rows:
        _, _, rank, logp = score(encode(row, extra_cp), theta)
        hits.append(rank == 1)
        losses.append(-logp)
    return np.asarray(hits, dtype=int), np.asarray(losses)


def summarize(rows, predictions, reference):
    hits, losses = predictions
    base_hits, base_losses = reference
    clusters = [row["game_id"] for row in rows]
    return {"hits": int(hits.sum()), "n": len(rows), "games": len(set(clusters)), "log_loss": float(losses.mean()),
            "top1_delta": paired_mean_delta(hits - base_hits, clusters),
            "ll_delta": paired_mean_delta(losses - base_losses, clusters)}
