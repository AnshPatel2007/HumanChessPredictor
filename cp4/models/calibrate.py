"""Temperature scaling on expanded legal-move logits."""

import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def expand_legal_logits(prior_logp, candidate_indices, candidate_logits, other_logit):
    """Expand an OTHER score into each excluded move's uncalibrated score."""
    prior = np.asarray(prior_logp, dtype=np.float64)
    indices = np.asarray(candidate_indices)
    scores = np.asarray(candidate_logits, dtype=np.float64)
    if prior.ndim != 1 or not len(prior) or not np.isfinite(prior).all():
        raise ValueError("Legal-move log priors must be a finite, nonempty vector")
    if indices.ndim != 1 or scores.shape != indices.shape or not np.isfinite(scores).all():
        raise ValueError("Candidate indices and logits must be valid aligned vectors")
    if indices.size and not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Candidate indices must be integers")
    indices = indices.astype(np.intp)
    if (indices < 0).any() or (indices >= len(prior)).any() or len(np.unique(indices)) != len(indices):
        raise ValueError("Candidate indices must be unique and refer to legal moves")

    outside = np.ones(len(prior), dtype=bool)
    outside[indices] = False
    expanded = prior.copy()
    if outside.any():
        if other_logit is None or not math.isfinite(other_logit):
            raise ValueError("An OTHER logit is required when legal moves lie outside the candidate set")
        expanded[outside] += other_logit - logsumexp(prior[outside])
    expanded[indices] = scores
    return expanded


def ranked_legal_moves(logits, prior_logp, legal_moves):
    """Rank unscaled scores, using DSC then UCI for exact ties."""
    logits, prior, moves = np.asarray(logits), np.asarray(prior_logp), np.asarray(legal_moves)
    if logits.ndim != 1 or prior.shape != logits.shape or moves.shape != logits.shape:
        raise ValueError("Legal logits, priors and UCI moves must align")
    return np.lexsort((moves, -prior, -logits))


def calibrated_probs(legal_logits, temperature):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    logits = np.asarray(legal_logits, dtype=np.float64)
    if logits.ndim != 1 or not len(logits) or not np.isfinite(logits).all():
        raise ValueError("Legal-move logits must be a finite, nonempty vector")
    weight = np.exp((logits - logits.max()) / temperature)
    return weight / weight.sum()


def fit_temperature(logit_rows, played_indices):
    pairs = []
    for logits, played in zip(logit_rows, played_indices, strict=True):
        row = np.asarray(logits, dtype=np.float64)
        if row.ndim != 1 or not 0 <= played < len(row) or not np.isfinite(row).all():
            raise ValueError("Every calibration target must refer to a finite legal-move logit")
        pairs.append((row - row.max(), played))
    if not pairs:
        raise ValueError("Temperature fitting requires validation positions")

    def nll(temperature):
        return math.fsum(logsumexp(row / temperature) - row[played] / temperature for row, played in pairs) / len(pairs)

    result = minimize_scalar(nll, method="bounded", bounds=(0.5, 3.0))
    if not result.success:
        raise RuntimeError(f"Temperature optimization failed: {result.message}")
    return min((0.5, float(result.x), 3.0), key=nll)
