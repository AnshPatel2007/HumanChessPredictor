import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def nll(legal_logits, targets, temperature):
    scaled = legal_logits / temperature
    return logsumexp(scaled, axis=1) - scaled[np.arange(len(scaled)), targets]


def fit_padded_temperature(legal_logits, targets):
    if legal_logits.ndim != 2 or not len(legal_logits) or not np.isfinite(legal_logits[np.arange(len(targets)), targets]).all():
        raise ValueError("Temperature fitting needs a valid target at each position")
    def loss(temp):
        return float(nll(legal_logits, targets, temp).mean())

    result = minimize_scalar(loss, bounds=(.5, 3), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature fitting did not converge")
    return min((.5, float(result.x), 3), key=loss)


def ranked(logits, prior):
    # Columns are in UCI order. Stable prior and adjusted sorts implement both tie breaks.
    first = np.argsort(-prior, axis=1, kind="stable")
    by_score = np.argsort(-np.take_along_axis(logits, first, axis=1), axis=1, kind="stable")
    return np.take_along_axis(first, by_score, axis=1)


def per_position(logits, prior, targets, temperature):
    logits = np.asarray(logits, dtype=np.float64)
    ordering = ranked(logits, prior)
    chosen = ordering[:, 0]
    rank = 1 + (ordering == targets[:, None]).argmax(axis=1)
    scaled = logits / temperature
    partition = logsumexp(scaled, axis=1)
    confidence = np.exp(scaled[np.arange(len(logits)), chosen] - partition)
    loss = partition - scaled[np.arange(len(logits)), targets]
    return {"top1": rank == 1, "rank": rank, "predicted": chosen, "confidence": confidence, "nll": loss}


def summarize(details):
    correct, rank = details["top1"], details["rank"]
    confidence = details["confidence"]
    bins = np.array_split(np.argsort(confidence, kind="stable"), min(len(confidence), 15))
    ece = sum(len(subset) * abs(float(correct[subset].mean() - confidence[subset].mean())) for subset in bins) / len(correct)
    return {"n": len(rank), "hits": int(correct.sum()), "top1": float(correct.mean()), "top3": float((rank <= 3).mean()),
            "top5": float((rank <= 5).mean()), "mrr": float((1.0 / rank).mean()), "ece": float(ece),
            "log_loss": float(details["nll"].mean())}
