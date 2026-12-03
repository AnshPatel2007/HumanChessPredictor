import numpy as np


def paired_mean_delta(differences, clusters, *, resamples=10_000, seed=20261202, trials=None):
    """Resample whole clusters and pool the paired differences by position."""
    d = np.asarray(differences)
    groups = np.asarray(clusters)
    if d.ndim != 1 or groups.shape != d.shape or not len(d) or not np.isfinite(d).all() or resamples < 1:
        raise ValueError("Paired differences and cluster IDs must be finite, nonempty, and aligned")
    keys, index = np.unique(groups, return_inverse=True)
    counts = np.bincount(index)
    if trials is None:
        sums = np.bincount(index, weights=d.astype(np.float64))
        trials = 1
    else:
        if not isinstance(trials, int) or trials < 1 or d.dtype.kind not in "iu" or ((d < -trials) | (d > trials)).any():
            raise ValueError("Paired hit totals must be integers within the trial count")
        sums = np.zeros(len(keys), dtype=np.int64)
        np.add.at(sums, index, d.astype(np.int64))
    rng = np.random.default_rng(seed)
    reps = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, 128):
        end = min(start + 128, resamples)
        picked = rng.integers(len(keys), size=(end - start, len(keys)))
        reps[start:end] = sums[picked].sum(axis=1) / (trials * counts[picked].sum(axis=1))
    return {"delta": float(sums.sum() / (trials * len(d))), "ci95": np.percentile(reps, [2.5, 97.5]).tolist(),
            "n": len(d), "clusters": len(keys), "resamples": resamples, "seed": seed}
