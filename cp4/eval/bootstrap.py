import numpy as np


def paired_mean_delta(differences, clusters, *, resamples=10_000, seed=20261202):
    """Resample whole clusters and pool the paired differences by position."""
    d = np.asarray(differences, dtype=np.float64)
    groups = np.asarray(clusters)
    if d.ndim != 1 or groups.shape != d.shape or not len(d) or not np.isfinite(d).all() or resamples < 1:
        raise ValueError("Paired differences and cluster IDs must be finite, nonempty, and aligned")
    keys, index = np.unique(groups, return_inverse=True)
    counts = np.bincount(index)
    sums = np.bincount(index, weights=d)
    rng = np.random.default_rng(seed)
    reps = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, 128):
        end = min(start + 128, resamples)
        picked = rng.integers(len(keys), size=(end - start, len(keys)))
        reps[start:end] = sums[picked].sum(axis=1) / counts[picked].sum(axis=1)
    return {"delta": float(d.mean()), "ci95": np.percentile(reps, [2.5, 97.5]).tolist(),
            "n": len(d), "clusters": len(keys), "resamples": resamples, "seed": seed}
