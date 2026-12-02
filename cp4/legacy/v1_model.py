import json
import math

import numpy as np

from cp4.common.hashing import sha256_file
from cp4.common.paths import LEGACY_MODELS
from train_personalizer_v1 import NAMES


MODEL_DIR = LEGACY_MODELS / "personalizer_v1"
WEIGHTS = MODEL_DIR / "weights.json"
WEIGHTS_SHA256 = "b2a61973a2d06ef8840e7a6b31cc9f3161af046134f726b98236942a5e1f294e"


def load_frozen(run):
    digest = sha256_file(WEIGHTS)
    if digest != WEIGHTS_SHA256:
        raise ValueError("Frozen V1 weights hash mismatch")
    run.artifact(WEIGHTS, input=True, digest=digest)
    weights = json.loads(WEIGHTS.read_text(encoding="utf-8"))
    theta = np.array(weights["theta"], dtype=np.float64)
    if weights["features"] != NAMES or theta.shape != (len(NAMES),) or not np.isfinite(theta).all():
        raise ValueError("Invalid frozen V1 weights or feature definitions")
    return theta, weights["config"]


def score(row, theta=None):
    logits = np.array(row["base"], dtype=np.float64)
    if theta is not None:
        logits += np.asarray(row["x"], dtype=np.float64) @ theta
    ordered = np.argsort(-logits, kind="stable")
    shifted = logits - logits.max()
    probabilities = np.exp(shifted)
    normalization = probabilities.sum()
    probabilities /= normalization
    label = row["label"]
    rank = int(np.flatnonzero(ordered == label)[0]) + 1
    logp = float(shifted[label] - math.log(normalization))
    return ordered, probabilities, rank, logp
