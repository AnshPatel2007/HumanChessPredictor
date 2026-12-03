"""Checkpointed population experiments and paired development comparisons."""

from dataclasses import asdict
from functools import lru_cache

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.io import atomic_write_json
from cp4.eval.bootstrap import paired_mean_delta
from cp4.eval.compare import category_metrics, cluster_key, write_predictions
from cp4.eval.metrics import fit_padded_temperature, per_position, summarize
from cp4.features.extract import configuration
from . import loop
from .scaling_data import PopulationData, normalization


def choose_growth(size, future, matched):
    mean = {int(n): float(v) for n, v in matched.items()}
    doubling = mean[size] - mean[size // 2]
    x, observed = np.array(sorted(mean.items()), dtype=np.float64).T
    x /= size

    def fit(exponent):
        design = np.column_stack((np.ones(len(x)), x**(-exponent)))
        beta = np.linalg.lstsq(design, observed, rcond=None)[0]
        return np.square(design @ beta - observed).sum(), beta

    result = minimize_scalar(lambda c: fit(c)[0], bounds=(.001, 5), method="bounded")
    _, beta = fit(result.x)
    projection = beta[1] * ((future / size)**(-result.x) - 1)
    return {"matched": matched, "doubling_gain": float(doubling), "projected_gain": float(projection)}


def _audit_logits(logits, prior, targets, temperature):
    details = per_position(logits, prior, targets, temperature)
    normalized = logits / temperature
    probabilities = np.exp(normalized - logsumexp(normalized, axis=1, keepdims=True))
    if (not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)
            or not np.array_equal(per_position(normalized, prior, targets, 1)["predicted"], details["predicted"])):
        raise ValueError("WP-15 legal-move distribution failed the calibration audit")
    return details, probabilities


class Studies:
    def __init__(self, directory, config, window, progress, run):
        self.directory, self.config = directory, config
        self.window, self.progress, self.run = window, progress, run

    def fit(self, label, family, train, evaluation, *, subset=None, omit=(), elo_weight=None,
            variant="full", seeds=None, parameters=None):
        self.window.check(60)
        parameters = parameters or {}
        seeds = self.config["seeds"] if seeds is None else seeds
        subset = np.arange(train.n) if subset is None else np.asarray(subset, dtype=np.int64)
        config = loop.Settings(family, 0, variant=variant, strict=True, max_epochs=self.config["max_epochs"],
                               patience=self.config["patience"], **parameters)
        identity = {"label": label, "train": train.digest(subset), "evaluation": {name: list(pack.digests) for name, pack in evaluation.items()},
                    "omit": list(omit), "elo_weight": elo_weight, "settings": asdict(config), "seeds": list(seeds)}
        out = self.directory / f"{label}-{sha256_obj(identity)[:12]}"
        destination = out / "result.json"
        if destination.exists():
            record = configuration(destination)
            if record["identity"] != identity:
                raise ValueError(f"Study recipe changed at {destination}")
            return record
        norm = normalization(train, subset, self.window)
        source = PopulationData(train, norm, indices=subset, omit=omit, elo_weight=elo_weight)
        tuning = self.config["tuning_split"]
        if next(iter(evaluation)) != tuning:
            raise ValueError("Calibrate on the designated tuning split before evaluating another split")
        val = PopulationData(evaluation[tuning], norm, evaluation=True, omit=omit)
        models = []
        for seed in seeds:
            settings = loop.Settings(**{**asdict(config), "seed": seed})
            model_path, outcome = loop.fit(source, val, norm, settings, "cuda", self.window, self.progress, self.run)
            models.append({"model_id": model_path.name, "weight_file": outcome["weights"],
                           "weight_sha256": outcome["weights_sha256"], "selected_epoch": outcome["selected"]["epoch"]})
        del source
        scores, paths = {}, {}
        with loop.attention_context(True):
            for split, pack in evaluation.items():
                data = val if split == tuning else PopulationData(pack, norm, evaluation=True, omit=omit)
                prior, targets = data.arrays["legal_logp"], data.arrays["y_legal"]
                results, array, members = [], [], []
                for member in models:
                    model, temperature = loop.load_model(loop.MODELS / member["model_id"], "cuda")
                    logits = loop.predict(model, data, 512, self.window)
                    details, _ = _audit_logits(logits, prior, targets, temperature)
                    path = out / f"{split}-{len(results)}.parquet"
                    write_predictions(path, data, details)
                    members.append({"path": str(path), "sha256": sha256_file(path)})
                    results.append(summarize(details))
                    array.append(logits)
                    del model
                mean_logits = np.mean(array, axis=0)
                if split == tuning:
                    ensemble_temperature = fit_padded_temperature(mean_logits, targets)
                details, probabilities = _audit_logits(mean_logits, prior, targets, ensemble_temperature)
                path = out / f"{split}-ensemble.parquet"
                rows = write_predictions(path, data, details, probabilities)
                mean = {key: float(np.mean([value[key] for value in results])) for key in results[0]}
                elite = data.mover_elo >= 2700
                scores[split] = {"mean": mean, "member_metrics": results, "ensemble": summarize(details),
                                 "categories": category_metrics(rows), "n": len(data)}
                if elite.any():
                    scores[split]["elite_2700"] = summarize({key: values[elite] for key, values in details.items()})
                paths[split] = {"members": members, "ensemble": {"path": str(path), "sha256": sha256_file(path)}}
        record = {"identity": identity, "result_path": str(destination), "models": models,
                  "norm": {"path": str(norm), "sha256": sha256_file(norm)}, "positions": len(subset),
                  "scores": scores, "predictions": paths, "ensemble_temperature": ensemble_temperature}
        atomic_write_json(destination, record)
        self.run.artifact(destination)
        return record


@lru_cache(maxsize=20)
def _predictions(path, digest):
    from pathlib import Path

    path = Path(path)
    if sha256_file(path) != digest:
        raise ValueError(f"Stored population prediction changed at {path}")
    return pq.read_table(path, columns=["pos_id", "played", "game_id", "event_key", "split", "hit", "nll", "categories"]).to_pylist()


def paired(challenger, reference, split, category=None):
    def members(info):
        return [_predictions(seed["path"], seed["sha256"]) for seed in info["predictions"][split]["members"]]

    rows, base = members(challenger), members(reference)
    original = rows[0]
    expected = [(row["pos_id"], row["played"]) for row in original]
    if len(rows) != len(base) or any([(r["pos_id"], r["played"]) for r in arm] != expected for arm in (*rows, *base)):
        raise ValueError("Population models were scored on different positions or seeds")
    indices = [i for i, row in enumerate(base[0]) if category is None or category in row["categories"]]
    if not indices:
        return None
    clusters = [cluster_key(original[i]) for i in indices]
    hits = np.asarray([[int(a[i]["hit"]) - int(b[i]["hit"]) for i in indices] for a, b in zip(rows, base, strict=True)])
    ll = np.asarray([[a[i]["nll"] - b[i]["nll"] for i in indices] for a, b in zip(rows, base, strict=True)])
    return {"top1": paired_mean_delta(hits.sum(0), clusters, trials=len(rows)),
            "log_loss": paired_mean_delta(ll.mean(0), clusters),
            "epsilon": max(.0015, float(hits.mean(axis=1).std(ddof=1))) if len(rows) > 1 else .0015}


def preference(challenger, reference, *, context=False, category=None):
    delta = paired(challenger, reference, "POP-VAL", category)
    if delta is None:
        raise ValueError(f"An approved comparison has no qualifying positions: {category}")
    target = paired(challenger, reference, "TGT-VAL")
    score, ll, epsilon = delta["top1"]["delta"], delta["log_loss"]["delta"], delta["epsilon"]
    calibration = challenger["scores"]["POP-VAL"]["mean"]["ece"] <= .02 and ll <= .005
    safe = target["top1"]["ci95"][1] >= 0
    if context:
        use = (score >= epsilon or (score >= 0 and delta["log_loss"]["ci95"][1] < 0)) and calibration and safe
    else:
        use = (score >= epsilon and calibration or abs(score) < epsilon and ll <= -.003 and calibration) and safe
    return use, {"population": delta, "target": target, "calibration_pass": calibration, "selected": use}


def screen(results):
    """Choose a seed-0 HPO shortlist by the approved accuracy and loss constraints."""
    minimum = min(value["scores"]["POP-VAL"]["mean"]["log_loss"] for value, _ in results)
    viable = [(value, parameters) for value, parameters in results if value["scores"]["POP-VAL"]["mean"]["log_loss"] <= minimum + .005
              and value["scores"]["POP-VAL"]["mean"]["ece"] <= .02]
    return sorted(viable, key=lambda pair: -pair[0]["scores"]["POP-VAL"]["mean"]["top1"])[:2]
