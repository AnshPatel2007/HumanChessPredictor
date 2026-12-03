"""S1 development experiments and the measured G1 decision."""

from collections import Counter
from itertools import product

import numpy as np
from scipy.special import logsumexp

from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.io import atomic_write_json, atomic_write_text
from cp4.common.paths import DATA
from cp4.common.runrec import utc_stamp
from cp4.eval.bootstrap import paired_mean_delta
from cp4.eval.compare import category_metrics, cluster_key, cluster_unit, write_predictions
from cp4.eval.legacy import cached_matches, cached_tables, shared_scores
from cp4.eval.metrics import per_position, summarize
from cp4.features import assemble, extract, sampling, schema
from cp4.train import loop
from cp4.train.data import TensorDataset, prefix_norm


SEEDS = (0, 1, 2)
REPORT_SPLITS = ("POP-VAL", "POSTWIN-DEV", "TGT-DEV-C", "WCC-RETRO")
CURVE = (2500, 5000, 10_000, 20_000)


def _probs(logits, temperature):
    scores = logits / temperature
    return np.exp(scores - logsumexp(scores, axis=1, keepdims=True))


def seed_summary(measures):
    return {name: float(np.mean([value[name] for value in measures])) for name in ("top1", "log_loss", "ece", "mrr")} | {
        "top1_seed_sd": float(np.std([value["top1"] for value in measures], ddof=1))}


def select_family(models):
    population = {family: seed_summary([model["selected"] for model in seeds]) for family, seeds in models.items()}
    winner = "linear"
    tags = []
    for challenger in ("mlp", "settf"):
        left, right = population[challenger], population[winner]
        differences = np.array([m["selected"]["top1"] for m in models[challenger]]) - \
            np.array([m["selected"]["top1"] for m in models[winner]])
        margin = max(.0015, float(differences.std(ddof=1)))
        delta = left["top1"] - right["top1"]
        ll_gap = left["log_loss"] - right["log_loss"]
        use = (delta >= margin and ll_gap <= .005 and left["ece"] <= .02) or (abs(delta) < margin and ll_gap <= -.003)
        tags.append({"challenger": challenger, "reference": winner, "top1_delta": delta, "margin": margin,
                     "ll_delta": ll_gap, "preference": use})
        if use:
            winner = challenger
    return winner, population, tags


def gate(population, target, calibrated_ll_delta, ece):
    gain = population["delta"]
    if gain >= .015 and population["ci95"][0] > 0 and target["delta"] >= .01 and calibrated_ll_delta <= .005 and ece <= .02:
        return "PASS"
    return "WEAK" if gain >= .005 else "FAIL"


def run_s1(window, progress, run, device):
    spec = assemble.settings_for()
    run.artifact(extract.S1_CONFIG, input=True)
    samples = sampling.load_samples()
    reference = assemble.locate_tensors(spec, "full", "POP-VAL").parent
    norm = reference / "norm_stats_S1.json"
    datasets = {split: TensorDataset(reference / split, norm, device) for split in REPORT_SPLITS}
    baseline_scores = {split: loop.predict(None, data, 512, window) for split, data in datasets.items()}
    from cp4.eval.metrics import fit_padded_temperature

    dsc_temperature = fit_padded_temperature(baseline_scores["POP-VAL"], datasets["POP-VAL"].arrays["y_legal"])
    baselines, dsc_details = {}, {}
    cached = cached_tables(run)
    for split, data in datasets.items():
        window.check(30)
        raw = baseline_scores[split]
        dsc_details[split] = details = per_position(raw, data.arrays["legal_logp"], data.arrays["y_legal"], dsc_temperature)
        predictions = DATA / "predictions/dsc" / f"{split}.parquet"
        write_predictions(predictions, data, details, _probs(raw, dsc_temperature))
        run.artifact(predictions)
        baselines[split] = {"dsc": summarize(details)}
        if split in cached:
            records = sampling.materialize(sampling.s1_indices(samples, split))
            for name, table in cached[split].items():
                matches = cached_matches(records, table)
                baselines[split][name] = {"n": len(matches), "full_count": len(records),
                                          "hits": sum(row["hit"] for row in matches.values())}
        if split == "POP-VAL":
            records = sampling.materialize(sampling.s1_indices(samples, split))
            shared = shared_scores(records, data, 4, window, run)
            temperature = fit_padded_temperature(shared, data.arrays["y_legal"])
            details = per_position(shared, raw, data.arrays["y_legal"], temperature)
            baselines[split]["v1_shared"] = summarize(details)
            output = DATA / "predictions/v1_shared/POP-VAL.parquet"
            write_predictions(output, data, details, _probs(shared, temperature))
            run.artifact(output)

    models, variants, curves = {}, {}, {}
    full_paths = {}
    for variant in schema.VARIANTS:
        parent = assemble.locate_tensors(spec, variant, "POP-TRAIN").parent
        normalization = parent / "norm_stats_S1.json"
        source = TensorDataset(parent / "POP-TRAIN", normalization, device)
        val = TensorDataset(parent / "POP-VAL", normalization, device)
        if [row["pos_id"] for row in val.metadata] != [row["pos_id"] for row in datasets["POP-VAL"].metadata]:
            raise ValueError("S1 ablation is outside the fixed POP-VAL position order")
        families = loop.BASE_LR if variant == "full" else ("mlp", "settf")
        for family in families:
            entries = []
            for seed in SEEDS:
                setup = loop.Settings(family, seed, variant=variant)
                folder, result = loop.fit(source, val, normalization, setup, device, window, progress, run)
                entries.append(result)
                if variant == "full":
                    full_paths[family, seed] = folder
            variants[variant, family] = entries
            if variant == "full":
                models[family] = entries
    for family, n in product(("mlp", "settf"), CURVE):
        if n == 20_000:
            curves[family, n] = [entry["selected"]["top1"] for entry in models[family]]
            continue
        normalization = prefix_norm(reference, n)
        source = TensorDataset(reference / "POP-TRAIN", normalization, device)
        val = TensorDataset(reference / "POP-VAL", normalization, device)
        entries = []
        for seed in SEEDS:
            _, result = loop.fit(source, val, normalization, loop.Settings(family, seed, count=n), device, window, progress, run)
            entries.append(result["selected"]["top1"])
        curves[family, n] = entries
    winner, family_results, rule_log = select_family(models)
    target_metrics, target_top1, error_tables, paired, ensembles = {}, {}, {}, {}, {}
    ensemble_temperature = None
    for split, data in datasets.items():
        measures, hits, mean_logits = [], [], np.zeros_like(baseline_scores[split])
        for seed in SEEDS:
            folder = full_paths[winner, seed]
            model, temperature = loop.load_model(folder, device)
            metrics, details, _, logits = loop.assess(model, data, 512, window, temperature)
            probs = _probs(logits, temperature)
            output = DATA / "predictions" / folder.name / f"{split}.parquet"
            write_predictions(output, data, details, probs)
            run.artifact(output)
            measures.append(metrics)
            hits.append(details["top1"])
            mean_logits += logits / len(SEEDS)
        seed_hits = np.array(hits, dtype=np.float64).mean(axis=0)
        target_top1[split] = seed_hits
        metrics = seed_summary(measures)
        target_metrics[split] = metrics
        paired[split] = paired_mean_delta(seed_hits - dsc_details[split]["top1"], [cluster_key(row) for row in data.metadata])
        paired[split]["cluster_unit"] = cluster_unit(split)
        if split == "POP-VAL":
            ensemble_temperature = fit_padded_temperature(mean_logits, data.arrays["y_legal"])
        detail = per_position(mean_logits, data.arrays["legal_logp"], data.arrays["y_legal"], ensemble_temperature)
        ensembles[split] = summarize(detail)
        if split in {"POP-VAL", "TGT-DEV-C"}:
            ensemble_probs = _probs(mean_logits, ensemble_temperature)
            error_tables[split] = _errors(split, samples, spec, data, ensemble_probs, dsc_details[split], window, run)
    ablations = _ablation(variants, spec, datasets["POP-VAL"], window, run, device)
    scored = {split: [{"player": player, "n": int(mask.sum()), "top1": float(target_top1[split][mask].mean()),
                       "dsc_top1": float(dsc_details[split]["top1"][mask].mean())}
                      for player in ("gukesh", "sindarov") if (mask := np.array([row["target"] == player for row in data.metadata])).any()]
              for split, data in datasets.items()}
    pop, target = paired["POP-VAL"], paired["TGT-DEV-C"]
    final = target_metrics["POP-VAL"]
    verdict = gate(pop, target, final["log_loss"] - baselines["POP-VAL"]["dsc"]["log_loss"], final["ece"])
    report = {"gate": verdict, "scope": "inspected development and retrospective", "winning_family": winner,
              "model_ids": [entry["model_id"] for entry in models[winner]], "baselines": baselines,
              "model_checkpoints": [{"model_id": entry["model_id"], "weights_sha256": entry["weights_sha256"],
                                     "result_sha256": sha256_file(loop.MODELS / entry["model_id"] / "result.json")}
                                    for entry in models[winner]],
              "E4a": family_results, "selection": rule_log, "E6a": ablations, "E-LC": _curve_summary(curves),
              "E-ERR": error_tables, "results": target_metrics, "ensembles": ensembles,
              "ensemble_temperature": ensemble_temperature, "per_player": scored,
              "paired_vs_dsc": paired, "feature_config_sha256": sha256_obj(spec)}
    _report(report, run)
    return report


def _curve_summary(curves):
    output = {}
    for family in ("mlp", "settf"):
        values = np.asarray([curves[family, size] for size in CURVE])
        slopes = np.polyfit(np.log2(CURVE), values, 1)[0]
        output[family] = {"positions": list(CURVE), "top1_by_seed": values.tolist(),
                          "top1_pp_per_doubling": float(slopes.mean() * 100), "seed_slopes_pp": (slopes * 100).tolist()}
    return output


def _ablation(variants, spec, reference, window, run, device):
    output, engine_free = {}, {}
    for variant in ("noeng", "shallow", "deep", "full", "gated"):
        for family in ("mlp", "settf"):
            records = variants[variant, family]
            path = assemble.locate_tensors(spec, variant, "POP-VAL")
            dataset = TensorDataset(path, path.parent / "norm_stats_S1.json", device)
            if [row["pos_id"] for row in dataset.metadata] != [row["pos_id"] for row in reference.metadata]:
                raise ValueError("Ablation predictions cannot be paired")
            kl_rows = []
            for seed, entry in zip(SEEDS, records, strict=True):
                mod, t = loop.load_model(loop.MODELS / entry["model_id"], device)
                logits = loop.predict(mod, dataset, 512, window)
                distribution = _probs(logits, t)
                if variant == "noeng":
                    engine_free[family, seed] = distribution
                ref = engine_free[family, seed]
                kl_rows.append((distribution * (np.log(np.maximum(1e-35, distribution)) - np.log(np.maximum(1e-35, ref)))).sum(1))
            mean_kl = np.mean(kl_rows, axis=0)
            categories = sorted(set(category for row in reference.metadata for category in row["categories"]))
            by_cat = {label: float(mean_kl[[label in row["categories"] for row in reference.metadata]].mean()) for label in categories}
            output[f"{family}/{variant}"] = {**seed_summary([entry["selected"] for entry in records]), "kl_by_category": by_cat}
    return output


def _errors(split, samples, spec, data, mean_policy, dsc, window, run):
    records = sampling.materialize(sampling.s1_indices(samples, split))
    raw = extract.read_feature_group(extract.group_path(spec, split), spec, records)
    targets = data.arrays["y_legal"]
    scores = np.full_like(mean_policy, -np.inf)
    np.log(mean_policy, out=scores, where=mean_policy > 0)
    details = per_position(scores, data.arrays["legal_logp"], targets, 1)
    path = run.path / f"error_{split}.parquet"
    predictions = write_predictions(path, data, details, mean_policy)
    run.artifact(path)
    names = Counter()
    oracle = 0
    for row, feat, dsc_hit in zip(predictions, raw, dsc["top1"], strict=True):
        window.check()
        moves = feat["cand"]
        best = min(moves, key=lambda line: (-line["es"], -line["cp"], line["move"]))["move"] if moves else None
        eng_hit = row["played"] == best
        names[("dsc" if dsc_hit else "miss_dsc") + "/" + ("engine" if eng_hit else "miss_engine")] += 1
        oracle += bool(row["hit"] or dsc_hit or eng_hit)
    return {"categories": category_metrics(predictions), "dsc_and_engine": dict(names),
            "model_rank_counts": dict(Counter(str(row["rank"]) for row in predictions)),
            "oracle_switch_hits": oracle, "oracle_switch_denominator": len(predictions)}


def _report(report, run):
    base = DATA / "reports" / f"S1_{utc_stamp(run.start)}"
    atomic_write_json(base.with_suffix(".json"), report)
    lines = ["# S1 population evaluation", "", f"G1 **{report['gate']}**. Selected family **{report['winning_family']}**.",
             "All scores below are inspected development or WCC retrospective measurements.", "",
             "| Split | Positions | Clusters | DSC Top-1 | Model mean Top-1 | Paired delta and 95% CI (pp) |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for split, paired in report["paired_vs_dsc"].items():
        dsc = report["baselines"][split]["dsc"]["top1"]
        score = report["results"][split]["top1"]
        lo, hi = paired["ci95"]
        lines.append(f"| {split} | {paired['n']:,} | {paired['clusters']} {paired['cluster_unit']} | {dsc:.2%} | {score:.2%} | "
                     f"{100 * paired['delta']:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] |")
    atomic_write_text(base.with_suffix(".md"), "\n".join(lines) + "\n")
    run.artifact(base.with_suffix(".json"))
    run.artifact(base.with_suffix(".md"))
    run.log(f"G1 {report['gate']}. Report {base.name}.")
