"""Run and record one WP-15 scaling stage on the frozen development data."""

from functools import cached_property
from math import ceil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.io import atomic_write_json
from cp4.common.paths import DATA
from cp4.eval.bootstrap import paired_mean_delta
from cp4.eval.compare import cluster_key
from cp4.eval.metrics import fit_padded_temperature, per_position, summarize
from cp4.features import extract, sampling, schema
from cp4.features.scaling import FeaturePacks, mixed_indices
from cp4.train import loop
from cp4.train.scaling import Studies, choose_growth, paired, preference, screen
from cp4.train.scaling_data import PackSet


CONTEXT_TESTS = {"elo": ("mover_elo", "opp_elo", "elo_diff"), "clock": schema.CONTEXT["clock"],
                 "eval": ("es_root_best", "eval_losing", "eval_equal", "eval_winning"), "match": schema.CONTEXT["match"]}


def growth_pass(evidence, config):
    return any(row["doubling_gain"] >= config["minimum_doubling_gain"]
               or row["projected_gain"] >= config["minimum_projected_gain"] for row in evidence.values())


def _tuning_grid(config, family):
    rng = np.random.default_rng(np.random.SeedSequence([config["hpo_seed"], config["families"].index(family)]))
    for _ in range(config["initial_hpo_trials_per_family"]):
        yield {"learning_rate": float(loop.BASE_LR[family] * np.exp(rng.uniform(np.log(.45), np.log(2.2)))),
               "weight_decay": float(np.exp(rng.uniform(np.log(.002), np.log(.05))))}


class Stage:
    def __init__(self, directory, n, next_size, config, budget, window, progress, run, previous=None):
        self.directory, self.n, self.next_size = directory, n, next_size
        self.config, self.budget, self.window, self.record, self.previous = config, budget, window, run, previous
        self.builder = FeaturePacks(window, progress, run, config["workers"], width=config["chunk_positions"])
        self.studies = Studies(directory / "studies", config, window, progress, run)
        self.trains, self.evaluations = {}, {}

    @cached_property
    def samples(self):
        values = sampling.load_samples()
        classical = values["POP-TRAIN"][:self.n]
        if len({(row["game_id"], row["ply"]) for row in classical}) != self.n:
            raise ValueError("Requested POP-TRAIN prefix is short or contains duplicate position IDs")
        return {**values, "POP-TRAIN": classical}

    def packs(self, arm, variant="full"):
        variant = "full" if variant == "gated" else variant
        key = arm, variant
        if key not in self.trains:
            self.trains[key] = PackSet(self.builder.train(arm, self.samples["POP-TRAIN"], variant))
        if key not in self.evaluations:
            self.evaluations[key] = {}
            for split in (self.config["tuning_split"], self.config["accuracy_guard_split"],
                          self.config["inspected_target_split"], self.config["post_window_development"]):
                rows = sampling.s1_indices(self.samples, split)
                path = self.builder.pack(arm, f"WP15-{split}", rows, variant, reuse=(split, 0))
                self.evaluations[key][split] = PackSet([path])
        return self.trains[key], self.evaluations[key]

    def fit(self, name, arm, family, *, variant="full", tune_only=False, **kwargs):
        train, val = self.packs(arm, variant)
        if tune_only:
            tuning = self.config["tuning_split"]
            val = {tuning: val[tuning]}
        return self.studies.fit(f"{name}-{arm}-{family}", family, train, val, variant=variant, **kwargs)

    def choose(self, candidate, leader, label, checks, *, context=False, category=None):
        use, detail = preference(candidate, leader, context=context, category=category)
        checks.append({"experiment": label, "category": category, "candidate": candidate["result_path"],
                       "reference": leader["result_path"], **detail})
        return candidate if use else leader

    def run(self):
        arm = self.budget["arm"] if self.previous is None else self.previous["arm"]
        families = self.config["families"]
        determinism = {}
        defaults = {}
        checks = []
        for budget in dict.fromkeys([arm, *self.config["budget_arms"]]):
            determinism[budget] = self.builder.verify_budget(budget, self.samples["POP-VAL"][:1000])
            defaults[budget] = {name: self.fit("E3-default", budget, name) for name in families}
        for budget, items in defaults.items():
            if budget != arm:
                for family in families:
                    self.choose(items[family], defaults[arm][family], "E3-matched-family", checks)
        # Apply the same comparison protocol to the winner of each budget's paired families.
        best_by_budget = {name: self.choose(items[families[1]], items[families[0]], "E3-family", checks)
                          for name, items in defaults.items()}
        leader = best_by_budget[arm]
        for other, candidate in best_by_budget.items():
            if other != arm:
                selected = self.choose(candidate, leader, "E3-budget", checks)
                if selected is candidate:
                    leader = selected
                    arm = other

        shortlist = {}
        for family in families:
            grid = list(_tuning_grid(self.config, family))
            if self.previous is None:
                results = [(self.fit(f"HPO-{i:02}", arm, family, seeds=[0], parameters=parameters, tune_only=True), parameters)
                           for i, parameters in enumerate(grid)]
                shortlist[family] = [parameters for _, parameters in screen(results)]
            else:
                shortlist[family] = self.previous["hpo_shortlist"][family]
            for i, parameters in enumerate(shortlist[family]):
                tested = self.fit(f"HPO-final-{i}", arm, family, parameters=parameters)
                leader = self.choose(tested, leader, "HPO", checks)

        settings = leader["identity"]["settings"]
        family = settings["family"]
        parameters = {key: settings[key] for key in ("learning_rate", "weight_decay")}
        full = leader
        experiments = {"E3": {name: {family: value["result_path"] for family, value in values.items()} for name, values in defaults.items()},
                       "E5": {}, "E6b": {}, "E7": {}}
        train, val = self.packs(arm)
        for threshold in (2550, 2650):
            eligible = np.flatnonzero(train.minimum_elo >= threshold)
            if not len(eligible):
                raise ValueError(f"E5 has no eligible positions at {threshold}")
            tested = self.fit(f"E5-min-{threshold}", arm, family, subset=eligible, parameters=parameters)
            promotes, contrast = preference(tested, full, category="elite_2700")
            experiments["E5"][str(threshold)] = {"report": tested["result_path"], "n": len(eligible),
                                                 "elite_comparison": contrast}
            if promotes:
                weighted = self.fit(f"E5-weight-{threshold}", arm, family, elo_weight=threshold, parameters=parameters)
                experiments["E5"][str(threshold)]["full_size_weighted"] = weighted["result_path"]
                leader = self.choose(weighted, leader, "E5-Elo", checks, category="elite_2700")
        fraction = self.config["mixed_fraction"]
        amount = round(self.n * fraction)
        mixed = mixed_indices(round(self.config["stages"][-1] * fraction), self.window, self.record)[:amount]
        classical_paths = list(train.paths[:ceil((self.n - amount) / self.builder.width)])
        classical_length = sum(len(block["y"]) for block in train.packs[:len(classical_paths)])
        mix_train = PackSet(classical_paths + self.builder.train(arm, mixed, mixed=True))
        mix_view = np.r_[np.arange(self.n - amount), np.arange(classical_length, classical_length + amount)]
        test = self.studies.fit(f"E5-mixed-{arm}-{family}", family, mix_train, val,
                                subset=mix_view, parameters=parameters)
        experiments["E5"]["mixed"] = {"report": test["result_path"], "classical": self.n - amount, "rapid_and_blitz": amount}
        leader = self.choose(test, leader, "E5-formats", checks, category="elite_2700")

        # Fit an ablation series on the same full classical cohort and compare it by category.
        variants = {name: self.fit(f"E6b-{name}", arm, family, variant=name, parameters=parameters)
                    for name in ("noeng", "shallow", "deep", "full", "gated")}
        categories = sorted(variants["full"]["scores"]["POP-VAL"]["categories"])
        category_contrasts = {name: {category: paired(variant, variants["noeng"], "POP-VAL", category)
                                    for category in categories} for name, variant in variants.items() if name != "noeng"}
        harmed = [label for label, contrast in category_contrasts["full"].items() if contrast and
                  contrast["top1"]["delta"] < -.01 and contrast["top1"]["ci95"][1] < 0]
        experiments["E6b"] = {"reports": {name: value["result_path"] for name, value in variants.items()},
                              "paired_by_category": category_contrasts, "full_harm_categories": harmed,
                              "kl_from_noeng": {name: self.influence(item, variants["noeng"])
                                                for name, item in variants.items() if name != "noeng"}}
        for name in ("noeng", "shallow", "deep", "gated"):
            candidate = variants[name]
            if name == "gated" and harmed:
                recovery = all(category_contrasts["gated"][key]["top1"]["delta"] > category_contrasts["full"][key]["top1"]["delta"]
                               for key in harmed)
                use, detail = preference(candidate, leader)
                delta = detail["population"]
                if recovery and delta["top1"]["delta"] > -delta["epsilon"] and detail["calibration_pass"] and detail["target"]["top1"]["ci95"][1] >= 0:
                    leader = candidate
                    experiments["E6b"]["gated_category_guard"] = "selected"
                    continue
            leader = self.choose(candidate, leader, "E6b", checks)

        for name, omitted in CONTEXT_TESTS.items():
            tested = self.fit(f"E7-without-{name}", arm, family, omit=omitted, parameters=parameters)
            use, contrast = preference(tested, full, context=True)
            experiments["E7"][name] = {"report": tested["result_path"], "full_context_reference": full["result_path"], **contrast}
            if use:
                leader = self.choose(tested, leader, "E7", checks, context=True)

        if leader["positions"] != self.n:
            raise ValueError("The selected population model does not use the full requested cohort")
        if leader["scores"]["POP-VAL"]["mean"]["ece"] > .02:
            return {"n": self.n, "gate": "calibration_review", "arm": arm, "leader": leader,
                    "experiments": experiments, "selection": checks, "determinism": determinism,
                    "E-ERR": self.errors(leader, arm)}
        growth = {}
        if self.next_size:
            for name in families:
                matched = {self.n: defaults[arm][name]["scores"]["POP-VAL"]["mean"]["top1"]}
                for count in (self.n // 4, self.n // 2):
                    trial = self.fit(f"E-LC-{count}", arm, name, subset=np.arange(count))
                    matched[count] = trial["scores"]["POP-VAL"]["mean"]["top1"]
                growth[name] = choose_growth(self.n, self.next_size, matched)
        gate = "complete" if not self.next_size else "pass" if growth_pass(growth, self.config["g2"]) else "insufficient_growth"
        return {"n": self.n, "gate": gate, "arm": arm, "leader": leader, "determinism": determinism,
                "hpo_shortlist": shortlist, "growth": growth, "experiments": experiments, "selection": checks,
                "E-ERR": self.errors(leader, arm)}

    def influence(self, tested, reference):
        from collections import defaultdict

        def forecasts(study):
            path = study["predictions"]["POP-VAL"]["ensemble"]
            if sha256_file(Path(path["path"])) != path["sha256"]:
                raise ValueError("WP-15 influence source checksum differs")
            return pq.read_table(path["path"], columns=["pos_id", "legal_moves", "probabilities", "categories"]).to_pylist()

        grouped = defaultdict(list)
        self.window.check(30)
        for row, base in zip(forecasts(tested), forecasts(reference), strict=True):
            if (row["pos_id"], row["legal_moves"]) != (base["pos_id"], base["legal_moves"]):
                raise ValueError("WP-15 engine influence requires paired legal moves")
            p, q = (np.maximum(1e-30, item["probabilities"]) for item in (row, base))
            divergence = float(np.sum(p * np.log(p / q)))
            for name in row["categories"]:
                grouped[name].append(divergence)
        return {name: float(np.mean(values)) for name, values in grouped.items()}

    def errors(self, model, arm):
        variant = model["identity"]["settings"]["variant"]
        _, evaluation = self.packs(arm, variant)
        report = {}
        temperature = None
        for split, pack in evaluation.items():
            self.window.check(45)
            arrays = pack.packs[0]
            prior, targets = arrays["legal_logp"].astype(np.float64), arrays["y_legal"]
            if split == self.config["tuning_split"]:
                temperature = fit_padded_temperature(prior, targets)
            dsc = per_position(prior, prior, targets, temperature)
            artifact = model["predictions"][split]["ensemble"]
            if sha256_file(Path(artifact["path"])) != artifact["sha256"]:
                raise ValueError("WP-15 ensemble prediction checksum differs")
            rows = pq.read_table(artifact["path"], columns=["pos_id", "hit", "rank", "game_id", "event_key", "split", "played", "categories"]).to_pylist()
            metadata = pq.read_table(pack.paths[0] / "meta.parquet", columns=["pos_id", "legal_moves"]).to_pylist()
            if any((record["pos_id"], record["played"]) != (expected["pos_id"], expected["legal_moves"][target])
                   for record, expected, target in zip(rows, metadata, targets, strict=True)):
                raise ValueError("WP-15 ensemble and DSC validation positions differ")
            wins = np.array([row["hit"] for row in rows])
            clusters = [cluster_key(row) for row in rows]
            delta = wins.astype(int) - dsc["top1"].astype(int)
            indices = sampling.s1_indices(self.samples, split)
            records = sampling.materialize(indices)
            spec = self.builder.spec(arm)
            group = extract.group_path(spec, f"WP15-{split}")
            raw = extract.read_feature_group(group, spec, records)
            engine_hits = []
            for row, feature in zip(rows, raw, strict=True):
                self.window.check()
                if row["pos_id"] != feature["pos_id"]:
                    raise ValueError("WP-15 engine and population validation positions differ")
                lines = feature["cand"]
                best = min(lines, key=lambda node: (-node["es"], -node["cp"], node["move"]))["move"] if lines else None
                engine_hits.append(best == row["played"])
            engine_hits = np.array(engine_hits, dtype=np.bool_)
            by_category = {}
            for category in sorted({label for row in rows for label in row["categories"]}):
                mask = np.array([category in row["categories"] for row in rows])
                by_category[category] = {"positions": int(mask.sum()), "delta_vs_dsc": float(delta[mask].mean()),
                                         "misses": int(np.count_nonzero(~wins[mask]))}
            report[split] = {"dsc": summarize(dsc), "paired_vs_dsc": paired_mean_delta(delta, clusters, trials=1),
                             "rank_counts": np.bincount([row["rank"] for row in rows]).tolist(),
                             "engine_top1": float(engine_hits.mean()),
                             "oracle_DSC_engine_or_population_top1": float(np.mean(wins | dsc["top1"] | engine_hits)),
                             "slices_ranked_by_misses": dict(sorted(by_category.items(), key=lambda item: -item[1]["misses"]))}
        return report
