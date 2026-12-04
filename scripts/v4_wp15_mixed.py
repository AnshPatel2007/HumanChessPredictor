"""Evaluate a fixed medium-budget extension to the saved WP-15 deep prefix."""

import pyarrow.parquet as pq

from cp4.common.hashing import sha256_obj
from cp4.features import extract, sampling
from cp4.features.scaling import FeaturePacks
from cp4.features.store import read_rows
from cp4.train.scaling import Studies, paired
from cp4.train.scaling_data import PackSet


def deep_prefix(group, spec, records, count, check):
    """Read an exact prefix of an interrupted block using the original input keys."""
    if not 0 < count <= len(records) or count % extract.CHUNK:
        raise ValueError("The selected deep prefix must end at a complete feature checkpoint")
    rows = []
    for start in range(0, count, extract.SHARD):
        check()
        index = start // extract.SHARD
        shard = records[start:start + extract.SHARD]
        saved = group / f"shard_{index:05d}.parquet"
        if saved.with_suffix(".done").exists():
            part = read_rows(saved, extract._inputs(spec, shard))
            if len(part) != len(shard):
                raise ValueError("Saved deep feature shard has the wrong row count")
            rows.extend(part[:count - start])
            continue
        for offset in range(0, min(count - start, len(shard)), extract.CHUNK):
            check()
            batch = shard[offset:offset + extract.CHUNK]
            path = group / "parts" / f"{index:05d}_{offset // extract.CHUNK:02d}.parquet"
            saved_rows = read_rows(path, extract._inputs(spec, batch))
            if len(saved_rows) != len(batch):
                raise ValueError("Saved deep feature part has the wrong row count")
            rows.extend(saved_rows)
    if [row["pos_id"] for row in rows] != [row["pos_id"] for row in records[:count]]:
        raise ValueError("Saved deep features differ from the frozen population prefix")
    return rows


class MixedPacks(FeaturePacks):
    def __init__(self, window, progress, run, config, deep_count, selected):
        super().__init__(window, progress, run, config["workers"], width=config["chunk_positions"])
        self.deep_count = deep_count
        self.selected = selected
        self.deep_start = deep_count // self.width * self.width
        self.partial_group = f"WP15-deep-prefix-{deep_count:06d}"

    def _raw(self, arm, group, rows, *, reuse=None):
        if (arm, group) != ("deep", self.partial_group):
            if arm == "deep":
                raise ValueError("The mixed study can only read previously verified deep features")
            return super()._raw(arm, group, rows, reuse=reuse)

        original = sampling.materialize(self.selected[self.deep_start:self.deep_start + self.width])
        spec = self.spec(arm)
        source = extract.group_path(spec, f"WP15-classical-{self.deep_start:06d}")
        features = deep_prefix(source, spec, original, len(rows), self.window.check)
        if [row["pos_id"] for row in features] != [row["pos_id"] for row in rows]:
            raise ValueError("The requested deep tensor positions do not match their source")
        stats = extract.accuracy_checks(rows, features)
        if stats["failure_rate"] >= .001:
            raise ValueError("Saved deep features did not pass the WP-10 failure-rate limit")
        self.run.log(f"Reused {len(rows):,} verified deep rows from {source.parent.name}")
        return features, stats

    def deep(self):
        paths = []
        for offset in range(0, self.deep_start, self.width):
            paths.append(self.pack("deep", f"WP15-classical-{offset:06d}",
                                   self.selected[offset:offset + self.width]))
        if self.deep_start < self.deep_count:
            paths.append(self.pack("deep", self.partial_group, self.selected[self.deep_start:self.deep_count]))
        return paths

    def medium(self):
        paths = []
        start = self.deep_count
        while start < len(self.selected):
            end = min(len(self.selected), (1 + start // self.width) * self.width)
            paths.append(self.pack("medium", f"WP15-classical-{start:06d}", self.selected[start:end],
                                   reuse=("POP-TRAIN", start) if start % extract.SHARD == 0 else None))
            start = end
        return paths


def experiment(directory, plan, config, window, progress, run):
    deep_count, total = plan["deep_positions"], plan["total_positions"]
    samples = sampling.load_samples()
    selected = samples["POP-TRAIN"][:total]
    keys = [f"{row['game_id']}:{row['ply']}" for row in selected]
    if len(keys) != total or len(set(keys)) != total:
        raise ValueError("The 50,000-position training prefix is short or contains duplicates")

    packs = MixedPacks(window, progress, run, config, deep_count, selected)
    deep = packs.deep()
    baseline = PackSet(deep)
    if baseline.n != deep_count:
        raise ValueError("Deep tensor count differs from the approved boundary")
    receipt = packs.verify_budget("medium", samples["POP-VAL"][:1000])
    mixed = PackSet([*deep, *packs.medium()])
    tensor_keys = [key for path in mixed.paths
                   for key in pq.read_table(path / "meta.parquet", columns=["pos_id"])["pos_id"].to_pylist()]
    if tensor_keys != keys:
        raise ValueError("Mixed study tensors differ from the approved position manifest")

    evaluation = {}
    for name in (config["tuning_split"], config["accuracy_guard_split"],
                 config["inspected_target_split"], config["post_window_development"]):
        rows = sampling.s1_indices(samples, name)
        evaluation[name] = PackSet([packs.pack("medium", f"WP15-{name}", rows, reuse=(name, 0))])

    studies = Studies(directory / "studies", config, window, progress, run)
    results = {}
    for family in config["families"]:
        prior = studies.fit(f"deep-{deep_count}-{family}", family, baseline, evaluation)
        current = studies.fit(f"deep-medium-{total}-{family}", family, mixed, evaluation)
        comparisons = {name: paired(current, prior, name) for name in evaluation}
        results[family] = {"baseline": prior, "candidate": current, "paired": comparisons}
    viable = [item["candidate"] for item in results.values()
              if item["candidate"]["scores"]["POP-VAL"]["mean"]["ece"] <= .02]
    leader = max(viable or [item["candidate"] for item in results.values()],
                 key=lambda result: result["scores"]["POP-VAL"]["mean"]["top1"])
    return {"n": total, "gate": "exploratory_review" if viable else "calibration_review", "arm": "deep-medium",
            "plan": plan, "medium_positions": total - deep_count,
            "deep_positions_sha256": sha256_obj(keys[:deep_count]), "medium_positions_sha256": sha256_obj(keys[deep_count:]),
            "determinism": {"medium": receipt}, "leader": leader, "comparisons": results}
