"""Open-set feature packs for repeated nested WP-15 fits."""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.io import atomic_write_json
from cp4.common.paths import CONFIGS, DATA
from . import assemble, dsc_batch, engine, extract, repertoire, sampling
from .positions import replay
from .store import POLICY_SCHEMA, RAW_SCHEMA, read_rows, verified, write_rows


def mixed_indices(limit, window, run):
    """Build a separate, deterministic open training supplement, capped per game."""
    path = DATA / "manifests/wp15_mixed.parquet"
    key = {"split_manifest": (CONFIGS / "splits_v1.sha256").read_text().strip(), "limit": limit,
           "version": 1, "seed": sampling.SEED}
    if verified(path, key):
        return read_rows(path, key)
    rng = np.random.default_rng(sampling.SEED)
    queues = defaultdict(list)
    for game in sampling.games("POP-TRAIN", sampling.GAME_SAMPLE_COLUMNS):
        if game["format"] in {"rapid", "blitz"} and min(game["white_elo"] or 0, game["black_elo"] or 0) >= 2400:
            queues[game["format"]].append(game)
    for values in queues.values():
        rng.shuffle(values)

    def sample(fmt):
        for game in queues[fmt]:
            window.check()
            for ply in sampling.sampled_plies(game, rng, population=True):
                yield dict(split="POP-TRAIN", game_id=game["game_id"], event_key=game["event_key"], ply=ply)

    rapid, blitz = sample("rapid"), sample("blitz")
    result = []
    for i in range(limit):
        row = next(blitz if i % 3 == 2 else rapid, None)
        if row is None:
            raise ValueError("Insufficient open rapid/blitz positions for the frozen E5 mix")
        result.append(row)
    marker = write_rows(path, result, sampling.SAMPLE_SCHEMA, key)
    run.artifact(path, digest=marker["sha256"])
    return result


class FeaturePacks:
    def __init__(self, window, progress, run, workers, *, width):
        self.window, self.progress, self.run, self.workers = window, progress, run, workers
        self.width = width
        self.stockfish, self.settings = extract.engine_configuration()
        dsc = extract.configuration(extract.DSC_CONFIG)
        self.policy = extract.policy_spec(dsc["precision"], dsc["batch_size"])
        self.arms = extract.configuration(extract.PILOT)["arms"]
        self.book_paths = None
        self.model = None

    @lru_cache(maxsize=9)
    def spec(self, arm):
        return extract.feature_spec(self.policy, self.stockfish, self.settings, self.arms[arm], "engine_union")

    def _model(self):
        if self.model is None:
            self.model = dsc_batch.DscBatch()
        return self.model

    def _recycle(self, spec, group, rows, split, offset, *, policy):
        prefix, schema = ("dsc_", POLICY_SCHEMA) if policy else ("", RAW_SCHEMA)
        source = extract.group_path(spec, split, prefix=prefix)
        destination = extract.group_path(spec, group, prefix=prefix)
        for start in range(0, len(rows), extract.SHARD):
            self.window.check()
            key = extract._inputs(spec, rows[start:start + extract.SHARD])
            target = destination / f"shard_{start // extract.SHARD:05}.parquet"
            origin = source / f"shard_{(offset + start) // extract.SHARD:05}.parquet"
            if not target.with_suffix(".done").exists():
                prior = extract._prefix_checkpoint(origin, key)
                if prior is not None:
                    write_rows(target, prior, schema, key)

    def _raw(self, arm, group, rows, *, reuse=None):
        spec = self.spec(arm)
        if reuse:
            self._recycle(self.policy, group, rows, *reuse, policy=True)
            self._recycle(spec, group, rows, *reuse, policy=False)
        self.progress.write(force=True, stage="WP-15 DSC policy extraction", dataset=group, total=len(rows),
                            processed=0, checkpointed=0, positions_per_s=None, eta_s=None)
        policies = extract.policies(rows, group, self.policy, self._model, self.window, self.progress, self.run)
        if self.model is not None:
            self.model = None
            import torch

            torch.cuda.empty_cache()
        self.progress.write(force=True, stage=f"WP-15 engine extraction · {arm}", dataset=group,
                            total=len(rows), processed=0, checkpointed=0, positions_per_s=None, eta_s=None)
        with engine.workers(self.workers, self.stockfish, self.settings) as pool:
            raw = extract.analyze(rows, policies, group, spec, self.settings, pool, self.window, self.progress, self.run)
        stats = extract.accuracy_checks(rows, raw)
        checked_splits = {"POP-VAL", "TGT-VAL", "TGT-DEV-C", "POSTWIN-DEV"}
        if stats["failure_rate"] >= .001 or (rows[0]["split"] in checked_splits and stats["coverage"] < .99):
            raise ValueError(f"WP-10 acceptance failed in {arm}/{group}: {stats}")
        self.run.log(f"WP-15 {arm}/{group} checked {stats}")
        return raw, stats

    def verify_budget(self, arm, indices):
        spec = self.spec(arm)
        marker = DATA / "features" / sha256_obj(spec)[:20] / "wp15_determinism.json"
        if marker.is_file():
            record = extract.configuration(marker)
            if record["feature_sha256"] != sha256_obj(spec) or record["n"] != len(indices):
                raise ValueError("Feature determinism receipt does not match the requested budget")
            return record
        rows = sampling.materialize(indices)
        expected = None
        for trial in (1, 2):
            raw, _ = self._raw(arm, f"WP15-verify-{arm}-{trial}", rows)
            observed = sha256_obj(raw)
            if expected and observed != expected:
                raise ValueError(f"Independent WP-15 extraction differed for {arm}")
            expected = observed
        record = {"feature_sha256": sha256_obj(spec), "paired_content_sha256": expected, "n": len(rows)}
        atomic_write_json(marker, record)
        self.run.artifact(marker)
        return record

    def _book(self, rows):
        relevant = defaultdict(lambda: (set(), set()))
        for row in rows:
            self.window.check()
            key = replay(row["history"]).epd()
            players, events = relevant[key]
            players.add(row["player"])
            events.add(row["event_key"])
        if self.book_paths is None:
            self.book_paths = repertoire.build(self.window, self.run)
        digest = sha256_obj({p.name: extract.configuration(p.with_suffix(".done"))["sha256"] for p in self.book_paths})
        return repertoire.Repertoire.from_paths(self.book_paths, relevant, self.window.check), digest

    def pack(self, arm, group, indices, variant="full", *, reuse=None):
        spec = self.spec(arm)
        variant = "full" if variant == "gated" else variant
        out = assemble.locate_tensors(spec, variant, group)
        receipt = out / "wp15.json"
        fingerprint = sha256_obj([f"{row['game_id']}:{row['ply']}" for row in indices])
        if receipt.is_file():
            record = extract.configuration(receipt)
            if record["positions_sha256"] != fingerprint or record["tensor_sha256"] != sha256_file(out / "complete.json"):
                raise ValueError(f"WP-15 tensor checkpoint differs at {out}")
            return out
        self.window.check(90)
        rows = sampling.materialize(indices)
        self.window.check(30)
        raw, stats = self._raw(arm, group, rows, reuse=reuse)
        book, book_sha = self._book(rows)
        self.progress.write(force=True, stage=f"WP-15 tensor assembly · {arm}", dataset=group)
        assemble.group(rows, raw, book, book_sha, spec, variant, out, self.window, self.progress, self.run)
        atomic_write_json(out.parent / "feature_schema.json", assemble.schema.specification())
        atomic_write_json(receipt, {"positions_sha256": fingerprint, "tensor_sha256": sha256_file(out / "complete.json"),
                                    "min_elo": [min(row["white_elo"], row["black_elo"]) for row in rows],
                                    "mover_elo": [row["white_elo" if row["ply"] % 2 == 0 else "black_elo"] for row in rows],
                                    "format_counts": dict(Counter(row["format"] for row in rows)), "features": stats})
        self.run.artifact(receipt)
        return out

    def train(self, arm, selected, variant="full", *, mixed=False):
        paths = []
        kind = "mixed" if mixed else "classical"
        for start in range(0, len(selected), self.width):
            paths.append(self.pack(arm, f"WP15-{kind}-{start:06}", selected[start:start + self.width], variant,
                                   reuse=None if mixed else ("POP-TRAIN", start)))
        return paths
