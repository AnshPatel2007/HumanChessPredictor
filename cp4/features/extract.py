import json
from functools import lru_cache
from importlib.metadata import version
import subprocess
from time import monotonic

from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.io import atomic_write_json, exclusive_file_lock
from cp4.common.paths import CONFIGS, DATA, ROOT
from . import dsc_batch, engine, sampling
from .runtime import Progress
from .store import POLICY_SCHEMA, RAW_SCHEMA, read_rows, verified, write_rows


SHARD = 1000
CHUNK = 100
FEATURES = DATA / "features"
ENGINE_CONFIG = CONFIGS / "engine_budget.json"
DSC_CONFIG = CONFIGS / "dsc.json"
S1_CONFIG = CONFIGS / "engine_s1.json"
PILOT = sampling.PILOT
PRIOR_POLICY_GROUPS = {"POP-TRAIN": ("pilot_train",), "POP-VAL": ("E1_in_POP-VAL", "E2_POP-VAL"),
                       "POSTWIN-DEV": ("E1_post_POSTWIN-DEV",), "TGT-VAL": ("pilot_transfer", "E2_TGT-VAL")}


def configuration(path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _dsc_identity():
    return {"weights": dsc_batch.model_digest(), "chessds_dsc": version("chessds-dsc"),
            "torch": version("torch"), "python_chess": version("chess"),
            "package_config": sha256_file(ROOT / "cp4/features/dsc_batch.py"),
            "replay": sha256_file(ROOT / "cp4/features/positions.py")}


def policy_spec(precision, batch):
    return {**_dsc_identity(), "precision": precision, "batch_size": batch, "device": "cuda"}


def engine_configuration():
    config, pilot = configuration(ENGINE_CONFIG), configuration(PILOT)
    return ROOT / config["stockfish_path"], {**pilot["engine"], "candidate_settings": pilot["candidate_settings"]}


def feature_spec(policy, path, settings, recipe, mode):
    sources = ["cp4/features/engine.py", "cp4/features/candidates.py", "cp4/features/store.py", "cp4/bench/sf_bench.py"]
    return {"policy": policy, "engine_binary": sha256_file(path) if recipe else None, "settings": settings,
            "recipe": recipe, "mode": mode, "source_sha256": {file: sha256_file(ROOT / file) for file in sources}}


def identities(records):
    fields = ("pos_id", "history", "white_elo", "black_elo", "format")
    return sha256_obj([[row[field] for field in fields] for row in records])


def group_path(spec, group, block=1, *, prefix=""):
    return FEATURES / (prefix + sha256_obj(spec)[:20]) / group / f"block{block}"


def _inputs(spec, batch):
    return {"config_sha256": sha256_obj(spec), "ordered_positions_sha256": identities(batch)}


def _update_status(progress, count, total, snapshots, **fields):
    now = monotonic()
    snapshots.append((now, count))
    if len(snapshots) > 6:
        snapshots.pop(0)
    start, old = snapshots[0]
    rate = (count - old) / (now - start) if count > old and now > start else None
    progress.write(total=total, processed=count, checkpointed=count, positions_per_s=rate,
                   eta_s=(total - count) / rate if rate else None, **fields)


def _prefix_checkpoint(path, inputs):
    marker = path.with_suffix(".done")
    if marker.is_file() and configuration(marker)["input"] == inputs:
        return read_rows(path, inputs)
    return None


def _materialize_shards(records, out, spec, schema, compute, check, progress, run, *, resume, chunk=CHUNK,
                        reuse_groups=()):
    rows = []
    config_path = out / "config.json"
    sources = [out.parent.with_name(group) / out.name for group in reuse_groups]
    if out.parent.name.endswith("_extended"):
        sources.insert(0, out.parent.with_name(out.parent.name.removesuffix("_extended")) / out.name)

    def shared_rows(relative, key):
        for source in sources:
            found = _prefix_checkpoint(source / relative, key)
            if found is not None:
                return found
        return None
    with exclusive_file_lock(out / "write.lock"):
        if config_path.exists():
            if configuration(config_path) != spec:
                raise ValueError(f"Feature configuration collision at {out}")
            if not resume:
                raise FileExistsError(f"Existing feature run at {out}; use --resume")
        else:
            atomic_write_json(config_path, spec)
        snapshots = [(monotonic(), 0)]
        for start in range(0, len(records), SHARD):
            check()
            shard = records[start:start + SHARD]
            index = start // SHARD
            path = out / f"shard_{index:05d}.parquet"
            key = _inputs(spec, shard)
            if verified(path, key):
                rows.extend(read_rows(path, key))
                snapshots = [(monotonic(), len(rows))]
                _update_status(progress, len(rows), len(records), snapshots)
                continue
            shared = shared_rows(path.name, key)
            if shared is not None:
                commit = write_rows(path, shared, schema, key)
                run.artifact(path, digest=commit["sha256"])
                rows.extend(shared)
                snapshots = [(monotonic(), len(rows))]
                _update_status(progress, len(rows), len(records), snapshots)
                run.log(f"{out.parent.name} shard {index}: reused {len(shared):,} verified policy or feature positions")
                continue
            tic = monotonic()
            cached, before = 0, len(rows)
            for substart in range(0, len(shard), chunk):
                check()
                batch = shard[substart:substart + chunk]
                part = out / "parts" / f"{index:05d}_{substart // chunk:02d}.parquet"
                inputs = _inputs(spec, batch)
                if verified(part, inputs):
                    results = read_rows(part, inputs)
                    cached += len(results)
                    snapshots = [(monotonic(), len(rows) + len(results))]
                else:
                    results = shared_rows(part.relative_to(out), inputs)
                    if results is None:
                        results = list(compute(batch, start + substart))
                    else:
                        cached += len(results)
                        snapshots = [(monotonic(), len(rows) + len(results))]
                    if [row["pos_id"] for row in results] != [row["pos_id"] for row in batch]:
                        raise ValueError("Feature batch does not match the frozen position order")
                    write_rows(part, results, schema, inputs)
                rows.extend(results)
                _update_status(progress, len(rows), len(records), snapshots)
            commit = write_rows(path, rows[before:], schema, key)
            run.artifact(path, digest=commit["sha256"])
            elapsed = monotonic() - tic
            run.log(f"{out.parent.name} shard {index}: {len(shard):,} positions, {cached} resumed, "
                    f"{(len(shard) - cached) / elapsed:.2f} newly processed/s")
    return rows


def policies(records, group, spec, model, window, progress, run, *, resume=True, block=1):
    out = group_path(spec, group, block, prefix="dsc_")

    def compute(batch, _offset):
        window.check(20)
        output = []
        for start in range(0, len(batch), spec["batch_size"]):
            rows, _ = model().predict(batch[start:start + spec["batch_size"]], spec["precision"])
            output.extend(rows)
        return output

    return _materialize_shards(records, out, spec, POLICY_SCHEMA, compute, window.check, progress, run,
                               resume=resume, chunk=SHARD, reuse_groups=PRIOR_POLICY_GROUPS.get(group, ()))


def analyze(records, prior, group, spec, settings, pool, window, progress, run, *, resume=True, block=1):
    out = group_path(spec, group, block)

    def compute(batch, offset):
        window.check(140 if spec["recipe"] else 10)
        aligned = prior[offset:offset + len(batch)]
        if spec["recipe"]:
            reports = pool((row, policy, spec["recipe"], spec["mode"], window.deadline)
                           for row, policy in zip(batch, aligned, strict=True))
        else:
            reports = (engine.empty(row, policy, settings) for row, policy in zip(batch, aligned, strict=True))
        return ({**policy, **result} for policy, result in zip(aligned, reports, strict=True))

    return _materialize_shards(records, out, spec, RAW_SCHEMA, compute, window.check, progress, run, resume=resume)


def read_feature_group(out, spec, records):
    rows = []
    for start in range(0, len(records), SHARD):
        path = out / f"shard_{start // SHARD:05d}.parquet"
        rows.extend(read_rows(path, _inputs(spec, records[start:start + SHARD])))
    if [row["pos_id"] for row in rows] != [row["pos_id"] for row in records]:
        raise ValueError(f"Read features do not match the frozen sample in {out}")
    return rows


def accuracy_checks(records, rows):
    n = len(records)
    failed = sum(row["failed"] for row in rows)
    covered = sum(pos["played"] in row["cand_moves"] for pos, row in zip(records, rows, strict=True))
    return {"positions": n, "coverage": covered / n, "failures": failed, "failure_rate": failed / n}


def selected_recipe():
    recipe = configuration(S1_CONFIG)
    committed = subprocess.run(["git", "show", "HEAD:configs/v4/engine_s1.json"], cwd=ROOT,
                               check=False, capture_output=True, text=True, encoding="utf-8")
    report = (ROOT / recipe["pilot_report"]).resolve()
    if (committed.returncode != 0 or json.loads(committed.stdout) != recipe
            or not report.is_relative_to(DATA / "reports") or sha256_file(report) != recipe["pilot_report_sha256"]):
        raise ValueError("S1 engine budget and measured pilot decision must match the committed recipe")
    return recipe["recipe"]


def run_plan(args, window, run):
    samples = sampling.load_samples()
    run.artifact(sampling.SAMPLE_PIN, input=True)
    run.artifact(PILOT, input=True)
    dsc = configuration(DSC_CONFIG)
    policy = policy_spec(args.precision or dsc["precision"], dsc["batch_size"])
    path, settings = engine_configuration()
    if args.plan == "pilot":
        selected = sampling.pilot_indices(samples, extended=args.extended)
        arms = configuration(PILOT)["arms"]
        arms = {name: arms[name] for name in (args.arms or arms.keys())}
        mode = "shared_dsc_only"
    else:
        selected = {name: sampling.s1_indices(samples, name, args.block) for name in ([args.split] if args.split else sampling.S1)}
        arms = {}
        if not args.policies_only:
            run.artifact(S1_CONFIG, input=True)
            arms = {"s1": selected_recipe()}
        mode = "engine_union"
    if args.determinism_check:
        group = args.split or ("pilot_tune" if args.plan == "pilot" else "POP-VAL")
        selected = {group: selected[group][:args.n]}
        if len(selected[group]) != args.n:
            raise ValueError("Determinism check has fewer positions than requested")
    groups = {name: sampling.materialize(rows) for name, rows in selected.items()}
    if any(not rows for rows in groups.values()):
        raise ValueError("A planned feature group has no eligible positions")
    for file in dsc_batch.model_files():
        run.artifact(file, input=True)
    run.artifact(path, input=True)
    model = lru_cache(maxsize=1)(dsc_batch.DscBatch)
    progress = Progress(run, "DSC policy extraction")
    try:
        priors = {}
        suffix = "_extended" if args.extended else ""
        if args.determinism_check:
            suffix = f"_verify_{args.n}"
        for name, rows in groups.items():
            progress.write(force=True, dataset=name, total=len(rows), processed=0, checkpointed=0,
                           positions_per_s=None, eta_s=None)
            priors[name] = policies(rows, name + suffix, policy, model, window, progress, run,
                                    resume=args.resume, block=args.block)
        if args.policies_only:
            result = run.path / "policies_summary.json"
            atomic_write_json(result, {"positions": {name: len(rows) for name, rows in groups.items()},
                                       "policy_sha256": sha256_obj(policy)})
            run.artifact(result)
            progress.write(force=True, state="complete", eta_s=0, positions_per_s=None)
            return
        model.cache_clear()
        import torch

        torch.cuda.empty_cache()
        summary = {}
        with engine.workers(args.workers, path, settings) as pool:
            for arm, recipe in arms.items():
                spec = feature_spec(policy, path, settings, recipe, mode)
                summary[arm] = {"config_sha256": sha256_obj(spec), "groups": {}}
                for name, records in groups.items():
                    group = name + suffix
                    progress.write(force=True, stage=f"Feature extraction · {arm}", dataset=group, total=len(records),
                                   processed=0, checkpointed=0, positions_per_s=None, eta_s=None)
                    rows = analyze(records, priors[name], group, spec, settings, pool, window, progress, run,
                                   resume=args.resume, block=args.block)
                    counts = accuracy_checks(records, rows)
                    directory = group_path(spec, group, args.block)
                    summary[arm]["groups"][name] = {**counts, "directory": str(directory.relative_to(ROOT))}
                    run.log(f"{arm}/{name}: coverage {counts['coverage']:.3%}, failures {counts['failures']}/{len(rows)}")
                    if counts["failure_rate"] >= .001:
                        raise ValueError(f"Feature failure rate exceeds WP-10 tolerance in {arm}/{name}")
                    if args.determinism_check:
                        fresh_policy = policies(records, group + "_second", policy, model, window, progress, run)
                        fresh_rows = analyze(records, fresh_policy, group + "_second", spec, settings, pool, window, progress, run)
                        if sha256_obj(fresh_rows) != sha256_obj(rows):
                            raise ValueError(f"Repeated canonical feature hashes differed for {arm}/{group}")
                        run.log(f"Identical independent canonical feature passes: {len(rows)} positions, {sha256_obj(rows)}")
                    if mode == "engine_union" and name in {"POP-VAL", "TGT-DEV-C"} and counts["coverage"] < .99:
                        raise ValueError(f"S1 candidate coverage below WP-10 threshold in {name}")
        result = run.path / "feature_summary.json"
        atomic_write_json(result, summary)
        run.artifact(result)
        progress.write(force=True, state="complete", eta_s=0, positions_per_s=None)
    except BaseException as exc:
        from cp4.common.guard import HeavyWindowClosed

        progress.write(force=True, state="paused" if isinstance(exc, HeavyWindowClosed) else "failed",
                       error=str(exc), positions_per_s=None, eta_s=None)
        raise
