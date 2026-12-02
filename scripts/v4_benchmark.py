"""Measure B0 engine, GPU, storage and live feasibility in resumable sections."""

import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path

from v4_run_record import RunRecord, utc_stamp

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cp4.common import guard
from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.io import atomic_path, atomic_write_json, atomic_write_parquet, atomic_write_text
from cp4.common.paths import CONFIGS, DATA, display_path
from cp4.bench import dsc_bench, latency, sf_bench, workload
from cp4.bench.monitor import gpu_snapshot
from cp4.bench.sample import BENCH, SAMPLE, load_sample, make_sample


SCALING_WORKERS = [1, 2, 4, 6, 8, 10, 12, 14, 16]
LATENCY_WORKERS = [1, 2, 4, 6]
BATCHES = [32, 64, 128, 256, 512]
RESULTS = BENCH / "B0_results"
CANDIDATE_FIELDS = ("root_nodes", "root_multipv", "candidate_nodes", "dsc_topk", "k_max")


def _settings(*parameters):
    return sha256_obj({"sample": sha256_file(SAMPLE), "parameters": list(parameters),
                       "benchmark_code": sha256_file(Path(__file__)),
                       "engine_code": sha256_file(Path(sf_bench.__file__)),
                       "dsc_code": sha256_file(Path(dsc_bench.__file__))})


def _existing(path, key):
    if not path.is_file():
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["key"] == key and saved["result_sha256"] == sha256_obj(saved["result"]):
            return saved["result"]
    except (KeyError, TypeError, ValueError):
        return None


def _write(path, key, result, run=None):
    atomic_write_json(path, {"key": key, "result_sha256": sha256_obj(result), "result": result})
    if run is not None:
        run.artifact(path)


def _section(name, params, run, resume, evaluate):
    path = RESULTS / f"{name}.json"
    key = _settings(name, *params)
    if resume and (previous := _existing(path, key)) is not None:
        run.artifact(path, input=True)
        run.log(f"Reusing verified {name}")
        return previous
    result = evaluate()
    _write(path, key, result, run)
    run.log(f"Completed {name}")
    return result


def _read(name, params, run):
    path = RESULTS / f"{name}.json"
    result = _existing(path, _settings(name, *params))
    if result is None:
        raise ValueError(f"Missing verified B0 measurement {name}")
    run.artifact(path, input=True)
    return result


def _policy_rows(run):
    rows = load_sample(run)
    key = _settings("fp32_policy", 64)
    path = RESULTS / f"fp32_policy_{key[:16]}.parquet"
    if path.is_file():
        cached = pq.read_table(path).to_pylist()
        if [r["pos_id"] for r in cached] != [r["pos_id"] for r in rows]:
            raise ValueError("B0 policy cache positions mismatch")
        policies = [dict(zip(r["moves"], r["probabilities"], strict=True)) for r in cached]
        run.artifact(path, input=True)
    else:
        dsc = dsc_bench.load_dsc(run)
        policies, timing = dsc_bench.infer(dsc, rows, 64, "fp32")
        cached = [{"pos_id": r["pos_id"], "moves": list(p), "probabilities": list(p.values())}
                  for r, p in zip(rows, policies, strict=True)]
        atomic_write_parquet(path, pa.Table.from_pylist(cached), compression="zstd")
        run.artifact(path)
        run.log(f"Prepared benchmark priors at {timing['end_to_end_pos_per_s']:.1f} positions/s")
    return [{**r, "policy": p} for r, p in zip(rows, policies, strict=True)]


def scaling(args, run, deadline):
    rows = _policy_rows(run)
    measured = []
    for workers in args.workers or SCALING_WORKERS:
        n = args.positions or 300
        if n == 300 and workers >= 8:
            n = 600
        if len(rows) < n:
            raise ValueError("Scaling measurement exceeds the benchmark sample")
        result = _section(f"sf_scaling_w{workers:02}_{n}", [workers, n], run, args.resume,
                          lambda: sf_bench.throughput(rows[:n], workers, run, deadline=deadline))
        measured.append(result)
        run.log(f"{workers} workers: {result['pos_per_s']:.2f} positions/s, {result['nodes_per_s']:,.0f} nodes/s")
    return measured


def measured_scaling(run):
    n_for = lambda workers: 300 if workers < 8 else 600
    return [_read(f"sf_scaling_w{w:02}_{n_for(w)}", [w, n_for(w)], run) for w in SCALING_WORKERS]


def sustained(args, run, deadline):
    rows = _policy_rows(run)
    workers = args.workers[0] if args.workers else workload.pick_workers(measured_scaling(run))["workers"]
    seconds = int(args.minutes * 60)
    profiles = []
    for trial in (workers, max(1, workers - 2)):
        if profiles and (trial == workers or profiles[0]["theta"] <= 0.15):
            break
        result = _section(f"sf_sustained_w{trial:02}_{seconds}", [trial, seconds], run, args.resume,
                          lambda: sf_bench.throughput(rows, trial, run, seconds=seconds, deadline=deadline, label="sustained"))
        profiles.append(result)
        run.log(f"{trial} sustained workers: {result['pos_per_s']:.2f} positions/s, throttle {result['theta']:.1%}")
    if seconds == 1800:
        _write(RESULTS / "sustained_summary.json", _settings("sustained_summary", seconds), profiles, run)
    return profiles


def budget(args, run, deadline):
    records = _policy_rows(run)
    workers = args.workers[0] if args.workers else _best_sustained(run)["workers"]
    n = args.positions or 500
    if n > len(records):
        raise ValueError("Budget measurement exceeds the benchmark sample")
    n_reference = min(200, n)

    def run_grid():
        key = _settings("grid_rows", n, n_reference)
        prefix = RESULTS / f"grid_rows_{key[:16]}"
        output = []
        with sf_bench.engine_pool(workers, run) as pool:
            for start in range(0, n, workers):
                sf_bench._require_deadline(deadline)
                batch = []
                for i in range(start, min(start + workers, n)):
                    path = prefix / f"{i:05}.json"
                    row_key = sha256_obj([key, records[i]["pos_id"]])
                    existing = _existing(path, row_key) if args.resume else None
                    if existing is None:
                        batch.append((i, path, row_key))
                        output.append(None)
                    else:
                        output.append(existing)
                jobs = [(records[i], i < n_reference) for i, _, _ in batch]
                for (i, path, row_key), (_, result, _, _) in zip(batch, pool.apply(sf_bench.budget_position, jobs), strict=True):
                    _write(path, row_key, result)
                    output[i] = result
                if start // workers % 5 == 0:
                    run.log(f"B0 budget grid: {len(output)}/{n} positions checkpointed")
        return sf_bench.summarize_grid(output)

    return _section(f"sf_budget_{n}", [n, n_reference], run, args.resume, run_grid)


def _best_sustained(run):
    path = RESULTS / "sustained_summary.json"
    profiles = _existing(path, _settings("sustained_summary", 1800))
    if not profiles:
        return workload.pick_workers(measured_scaling(run))
    run.artifact(path, input=True)
    return max(profiles, key=lambda row: row["pos_per_s"])


def _recipe(run):
    grid = _read("sf_budget_500", [500, 200], run)
    row, fidelity_pass = workload.choose_recipe(grid)
    return sf_bench.Recipe(**{name: row[name] for name in CANDIDATE_FIELDS}), row, fidelity_pass


def dsc_precision(args, run, deadline):
    import torch

    n = args.positions or 2000
    records = _policy_rows(run)[:n]
    if len(records) != n:
        raise ValueError("DSC measurement exceeds the benchmark sample")
    reference = [r["policy"] for r in records]
    model = dsc_bench.load_dsc(run)
    variants = []
    for precision in args.precision or dsc_bench.PRECISIONS:
        for batch in args.batch or BATCHES:
            sf_bench._require_deadline(deadline)

            def one():
                before = gpu_snapshot()
                try:
                    policies, timing = dsc_bench.infer(model, records, batch, precision)
                    parity = dsc_bench.agreement(policies, reference)
                except torch.OutOfMemoryError:
                    return {"status": "out_of_memory", "precision": precision, "batch_size": batch, "positions": n}
                except ValueError as error:
                    return {"status": "invalid_policy", "precision": precision, "batch_size": batch,
                            "positions": n, "error": str(error)}
                return {"status": "ok", "precision": precision, "batch_size": batch, "positions": n,
                        **timing, **parity, "gpu_before": before, "gpu_after": gpu_snapshot()}

            result = _section(f"dsc_{precision}_b{batch:03}_{n}", [precision, batch, n], run, args.resume, one)
            torch.cuda.empty_cache()
            variants.append(result)
    return variants


def storage(args, run, deadline):
    n = args.positions or 1000
    rows = _policy_rows(run)
    if len(rows) < n:
        raise ValueError("Storage measurement exceeds the benchmark sample")
    recipe = _recipe(run)[0] if n == 1000 else sf_bench.DEFAULT
    workers = args.workers[0] if args.workers else 4

    def measure():
        raw_path = run.path / "storage_raw.parquet"
        tensor = run.path / "storage_tensors.npz"
        collected = []
        with sf_bench.engine_pool(workers, run) as pool:
            for start in range(0, n, workers * 2):
                sf_bench._require_deadline(deadline)
                for _, rec, _, _ in pool.apply(partial(sf_bench.extract, recipe=recipe, retain=True), rows[start:min(start+workers*2, n)]):
                    collected.append(rec)
        for features, row in zip(collected, rows[:n], strict=True):
            features["dsc_moves"] = list(row["policy"])
            features["dsc_logp"] = [float(np.log(max(move_probability, 1e-8))) for move_probability in row["policy"].values()]
        atomic_write_parquet(raw_path, pa.Table.from_pylist(collected), compression="zstd")
        with atomic_path(tensor) as temporary, temporary.open("wb") as stream:
            np.savez(stream, X=np.zeros((n, 24, 64), dtype=np.float16), mask=np.zeros((n, 24), dtype=np.uint8),
                     dsc_logp=np.zeros((n, 24), dtype=np.float32), other_logmass=np.zeros(n, dtype=np.float32),
                     U=np.zeros((n, 5), dtype=np.float16), context=np.zeros((n, 35), dtype=np.float16),
                     y=np.zeros(n, dtype=np.int16), w=np.zeros(n, dtype=np.float32), player=np.zeros(n, dtype=np.int32))
        run.artifact(raw_path)
        run.artifact(tensor)
        return {"positions": n, "raw_bytes_per_position": raw_path.stat().st_size / n,
                "tensor_layout_bytes_per_position": tensor.stat().st_size / n}

    return _section(f"storage_{n}", [n], run, args.resume, measure)


def live(args, run, deadline):
    n = args.positions or 200
    rows = load_sample(run, n)
    dsc = dsc_bench.load_dsc(run)
    recipe = _recipe(run)[0] if n == 200 else sf_bench.DEFAULT
    for workers in args.workers or LATENCY_WORKERS:
        _section(f"live_w{workers:02}_{n}_{int(args.with_v3_load)}", [workers, n, args.with_v3_load], run, args.resume,
                 lambda: latency.measure(rows, dsc, workers, recipe, run, simulated_v3=args.with_v3_load, deadline=deadline))


def report(run):
    scale = measured_scaling(run)
    sust = _existing(RESULTS / "sustained_summary.json", _settings("sustained_summary", 1800))
    if not sust:
        raise ValueError("A full sustained engine measurement is required")
    run.artifact(RESULTS / "sustained_summary.json", input=True)
    chosen = max(sust, key=lambda row: row["pos_per_s"])
    selected_scaling = next(row for row in scale if row["workers"] == chosen["workers"])
    recipe, definition, qualifies = _recipe(run)
    box = _read("storage_1000", [1000], run)
    points = [_read(f"live_w{w:02}_200_1", [w, 200, True], run) for w in LATENCY_WORKERS]
    live_workers = min((r["workers"] for r in points if r["p95_s"] <= 3), default=None)
    dsc = [_read(f"dsc_{p}_b{b:03}_2000", [p, b, 2000], run) for p in dsc_bench.PRECISIONS for b in BATCHES]
    fp32 = [row for row in dsc if row["status"] == "ok" and row["precision"] == "fp32"
            and row["peak_torch_allocated_bytes"] <= 3 * 2**30]
    stable_dsc = max(fp32, key=lambda row: row["batch_size"])
    evals = workload.evaluation_workloads()
    timings = workload.project(definition, selected_scaling, chosen, stable_dsc["end_to_end_pos_per_s"], evals)
    total_disk = 500_000 * (box["raw_bytes_per_position"] + box["tensor_layout_bytes_per_position"])
    feasible = timings["S1 total"]["serial_h"] <= 9 and evals["POP-VAL"] >= 8_000 and total_disk < 30 * 10**9
    result = {"scaling": scale, "sustained": sust, "chosen_workers": chosen["workers"], "recipe": definition,
              "fidelity_thresholds_met": qualifies, "dsc": dsc, "fp32_provisional_batch": stable_dsc["batch_size"],
              "storage": box, "projected_bytes_500k": total_disk, "live_latency": points, "live_workers": live_workers,
              "workloads": timings, "nine_hour_window_feasible": feasible}
    prefix = DATA / "reports" / f"B0_benchmark_{utc_stamp(run.start)}"
    atomic_write_json(prefix.with_suffix(".json"), result)
    run.artifact(prefix.with_suffix(".json"))
    lines = ["# B0 measured compute feasibility", "", f"Engine workers {chosen['workers']} selected from measured throughput.",
             f"Candidate fidelity thresholds met {qualifies}.", "",
             "| Workers | Positions/s | Nodes/s | Count |", "|---|---:|---:|---:|"]
    for row in scale:
        lines.append(f"| {row['workers']} | {row['pos_per_s']:.2f} | {row['nodes_per_s']:,.0f} | {row['positions']:,} |")
    for row in sust:
        lines.append(f"\nThe {row['workers']}-worker sustained test measured {row['pos_per_s']:.2f} positions/s for "
                     f"{row['seconds'] / 60:.1f} minutes, with throttle {row['theta']:.1%}.")
    lines += ["", f"Chosen search uses {recipe.root_nodes:,} root nodes, MultiPV {recipe.root_multipv}, "
                   f"{recipe.candidate_nodes:,} nodes per candidate and DSC top-{recipe.dsc_topk}.",
              f"Reference best-move agreement {definition['best_match']:.1%}, average absolute expected-score "
              f"difference {definition['mean_abs_es']:.4f}, candidate coverage {definition['coverage']:.1%}.",
              f"Provisional FP32 batch {stable_dsc['batch_size']} measured "
              f"{stable_dsc['end_to_end_pos_per_s']:.1f} positions/s.",
              f"Projected raw and tensor storage at 500,000 positions is {total_disk / 10**9:.2f} GB.", "",
              "| Live workers, simulated v3 load | p50 (s) | p95 (s) | p99 (s) |", "|---|---:|---:|---:|"]
    for row in points:
        lines.append(f"| {row['workers']} | {row['p50_s']:.2f} | {row['p95_s']:.2f} | {row['p99_s']:.2f} |")
    lines += ["",
             "| Workload | Positions | Engine hours | DSC hours | Serial feature hours |", "|---|---:|---:|---:|---:|"]
    for name, metric in timings.items():
        lines.append(f"| {name} | {metric['positions']:,} | {metric['engine_h']:.2f} | {metric['dsc_h']:.2f} | {metric['serial_h']:.2f} |")
    lines += ["", f"The complete S1 feature workload {'fits' if feasible else 'exceeds'} the resource acceptance criteria.",
              "The estimates cover feature extraction. Training is measured separately."]
    atomic_write_text(prefix.with_suffix(".md"), "\n".join(lines) + "\n")
    run.artifact(prefix.with_suffix(".md"))
    if not feasible:
        raise ValueError("B0 full-workload feasibility unresolved. Measure the reduction ladder before freezing budgets.")
    engine_settings = {"stockfish_path": display_path(sf_bench.locate(None)), "threads": 1, "hash_mb": 64, "uci_show_wdl": True,
                       "shallow": {"depth": 6, "multipv": 5}, "root": {"nodes": recipe.root_nodes, "multipv": recipe.root_multipv},
                       "candidate": {"nodes": recipe.candidate_nodes}, "residual_pass": {"enabled": False, "nodes": 200_000},
                       "candidate_set": {"dsc_topk": recipe.dsc_topk, "sf_shallow": 5, "sf_root": recipe.root_multipv,
                                         "dsc_min_p": 0.01, "k_max": recipe.k_max}, "task_timeout_s": 120}
    for file, config in (("engine_budget.json", engine_settings),
                         ("dsc.json", {"model": "dsc-150m", "batch_size": stable_dsc["batch_size"], "precision": "fp32",
                                       "status": "provisional_pending_E2", "history": "auto"})):
        path = CONFIGS / file
        atomic_write_json(path, config)
        run.artifact(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("make-sample", "sf-scaling", "sf-sustained", "sf-budget", "dsc", "storage", "live-latency", "report", "full"))
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--workers", type=lambda v: [int(n) for n in v.split(",")])
    parser.add_argument("--positions", type=int)
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--batch", type=lambda v: [int(n) for n in v.split(",")])
    parser.add_argument("--precision", type=lambda v: v.split(","))
    parser.add_argument("--with-v3-load", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--override-window")
    args = parser.parse_args()
    if args.n <= 0 or (args.positions is not None and args.positions <= 0) or args.minutes < 1 / 60:
        parser.error("position counts and duration must be positive")
    if any(w < 1 or w > 16 for w in args.workers or []) or any(b <= 0 for b in args.batch or []):
        parser.error("invalid worker count or batch size")
    if set(args.precision or ()) - set(dsc_bench.PRECISIONS):
        parser.error("precision must be fp32, bf16 or fp16")
    with RunRecord(Path(__file__), vars(args)) as run:
        if args.command == "make-sample":
            make_sample(args.n, args.seed, run)
            return
        if args.command == "report":
            report(run)
            return
        guard.require_heavy_window(override_window=args.override_window)
        deadline = None if args.override_window else guard.stop_deadline()
        if args.command == "full":
            if args.workers or args.positions or args.batch or args.precision or args.minutes != 30 or args.n != 2000:
                parser.error("full uses the planned benchmark dimensions")
            if not SAMPLE.exists():
                make_sample(args.n, args.seed, run)
            scaling(args, run, deadline)
            sustained(args, run, deadline)
            budget(args, run, deadline)
            dsc_precision(args, run, deadline)
            storage(args, run, deadline)
            args.with_v3_load = True
            live(args, run, deadline)
            report(run)
            return
        commands = {"sf-scaling": scaling, "sf-sustained": sustained, "sf-budget": budget,
                    "dsc": dsc_precision, "storage": storage, "live-latency": live}
        commands[args.command](args, run, deadline)


if __name__ == "__main__":
    main()
