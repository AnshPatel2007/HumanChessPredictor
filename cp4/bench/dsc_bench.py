import math
from pathlib import Path
from time import perf_counter

import numpy as np

from cp4.common.seed import set_all
from .sample import replay


DSC_PATH = Path.home() / ".cache/chessds-dsc/dsc-150m/dsc-150m-v1.safetensors"
SEED = 20261202
PRECISIONS = ("fp32", "bf16", "fp16")


def load_dsc(run):
    import torch
    from chessds_dsc import DSC

    set_all(SEED)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if not torch.cuda.is_available():
        raise RuntimeError("B0 DSC benchmarking requires CUDA")
    for path in (DSC_PATH, DSC_PATH.with_suffix(".json")):
        run.artifact(path, input=True)
    return DSC.load("dsc-150m", cache_dir=DSC_PATH.parent.parent, device="cuda", local_files_only=True)


def _inputs(records):
    from chessds_dsc import PositionInput

    return [PositionInput(replay(row["history"]), white_elo=row["white_elo"], black_elo=row["black_elo"],
                          rating_system="fide", time_control=row["format"], venue="otb", use_history=None)
            for row in records]


def infer(dsc, records, batch_size, precision):
    import torch

    dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    predictions = []
    gpu_seconds, encoding_seconds, input_seconds = 0.0, 0.0, 0.0
    encode = dsc._encode
    before = torch.cuda.Event(enable_timing=True)
    after = torch.cuda.Event(enable_timing=True)

    def timed_encode(item):
        nonlocal encoding_seconds
        start = perf_counter()
        data = encode(item)
        encoding_seconds += perf_counter() - start
        return data

    # Warm the kernels outside the timed interval with the same precision.
    with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        dsc.predict_batch(_inputs(records[:min(batch_size, len(records))]))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    dsc._encode = timed_encode
    pre = dsc.model.register_forward_pre_hook(lambda *_: before.record())
    post = dsc.model.register_forward_hook(lambda *_: after.record())
    started = perf_counter()
    try:
        for start in range(0, len(records), batch_size):
            prepare = perf_counter()
            batch = _inputs(records[start:start + batch_size])
            input_seconds += perf_counter() - prepare
            with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                predictions.extend(p.moves for p in dsc.predict_batch(batch))
            after.synchronize()
            gpu_seconds += before.elapsed_time(after) / 1000
    finally:
        dsc._encode = encode
        pre.remove()
        post.remove()
    elapsed = perf_counter() - started
    return predictions, {"seconds": elapsed, "gpu_seconds": gpu_seconds,
                         "cpu_preprocess_seconds": encoding_seconds + input_seconds,
                         "end_to_end_pos_per_s": len(records) / elapsed,
                         "gpu_pos_per_s": len(records) / gpu_seconds,
                         "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
                         "peak_torch_reserved_bytes": torch.cuda.max_memory_reserved()}


def agreement(policies, reference):
    top_agrees, error, n = 0, 0.0, 0
    for p, ref in zip(policies, reference, strict=True):
        if set(p) != set(ref):
            raise ValueError("DSC policy legal sets differ across precision")
        if not all(math.isfinite(value) and value >= 0 for value in p.values()):
            raise ValueError("DSC returned a nonfinite or negative probability")
        ordered = sorted(ref, key=lambda move: (-ref[move], move))
        top_agrees += min(p, key=lambda move: (-p[move], move)) == ordered[0]
        for move in ordered[:12]:
            error += abs(np.log(max(p[move], 1e-30)) - np.log(max(ref[move], 1e-30)))
            n += 1
    return {"top1_agreement": float(top_agrees / len(reference)), "mean_abs_logp_delta_top12": float(error / n)}
