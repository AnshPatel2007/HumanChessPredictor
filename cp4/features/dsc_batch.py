"""Run local DSC with full causal board histories and explicit model inputs."""

import math
from pathlib import Path
from time import perf_counter

import numpy as np

from cp4.common.hashing import sha256_file
from cp4.common.seed import set_all
from .positions import replay


MODEL = "dsc-150m"
LOCAL_WEIGHT = Path.home() / ".cache/chessds-dsc/dsc-150m/dsc-150m-v1.safetensors"
FLOOR = 1e-8


def model_files():
    return (LOCAL_WEIGHT, LOCAL_WEIGHT.with_suffix(".json"))


def model_digest():
    return {path.name: sha256_file(path) for path in model_files()}


def dsc_inputs(records):
    from chessds_dsc import PositionInput

    batch, legal_sets = [], []
    for row in records:
        white, black = row["white_elo"], row["black_elo"]
        if not all(elo is not None and math.isfinite(elo) and elo > 0 for elo in (white, black)):
            raise ValueError(f"Missing FIDE Elo for {row['pos_id']}")
        board = replay(row["history"])
        legal_sets.append({move.uci() for move in board.legal_moves})
        batch.append(PositionInput(board, white_elo=white, black_elo=black, time_control=row["format"],
                                   rating_system="fide", venue="otb", use_history=None))
    return batch, legal_sets


def legal_logp(moves, legal):
    if set(moves) != legal:
        raise ValueError("DSC policy legal set does not match replayed position")
    ordered = sorted(moves)
    probs = np.asarray([moves[move] for move in ordered], dtype=np.float64)
    if not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError("DSC policy probabilities must be finite and nonnegative")
    probs = np.maximum(probs, FLOOR)
    return ordered, np.around(np.log(probs / probs.sum()), decimals=5).astype(np.float32).tolist()


class DscBatch:
    def __init__(self, device="cuda"):
        import torch
        from chessds_dsc import DSC

        set_all(20261202)
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.dsc = DSC.load(MODEL, cache_dir=LOCAL_WEIGHT.parent.parent, device=device, local_files_only=True)
        self.device = self.dsc.device.type

    def predict(self, records, precision):
        import torch

        dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
        if dtype is not None and self.device != "cuda":
            raise ValueError("Reduced precision feature extraction requires CUDA")
        start = perf_counter()
        batch, legal_sets = dsc_inputs(records)
        with torch.autocast(self.device, dtype=dtype, enabled=dtype is not None):
            predictions = self.dsc.predict_batch(batch)
        output = []
        for row, legal, prediction in zip(records, legal_sets, predictions, strict=True):
            moves, logp = legal_logp(prediction.moves, legal)
            wdl = prediction.wdl
            values = [float(wdl.win), float(wdl.draw), float(wdl.loss)]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Nonfinite DSC WDL at {row['pos_id']}")
            output.append(dict(pos_id=row["pos_id"], moves=moves, logp=logp, wdl=values))
        return output, perf_counter() - start
