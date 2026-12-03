"""Commit Parquet checkpoints and verify both their contents and input identity."""

import json

import pyarrow as pa
import pyarrow.parquet as pq

from cp4.common.hashing import sha256_file
from cp4.common.io import atomic_write_json, atomic_write_parquet


def write_rows(path, rows, schema, inputs):
    atomic_write_parquet(path, pa.Table.from_pylist(rows, schema=schema), compression="zstd")
    commit = {"input": inputs, "sha256": sha256_file(path), "rows": len(rows)}
    atomic_write_json(path.with_suffix(".done"), commit)
    return commit


def verified(path, inputs):
    marker = path.with_suffix(".done")
    if not marker.exists():
        return None
    commit = json.loads(marker.read_text(encoding="utf-8"))
    if commit["input"] != inputs or not path.exists() or commit["sha256"] != sha256_file(path):
        raise ValueError(f"Checkpoint hash or inputs changed at {path}")
    return commit


def read_rows(path, inputs):
    if not verified(path, inputs):
        raise FileNotFoundError(f"No completed checkpoint for {path}")
    return pq.read_table(path).to_pylist()


LINE = pa.struct([("move", pa.string()), ("cp", pa.int16()), ("mate", pa.int16()), ("w", pa.int16()),
                  ("d", pa.int16()), ("l", pa.int16()), ("es", pa.float32()), ("depth", pa.int16()),
                  ("seldepth", pa.int16()), ("nodes", pa.int64()), ("pv", pa.list_(pa.string()))])
POLICY_SCHEMA = pa.schema([("pos_id", pa.string()), ("moves", pa.list_(pa.string())),
                           ("logp", pa.list_(pa.float32())), ("wdl", pa.list_(pa.float32(), 3))])
ENGINE_SCHEMA = pa.schema([("pos_id", pa.string()), ("cand_moves", pa.list_(pa.string())),
                           ("shallow", pa.list_(LINE)), ("root", pa.list_(LINE)), ("cand", pa.list_(LINE)),
                           ("residual", pa.list_(LINE)), ("failed", pa.bool_()), ("error", pa.string()),
                           ("nodes", pa.int64())])
RAW_SCHEMA = pa.schema(list(POLICY_SCHEMA) + list(ENGINE_SCHEMA)[1:])
