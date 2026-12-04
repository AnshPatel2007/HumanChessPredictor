import pytest

from cp4.common.io import atomic_write_json
from cp4.features import extract
from cp4.features.store import RAW_SCHEMA, write_rows
from scripts.v4_wp15_mixed import deep_prefix


@pytest.fixture()
def deep_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(extract, "SHARD", 6)
    monkeypatch.setattr(extract, "CHUNK", 2)
    group = tmp_path / "block1"
    group.mkdir()
    (group / "parts").mkdir()
    spec = {"recipe": {"root_nodes": 500_000, "candidate_nodes": 200_000}}
    atomic_write_json(group / "config.json", spec)
    records = [
        {"pos_id": f"game:{ply}", "history": [], "white_elo": 2700, "black_elo": 2750, "format": "classical"}
        for ply in range(12)
    ]
    checkpoints = {
        "shard_00000.parquet": (0, 6),
        "parts/00001_00.parquet": (6, 8),
        "parts/00001_01.parquet": (8, 10),
        "parts/00001_02.parquet": (10, 12),
    }
    for relative, (start, end) in checkpoints.items():
        positions = records[start:end]
        write_rows(group / relative, [{"pos_id": row["pos_id"]} for row in positions], RAW_SCHEMA,
                   extract._inputs(spec, positions))
    return group, spec, records


def test_deep_prefix_uses_full_shard_then_verified_parts_and_leaves_tail(deep_cache):
    group, spec, records = deep_cache
    tail = group / "parts/00001_02.parquet"
    # An unrelated incomplete tail cannot participate in this cut.
    tail.write_bytes(b"outside the selected prefix")
    actual = deep_prefix(group, spec, records, 10, lambda: None)
    assert [row["pos_id"] for row in actual] == [row["pos_id"] for row in records[:10]]
    assert tail.read_bytes() == b"outside the selected prefix"
    assert tail.with_suffix(".done").is_file()


def test_deep_prefix_rejects_valid_receipt_with_wrong_position_order(deep_cache):
    group, spec, records = deep_cache
    positions = records[8:10]
    path = group / "parts/00001_01.parquet"
    write_rows(path, [{"pos_id": row["pos_id"]} for row in reversed(positions)], RAW_SCHEMA,
               extract._inputs(spec, positions))
    with pytest.raises(ValueError):
        deep_prefix(group, spec, records, 10, lambda: None)


def test_deep_prefix_rejects_checkpoint_checksum_mismatch(deep_cache):
    group, spec, records = deep_cache
    (group / "parts/00001_01.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        deep_prefix(group, spec, records, 10, lambda: None)
