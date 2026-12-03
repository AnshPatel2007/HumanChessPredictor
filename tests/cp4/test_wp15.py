import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pytest
import torch

from cp4.common.guard import HeavyWindowClosed
from cp4.eval.bootstrap import paired_mean_delta
from cp4.train import loop
from cp4.train.scaling import choose_growth
from cp4.train.scaling_data import KEYS, PackSet
from cp4.wp15 import growth_pass
from scripts import v4_scale_population as launcher
from test_population import Dataset, Silent, Window


def test_paired_seed_hit_totals_cancel_exactly_within_cluster():
    result = paired_mean_delta([1, -3, 1, 1], [1, 1, 1, 1], trials=3)
    assert result["delta"] == 0
    assert result["ci95"] == [0, 0]
    with pytest.raises(ValueError, match="Paired hit totals"):
        paired_mean_delta([np.iinfo(np.int64).min], [1], trials=3)


def test_growth_gate_uses_matched_measured_gain_or_projection():
    bounds = {"minimum_doubling_gain": .002, "minimum_projected_gain": .003}
    fast = choose_growth(50_000, 100_000, {12_500: .60, 25_000: .64, 50_000: .66})
    flat = choose_growth(50_000, 100_000, {12_500: .66, 25_000: .66, 50_000: .66})
    assert fast["doubling_gain"] == pytest.approx(.02)
    assert fast["projected_gain"] == pytest.approx(.01, abs=1e-5)
    assert growth_pass({"settf": fast}, bounds)
    assert not growth_pass({"settf": flat}, bounds)
    assert growth_pass({"mlp": {"doubling_gain": .001, "projected_gain": .003}}, bounds)


def test_pack_batch_preserves_position_order_and_pads_legal_moves():
    packs = PackSet.__new__(PackSet)
    first = {key: np.array([10, 11]) for key in KEYS}
    second = {key: np.array([12]) for key in KEYS}
    first["legal_logp"] = np.array([[-.1], [-.2]])
    second["legal_logp"] = np.array([[-.3, -1.4]])
    first["legal_cand"] = np.array([[1], [0]])
    second["legal_cand"] = np.array([[0, 1]])
    packs.packs = (first, second)
    packs.starts = np.array([0, 2])
    packs.ends = np.array([2, 3])
    batch = packs.gather(np.array([2, 0, 1]))
    np.testing.assert_array_equal(batch["y"], [12, 10, 11])
    np.testing.assert_array_equal(batch["legal_cand"], [[0, 1], [1, -1], [0, -1]])
    np.testing.assert_array_equal(batch["legal_logp"], [[-.3, -1.4], [-.1, -np.inf], [-.2, -np.inf]])


def test_blackout_holds_through_midnight_until_verified(monkeypatch):
    day = {"date": "2026-12-03", "round": 8}
    schedule = {"stop_jobs_by": "07:15", "game_days": [day]}
    state = {"complete": False}
    monkeypatch.setattr(launcher.guard, "_inputs", lambda now: (schedule, now, state))
    monkeypatch.setattr(launcher.guard, "_finished", lambda _, state: state["complete"])
    tz = ZoneInfo("America/Chicago")
    assert launcher.unfinished_game(datetime(2026, 12, 3, 7, 14, tzinfo=tz)) is None
    assert launcher.unfinished_game(datetime(2026, 12, 3, 7, 15, tzinfo=tz)) == day
    assert launcher.unfinished_game(datetime(2026, 12, 4, 0, 1, tzinfo=tz)) == day
    state["complete"] = True
    assert launcher.unfinished_game(datetime(2026, 12, 4, 0, 1, tzinfo=tz)) is None


def test_first_extraction_estimate_includes_open_validation_and_reproducibility():
    config = {"positions_per_second": {"deep": 1}, "open_validation_positions": {"POP-VAL": 10_000, "TGT-VAL": 2_000}}
    assert launcher.estimate_features(config, 50_000, 0) == {"deep": 17.78}
    assert launcher.estimate_features(config, 100_000, 50_000) == {"deep": 13.89}


@pytest.mark.skipif(os.environ.get("CP4_WP15_VERIFY_CUDA") != "1", reason="Runs inside a verified off-hours window")
def test_strict_set_cuda_resume_matches_uninterrupted_run(tmp_path, monkeypatch):
    assert torch.cuda.is_available()
    torch.backends.mha.set_fastpath_enabled(False)
    data = Dataset(tmp_path)
    data.full = {key: value.to("cuda") for key, value in data.full.items()}
    norm = tmp_path / "norm.json"
    norm.write_text("{}", encoding="utf-8")
    settings = loop.Settings("settf", 0, batch_size=2, max_epochs=4, warmup_steps=2, strict=True)
    silent = Silent()
    monkeypatch.setattr(loop, "MODELS", tmp_path / "direct")
    direct, expected = loop.fit(data, data, norm, settings, "cuda", Window(), silent, silent)
    monkeypatch.setattr(loop, "MODELS", tmp_path / "resumed")
    with pytest.raises(HeavyWindowClosed):
        loop.fit(data, data, norm, settings, "cuda", Window(True), silent, silent)
    resumed, actual = loop.fit(data, data, norm, settings, "cuda", Window(), silent, silent)
    assert expected["history"] == actual["history"]
    direct_model, direct_temp = loop.load_model(direct, "cuda")
    resumed_model, resumed_temp = loop.load_model(resumed, "cuda")
    assert direct_temp == resumed_temp
    for key, tensor in direct_model.state_dict().items():
        assert torch.equal(tensor, resumed_model.state_dict()[key])
