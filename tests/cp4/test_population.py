import numpy as np
import pytest
import torch

from cp4.common.guard import HeavyWindowClosed
from cp4.eval.bootstrap import paired_mean_delta
from cp4.eval.compare import cluster_key, cluster_unit
from cp4.eval.metrics import fit_padded_temperature, per_position, ranked, summarize
from cp4.eval.s1 import gate
from cp4.features.schema import CONTEXT_NAMES, MOVE_NAMES, OTHER
from cp4.models.base import legal_logits, make_model
from cp4.train import loop


def fixture_batch():
    prior = torch.log(torch.tensor([[.42, .406, .174], [.1, .8, .1], [.48, .52, 0.]]))
    n, k = 3, 2
    return {"X": torch.zeros(n, k, len(MOVE_NAMES)), "U": torch.zeros(n, len(OTHER)), "Cx": torch.zeros(n, len(CONTEXT_NAMES)),
            "raw_cx": torch.zeros(n, len(CONTEXT_NAMES)), "mask": torch.tensor([[True, False], [True, False], [True, True]]),
            "legal_logp": prior, "legal_cand": torch.tensor([[0, 2, 2], [2, 0, 2], [0, 1, -1]]),
            "other_logmass": torch.log(torch.tensor([.58, .2, 0.])),
            "dsc_logp": torch.log(torch.tensor([[.42, 0], [.8, 0], [.48, .52]])),
            "y": torch.tensor([2, 0, 0]), "y_legal": torch.tensor([1, 1, 0]), "w": torch.ones(n)}


@pytest.mark.parametrize("family", ["linear", "mlp", "settf"])
def test_models_zero_init_and_full_legal_ranking(family):
    torch.set_num_threads(1)
    batch = fixture_batch()
    model = make_model(family).eval()
    with torch.no_grad():
        result = legal_logits(batch, model(batch)).numpy()
    prior = batch["legal_logp"].numpy()
    assert np.allclose(np.exp(result), np.exp(prior), atol=1e-7)
    assert np.allclose(np.exp(result).sum(1), 1, atol=1e-7)
    temperature = fit_padded_temperature(result, [1, 1, 0])
    assert np.array_equal(ranked(result, prior), ranked(result / temperature, prior))
    assert np.array_equal(ranked(result, prior)[:, 0], [0, 1, 1])


def test_manual_metrics_and_paired_fixture():
    prior = np.log([[.6, .3, .1], [.8, .15, .05]])
    values = summarize(per_position(prior, prior, np.array([0, 2]), 1))
    assert values["top1"] == .5 and values["top3"] == 1
    assert values["mrr"] == pytest.approx((1 + 1 / 3) / 2)
    assert values["log_loss"] == pytest.approx(-(np.log(.6) + np.log(.05)) / 2)
    assert values["ece"] == pytest.approx((.4 + .8) / 2)
    groups = np.repeat(np.arange(50), 2)
    pairs = np.array([.1, .3] * 50)
    ci = paired_mean_delta(pairs, groups, resamples=500)
    assert ci["ci95"] == pytest.approx([.2, .2])


def test_approved_cluster_units_and_per_position_temperature():
    event = {"event_key": "round-robin", "game_id": "board-13"}
    assert cluster_key({**event, "split": "POP-VAL"}) == "round-robin"
    for split in ("TGT-VAL", "WCC-RETRO"):
        assert cluster_unit(split) == "game"
        assert cluster_key({**event, "split": split}) == "board-13"
    prior = np.log([[.42, .406, .174], [.15, .4, .45]])
    hot_cold = np.array([[.5], [3]])
    assert np.array_equal(ranked(prior / hot_cold, prior), ranked(prior, prior))


def test_g1_requires_transfer_and_calibration():
    population = {"delta": .018, "ci95": [.009, .026]}
    target = {"delta": .012, "ci95": [-.002, .025]}
    assert gate(population, target, .003, .019) == "PASS"
    assert gate(population, {**target, "delta": .009}, .003, .019) == "WEAK"
    assert gate(population, target, .006, .019) == "WEAK"
    assert gate({**population, "delta": .004}, target, .003, .019) == "FAIL"


class Dataset:
    def __init__(self, tmp_path):
        self.directory = tmp_path
        self.digest = "test"
        self.full = fixture_batch()
        self.arrays = {key: self.full[key].numpy() for key in ("legal_logp", "y_legal")}

    def __len__(self):
        return 3

    def batches(self, count, order=None):
        if order is None:
            order = np.arange(3)
        for start in range(0, len(order), count):
            indices = order[start:start + count]
            yield {key: value[indices] for key, value in self.full.items()}


class Window:
    def __init__(self, stop=False):
        self.stop = stop
        self.epochs = 0

    def check(self, reserve=0):
        if reserve == 25:
            self.epochs += 1
            if self.stop and self.epochs == 2:
                raise HeavyWindowClosed("fixture pause")


class Silent:
    def log(self, *_):
        pass

    def write(self, **_):
        pass

    def artifact(self, *_):
        pass


def test_optimizer_and_rng_resume_match_uninterrupted_curve(tmp_path, monkeypatch):
    dataset = Dataset(tmp_path)
    config = tmp_path / "norm.json"
    config.write_text("{}", encoding="utf-8")
    setup = loop.Settings("mlp", 0, batch_size=2, max_epochs=4, warmup_steps=2)
    silent = Silent()
    monkeypatch.setattr(loop, "MODELS", tmp_path / "uninterrupted")
    _, direct = loop.fit(dataset, dataset, config, setup, "cpu", Window(), silent, silent)
    monkeypatch.setattr(loop, "MODELS", tmp_path / "resumed")
    with pytest.raises(HeavyWindowClosed):
        loop.fit(dataset, dataset, config, setup, "cpu", Window(True), silent, silent)
    _, resumed = loop.fit(dataset, dataset, config, setup, "cpu", Window(), silent, silent)
    assert resumed["history"] == direct["history"]
