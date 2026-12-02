import numpy as np
import pytest

from cp4.models.calibrate import calibrated_probs, expand_legal_logits, fit_temperature, ranked_legal_moves


def test_expanding_other_before_temperature_preserves_full_legal_argmax():
    prior = np.log([.42, .406, .174])
    other = np.log(.58)
    wrong_bucket = calibrated_probs([prior[0], other], .5)
    wrong_policy = [wrong_bucket[0], wrong_bucket[1] * .7, wrong_bucket[1] * .3]
    assert np.argmax(wrong_policy) == 1

    logits = expand_legal_logits(prior, [0], [prior[0]], other)
    np.testing.assert_allclose(calibrated_probs(logits, 1), np.exp(prior), atol=1e-14)
    for temperature in [.5, .8, 1., 1.8, 3.]:
        calibrated = calibrated_probs(logits, temperature)
        assert calibrated.argmax() == 0
        np.testing.assert_array_equal(np.argsort(-calibrated), [0, 1, 2])
        assert calibrated.sum() == pytest.approx(1)


def test_other_can_supply_the_final_top_move_and_ties_keep_the_original_order():
    prior = np.log([.3, .3, .4])
    logit = expand_legal_logits(prior, [0], [-3], np.log(.7))
    assert all(calibrated_probs(logit, t).argmax() == 2 for t in (.5, 1., 3.))
    assert ranked_legal_moves([0., 0., 0.], prior, ['d2d4', 'c2c4', 'e2e4']).tolist() == [2, 1, 0]


def test_temperature_fit_preserves_the_winner_with_and_without_other():
    prior = np.log([.6, .25, .15])
    all_candidates = expand_legal_logits(prior, [0, 1, 2], prior, None)
    tail = expand_legal_logits(prior, [0, 1], prior[:2], prior[2])
    forced = expand_legal_logits([0], [0], [0], None)
    temperature = fit_temperature([all_candidates, tail, forced], [1, 1, 0])
    assert .5 <= temperature <= 3.
    for scores in (all_candidates, tail, forced):
        assert calibrated_probs(scores, temperature).argmax() == np.argmax(scores)
    np.testing.assert_array_equal(calibrated_probs(forced, temperature), [1.])
