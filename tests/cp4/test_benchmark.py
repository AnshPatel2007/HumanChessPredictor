import math

from cp4.bench.dsc_bench import agreement
from cp4.bench.sf_bench import Recipe, candidates
from cp4.bench.workload import project


def test_candidates_use_only_policy_and_engine_support():
    policy = {f'm{i:02}': 0.001 for i in range(25)}
    policy['m22'] = .9
    shallow = [{'move': 'm23'}]
    root = [{'move': 'm24'}]
    assert candidates(policy, shallow, root, Recipe(dsc_topk=1)) == ['m22', 'm23', 'm24']
    smaller = {move: policy[move] for move in ('m18', 'm22', 'm24')}
    assert candidates(smaller, shallow, root, Recipe(dsc_topk=1)) == ['m18', 'm22', 'm24']


def test_precision_agreement_uses_the_reference_top_twelve():
    result = agreement([{'a': .55, 'b': .45}], [{'a': .6, 'b': .4}])
    assert result['top1_agreement'] == 1
    expected = (abs(math.log(.55/.6)) + abs(math.log(.45/.4)))/2
    assert math.isclose(result['mean_abs_logp_delta_top12'], expected)


def test_s1_projection_includes_validation_and_targets():
    result = project({'mean_nodes': 600_000}, {'nodes_per_s': 3_000_000},
                     {'theta': .1, 'nodes_per_s': 2_500_000}, 200,
                     {'POP-VAL': 10_000, 'TGT-DEV-C': 5176}, train_count=20_000)
    assert result['S1 total']['positions'] == 35_176
    assert math.isclose(result['S1 total']['engine_h'], 35_176 * 600_000 / 2_500_000 / 3600)
    assert result['S1 total']['serial_h'] > result['POP-TRAIN 20,000']['serial_h']
