import math

import pytest

from app.metrics import (
    dcg_at_k,
    ndcg_at_k,
    ndcg_for_ranking,
    recall_at_k,
    reciprocal_rank,
    two_proportion_ztest,
)


def test_dcg_hand_computed():
    # gains [1, 0, 1]: 1/log2(2) + 0 + 1/log2(4) = 1 + 0.5
    assert dcg_at_k([1, 0, 1], k=3) == pytest.approx(1.5)


def test_ndcg_hand_computed():
    # DCG [1,0,1] = 1.5; ideal [1,1,0] = 1 + 1/log2(3) = 1.63093
    expected = 1.5 / (1 + 1 / math.log2(3))
    assert ndcg_at_k([1, 0, 1], k=3) == pytest.approx(expected)
    assert ndcg_at_k([1, 0, 1], k=3) == pytest.approx(0.9197, abs=1e-4)


def test_ndcg_perfect_and_empty():
    assert ndcg_at_k([1, 1, 0], k=3) == pytest.approx(1.0)
    assert ndcg_at_k([0, 0, 0], k=3) == 0.0
    assert ndcg_for_ranking(["a", "b"], {"a", "b"}, k=2) == pytest.approx(1.0)
    assert ndcg_for_ranking(["x", "y"], {"a"}, k=2) == 0.0


def test_mrr_and_recall_hand_computed():
    assert reciprocal_rank(["a", "b", "c"], {"c"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["a", "b"], {"z"}) == 0.0
    assert recall_at_k(["a", "b", "c"], {"b", "d"}, k=2) == pytest.approx(0.5)
    assert recall_at_k(["a", "b", "c"], {"b", "d"}, k=3) == pytest.approx(0.5)
    assert recall_at_k(["a"], set(), k=1) == 0.0


def test_ab_test_detects_large_lift():
    result = two_proportion_ztest(1000, 10_000, 1500, 10_000)
    assert result.control_rate == pytest.approx(0.10)
    assert result.treatment_rate == pytest.approx(0.15)
    assert result.relative_lift == pytest.approx(0.50)
    assert result.p_value < 0.001
    assert result.ci_low > 0  # CI for the difference excludes zero


def test_ab_test_no_lift_not_significant():
    result = two_proportion_ztest(1000, 10_000, 1010, 10_000)
    assert result.p_value > 0.05
    assert result.ci_low < 0 < result.ci_high


def test_ab_test_rejects_invalid_counts():
    with pytest.raises(ValueError):
        two_proportion_ztest(11, 10, 5, 10)
    with pytest.raises(ValueError):
        two_proportion_ztest(0, 0, 5, 10)
