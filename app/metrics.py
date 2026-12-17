"""Offline ranking metrics and A/B test analysis.

Metric definitions follow the standard IR formulations:
- DCG@k  = sum_{i=1..k} gain_i / log2(i + 1)
- NDCG@k = DCG@k / ideal DCG@k
- MRR    = 1 / rank of the first relevant item (0 if none)
- Recall@k = |relevant in top k| / |relevant|
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def dcg_at_k(gains: list[float], k: int) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(gains: list[float], k: int) -> float:
    """NDCG for a ranked list of relevance gains (binary or graded)."""
    ideal = dcg_at_k(sorted(gains, reverse=True), k)
    if ideal == 0:
        return 0.0
    return dcg_at_k(gains, k) / ideal


def ndcg_for_ranking(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    gains = [1.0 if pid in relevant else 0.0 for pid in ranked_ids]
    # Ideal ranking places every relevant item first.
    ideal_gains = [1.0] * min(len(relevant), k)
    ideal = dcg_at_k(ideal_gains, k)
    if ideal == 0:
        return 0.0
    return dcg_at_k(gains, k) / ideal


def reciprocal_rank(ranked_ids: list[str], relevant: set[str]) -> float:
    for i, pid in enumerate(ranked_ids, start=1):
        if pid in relevant:
            return 1.0 / i
    return 0.0


def recall_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


@dataclass
class ABTestResult:
    control_rate: float
    treatment_rate: float
    absolute_lift: float          # treatment_rate - control_rate
    relative_lift: float          # absolute_lift / control_rate
    z_statistic: float
    p_value: float                # two-sided
    ci_low: float                 # 95% CI for the absolute difference
    ci_high: float

    def to_dict(self) -> dict:
        return {key: round(value, 6) for key, value in self.__dict__.items()}


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def two_proportion_ztest(
    control_conversions: int,
    control_n: int,
    treatment_conversions: int,
    treatment_n: int,
) -> ABTestResult:
    """Two-proportion z-test for CTR-style experiments (e.g. ranking changes)."""
    if control_n <= 0 or treatment_n <= 0:
        raise ValueError("sample sizes must be positive")
    for conversions, n in (
        (control_conversions, control_n),
        (treatment_conversions, treatment_n),
    ):
        if not 0 <= conversions <= n:
            raise ValueError("conversions must be between 0 and n")

    p_c = control_conversions / control_n
    p_t = treatment_conversions / treatment_n
    diff = p_t - p_c

    pooled = (control_conversions + treatment_conversions) / (control_n + treatment_n)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / control_n + 1 / treatment_n))
    z = diff / se_pooled if se_pooled > 0 else 0.0
    p_value = 2.0 * (1.0 - _normal_cdf(abs(z)))

    se_diff = math.sqrt(
        p_c * (1 - p_c) / control_n + p_t * (1 - p_t) / treatment_n
    )
    margin = 1.959964 * se_diff  # 97.5th percentile of the standard normal

    return ABTestResult(
        control_rate=p_c,
        treatment_rate=p_t,
        absolute_lift=diff,
        relative_lift=diff / p_c if p_c > 0 else 0.0,
        z_statistic=z,
        p_value=p_value,
        ci_low=diff - margin,
        ci_high=diff + margin,
    )
