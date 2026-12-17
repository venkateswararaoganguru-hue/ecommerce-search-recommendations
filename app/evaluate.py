"""Offline evaluation CLI.

Usage:  python -m app.evaluate [--seed 42] [--k 10]

Reports, on seeded synthetic data only:
- recommendation NDCG@k / MRR / Recall@k against held-out user items
- search NDCG@k / MRR / Recall@k on held-out query phrasings
  (relevant = products in the query's intended category)
- a simulated CTR A/B test analysis (two-proportion z-test)
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from .data import generate_dataset, train_test_split
from .metrics import (
    ndcg_for_ranking,
    recall_at_k,
    reciprocal_rank,
    two_proportion_ztest,
)
from .recommender import ItemItemRecommender
from .search import EVAL_QUERIES, SearchRanker


def evaluate(seed: int = 42, k: int = 10) -> dict:
    dataset = generate_dataset(seed=seed)
    train, test = train_test_split(dataset, seed=seed)
    recommender = ItemItemRecommender(dataset, train)

    rec_ndcg, rec_mrr, rec_recall = [], [], []
    for user_id, relevant in test.items():
        ranked = [p.product_id for p, _ in recommender.recommend(user_id, k=k)[0]]
        rec_ndcg.append(ndcg_for_ranking(ranked, relevant, k))
        rec_mrr.append(reciprocal_rank(ranked, relevant))
        rec_recall.append(recall_at_k(ranked, relevant, k))

    ranker = SearchRanker(dataset, seed=seed)
    search_ndcg, search_mrr, search_recall = [], [], []
    for category, queries in EVAL_QUERIES.items():
        relevant = {p.product_id for p in dataset.products if p.category == category}
        for query in queries:
            ranked = [p.product_id for p, _, _ in ranker.search(query, k=k)]
            search_ndcg.append(ndcg_for_ranking(ranked, relevant, k))
            search_mrr.append(reciprocal_rank(ranked, relevant))
            search_recall.append(recall_at_k(ranked, relevant, k))

    # Simulated CTR experiment: control 10.0% vs treatment 11.5% true CTR.
    rng = np.random.default_rng(seed)
    n_per_arm = 20_000
    ab = two_proportion_ztest(
        control_conversions=int(rng.binomial(n_per_arm, 0.100)),
        control_n=n_per_arm,
        treatment_conversions=int(rng.binomial(n_per_arm, 0.115)),
        treatment_n=n_per_arm,
    )

    def mean(values: list[float]) -> float:
        return round(float(np.mean(values)), 4)

    return {
        "data": "synthetic",
        "seed": seed,
        "k": k,
        "catalog_products": len(dataset.products),
        "users": len(dataset.user_ids),
        "recommendations": {
            f"ndcg@{k}": mean(rec_ndcg),
            "mrr": mean(rec_mrr),
            f"recall@{k}": mean(rec_recall),
        },
        "search": {
            f"ndcg@{k}": mean(search_ndcg),
            "mrr": mean(search_mrr),
            f"recall@{k}": mean(search_recall),
            "eval_queries": sum(len(q) for q in EVAL_QUERIES.values()),
        },
        "simulated_ab_test_ctr": ab.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    print(json.dumps(evaluate(seed=args.seed, k=args.k), indent=2))


if __name__ == "__main__":
    main()
