"""Item-item collaborative filtering with a cold-start fallback.

Personalized scores come from cosine similarity between items in the
user-item interaction matrix. Users with no history (cold start) fall back
to popularity, optionally blended with a known category affinity.
"""

from __future__ import annotations

import numpy as np

from .data import Dataset, Product


class ItemItemRecommender:
    def __init__(self, dataset: Dataset, interactions: dict[str, dict[str, float]]):
        self.products = dataset.products
        self.product_ids = [p.product_id for p in self.products]
        self.index = {pid: i for i, pid in enumerate(self.product_ids)}
        self.interactions = interactions
        self.preferences = dataset.user_preferences

        user_ids = sorted(interactions)
        matrix = np.zeros((len(user_ids), len(self.products)))
        for row, user_id in enumerate(user_ids):
            for pid, weight in interactions[user_id].items():
                matrix[row, self.index[pid]] = weight
        self._user_row = {uid: i for i, uid in enumerate(user_ids)}
        self._matrix = matrix

        # Item-item cosine similarity.
        norms = np.linalg.norm(matrix, axis=0)
        norms[norms == 0] = 1.0
        normalized = matrix / norms
        similarity = normalized.T @ normalized
        np.fill_diagonal(similarity, 0.0)  # an item does not recommend itself
        self._similarity = similarity

        # Popularity fallback: interaction mass + synthetic popularity prior.
        popularity = matrix.sum(axis=0)
        prior = np.array([p.popularity for p in self.products])
        self._popularity = popularity / (popularity.max() or 1.0) * 0.7 + prior * 0.3

    def _cold_start_scores(self, category: str | None) -> np.ndarray:
        scores = self._popularity.copy()
        if category:
            for i, product in enumerate(self.products):
                if product.category == category:
                    scores[i] += 1.0  # content/category affinity dominates
        return scores

    def recommend(
        self, user_id: str, k: int = 10, category: str | None = None
    ) -> tuple[list[tuple[Product, float]], str]:
        """Return (ranked products with scores, strategy used)."""
        history = self.interactions.get(user_id) or {}
        if history:
            row = self._matrix[self._user_row[user_id]]
            scores = self._similarity @ row
            # Small popularity tie-breaker so zero-similarity items still rank.
            scores = scores + 0.01 * self._popularity
            for pid in history:
                scores[self.index[pid]] = -np.inf  # never recommend seen items
            strategy = "item-item-cf"
        else:
            # Cold start: popularity, with explicit or known category affinity.
            affinity = category
            if affinity is None and user_id in self.preferences:
                affinity = self.preferences[user_id][0]
            scores = self._cold_start_scores(affinity)
            strategy = "cold-start-popularity" if affinity is None else "cold-start-category"

        top = np.argsort(-scores)[:k]
        return [(self.products[i], float(scores[i])) for i in top], strategy
