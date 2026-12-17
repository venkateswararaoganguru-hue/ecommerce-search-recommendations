"""Search ranking: BM25 lexical relevance + pointwise learning-to-rank.

A BM25 index (implemented here, no external search engine) produces lexical
relevance. A pointwise gradient-boosting classifier from scikit-learn is
trained on synthetic query-product features (BM25 score, title overlap,
popularity, rating, price, user category affinity) with synthetic click
labels, and its predicted click probability is the final ranking score.
This is a compact stand-in for a production ranker, not XGBoost and not a
hosted search service.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import CATEGORIES, Dataset, Product

_TOKEN = re.compile(r"[a-z0-9]+")

# Synthetic training queries per category (phrasing differs from eval queries).
TRAIN_QUERIES: dict[str, list[str]] = {
    "running-shoes": ["running shoes", "marathon training shoes", "lightweight running"],
    "headphones": ["wireless headphones", "noise cancelling headphones", "bluetooth headphones"],
    "laptops": ["thin laptop", "portable notebook laptop", "laptop ssd"],
    "yoga": ["yoga mat", "non slip exercise mat", "fitness yoga"],
    "coffee": ["espresso coffee maker", "coffee brewing machine", "espresso maker"],
    "backpacks": ["travel backpack", "water resistant backpack", "hiking backpack"],
    "smartwatches": ["smart watch", "fitness watch gps", "heart rate watch"],
    "skincare": ["vitamin c serum", "face serum skin", "hydration serum"],
}

# Held-out phrasing used only for offline search evaluation.
EVAL_QUERIES: dict[str, list[str]] = {
    "running-shoes": ["breathable shoes for marathon"],
    "headphones": ["over ear wireless audio headphones"],
    "laptops": ["aluminium laptop with ssd"],
    "yoga": ["grip yoga mat for stretching"],
    "coffee": ["kitchen espresso maker with frother"],
    "backpacks": ["durable backpack with laptop compartment"],
    "smartwatches": ["watch with sleep tracking"],
    "skincare": ["daily vitamin c face serum"],
}


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    """Okapi BM25 over product documents."""

    def __init__(self, products: list[Product], k1: float = 1.5, b: float = 0.75):
        self.products = products
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(p.document) for p in products]
        self.doc_len = np.array([len(t) for t in self.doc_tokens], dtype=float)
        self.avg_len = self.doc_len.mean() or 1.0
        self.term_freqs = [Counter(t) for t in self.doc_tokens]
        doc_freq: Counter = Counter()
        for tokens in self.doc_tokens:
            doc_freq.update(set(tokens))
        n = len(products)
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def scores(self, query: str) -> np.ndarray:
        result = np.zeros(len(self.products))
        for term in tokenize(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, freqs in enumerate(self.term_freqs):
                tf = freqs.get(term, 0)
                if tf:
                    denom = tf + self.k1 * (
                        1 - self.b + self.b * self.doc_len[i] / self.avg_len
                    )
                    result[i] += idf * tf * (self.k1 + 1) / denom
        return result


class SearchRanker:
    def __init__(self, dataset: Dataset, seed: int = 42):
        self.dataset = dataset
        self.products = dataset.products
        self.index = BM25Index(self.products)
        self._max_price = max(p.price for p in self.products)
        self.model = self._train(seed)

    def _features(
        self, query: str, bm25: np.ndarray, user_id: str | None
    ) -> np.ndarray:
        query_terms = set(tokenize(query))
        preferred = set(self.dataset.user_preferences.get(user_id or "", []))
        rows = []
        for i, product in enumerate(self.products):
            title_terms = set(tokenize(product.title))
            overlap = len(query_terms & title_terms) / max(len(query_terms), 1)
            rows.append(
                [
                    bm25[i],
                    overlap,
                    product.popularity,
                    product.rating,
                    product.price / self._max_price,
                    1.0 if product.category in preferred else 0.0,
                ]
            )
        return np.array(rows)

    def _train(self, seed: int) -> HistGradientBoostingClassifier:
        """Train on synthetic clicks: relevant-category items get clicked
        with probability rising in popularity/rating; others rarely."""
        rng = np.random.default_rng(seed)
        features, labels = [], []
        for category, queries in TRAIN_QUERIES.items():
            for query in queries:
                bm25 = self.index.scores(query)
                feats = self._features(query, bm25, user_id=None)
                for i, product in enumerate(self.products):
                    if product.category == category:
                        p_click = 0.35 + 0.4 * product.popularity + 0.05 * (product.rating - 3)
                    else:
                        p_click = 0.01
                    features.append(feats[i])
                    labels.append(int(rng.random() < p_click))
        model = HistGradientBoostingClassifier(random_state=seed, max_iter=200)
        model.fit(np.array(features), np.array(labels))
        return model

    def search(
        self, query: str, k: int = 10, user_id: str | None = None
    ) -> list[tuple[Product, float, float]]:
        """Return (product, final LTR score, bm25 score) ranked best-first.

        Products with zero lexical relevance are excluded, as a search
        engine would not return them for the query.
        """
        bm25 = self.index.scores(query)
        candidates = np.where(bm25 > 0)[0]
        if len(candidates) == 0:
            return []
        features = self._features(query, bm25, user_id)
        probabilities = self.model.predict_proba(features)[:, 1]
        # Blend in normalized BM25 so exact lexical matches stay on top.
        normalized_bm25 = bm25 / (bm25.max() or 1.0)
        final = 0.7 * probabilities + 0.3 * normalized_bm25
        ranked = candidates[np.argsort(-final[candidates])][:k]
        return [
            (self.products[i], float(final[i]), float(bm25[i])) for i in ranked
        ]


__all__ = ["BM25Index", "SearchRanker", "tokenize", "TRAIN_QUERIES", "EVAL_QUERIES", "CATEGORIES"]
