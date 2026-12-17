"""FastAPI service exposing recommendations and search over synthetic data."""

from __future__ import annotations

from fastapi import FastAPI, Query

from .data import generate_dataset
from .recommender import ItemItemRecommender
from .search import SearchRanker


def create_app(seed: int = 42) -> FastAPI:
    dataset = generate_dataset(seed=seed)
    recommender = ItemItemRecommender(dataset, dataset.interactions)
    ranker = SearchRanker(dataset, seed=seed)

    app = FastAPI(
        title="E-commerce Search & Recommendations",
        description="Portfolio implementation on synthetic data: item-item "
        "collaborative filtering, cold-start fallback, BM25 + learning-to-rank search.",
        version="0.1.0",
    )

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "products": len(dataset.products),
            "users": len(dataset.user_ids),
            "data": "synthetic",
        }

    @app.get("/recommend/{user_id}")
    def recommend(
        user_id: str,
        k: int = Query(10, ge=1, le=50),
        category: str | None = None,
    ) -> dict:
        results, strategy = recommender.recommend(user_id, k=k, category=category)
        return {
            "user_id": user_id,
            "strategy": strategy,
            "recommendations": [
                {**product.to_dict(), "score": round(score, 4)}
                for product, score in results
            ],
        }

    @app.get("/search")
    def search(
        q: str = Query(..., min_length=1),
        k: int = Query(10, ge=1, le=50),
        user_id: str | None = None,
    ) -> dict:
        results = ranker.search(q, k=k, user_id=user_id)
        return {
            "query": q,
            "user_id": user_id,
            "results": [
                {
                    **product.to_dict(),
                    "score": round(score, 4),
                    "bm25_score": round(bm25, 4),
                }
                for product, score, bm25 in results
            ],
        }

    return app


app = create_app()
