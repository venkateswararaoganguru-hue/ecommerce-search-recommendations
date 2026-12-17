# Architecture

Search ranking and recommendations as a portfolio implementation on
**fully synthetic, seeded data** — not employer code, and every number
comes from a reproducible synthetic run.

## Data flow

```text
app/data.py ── seeded catalog (240 products, 8 categories),
               400 users, view/click/purchase interactions
                    │
        ┌───────────┴────────────┐
        ▼                        ▼
ItemItemRecommender        SearchRanker
- weighted user-item       - BM25 index (from scratch)
  matrix (view=1,          - pointwise learning-to-rank
  click=2, purchase=4)       (HistGradientBoosting) on
- item-item cosine           query-product features
  similarity               - blend: LTR probability +
- cold start: popularity     normalized BM25
  / category affinity      - zero-relevance docs excluded
        └───────────┬────────────┘
                    ▼
        FastAPI: /health /recommend/{user_id} /search
                    │
        offline: app/evaluate.py ─► NDCG@k, MRR, Recall@k
                 + simulated CTR A/B test (z-test, lift, CI)
```

## Components

| Module | Responsibility |
|---|---|
| `app/data.py` | Seeded synthetic catalog/users/interactions and the held-out split used by evaluation. |
| `app/recommender.py` | `ItemItemRecommender`: cosine item-item similarity over the weighted interaction matrix; seen items are never re-recommended; cold-start fallback reports which strategy it used. |
| `app/search.py` | `BM25Index` implemented from scratch and `SearchRanker` blending lexical relevance with a learned pointwise ranker (BM25, title overlap, popularity, rating, normalized price, category affinity). |
| `app/metrics.py` | NDCG@k, MRR, Recall@k with hand-computed unit tests, plus the two-proportion z-test with lift and 95% CI for CTR experiments. |
| `app/evaluate.py` | Offline evaluation entry point (`python -m app.evaluate --seed 42`). |
| `app/main.py` | `create_app(seed)` FastAPI factory — seeded so API behaviour is reproducible in tests. |

## Design decisions

- **Lexical relevance is a hard filter, not just a feature.**
  Zero-BM25 products are excluded before ranking, as a search engine
  would; the learned model re-ranks relevant results, it cannot
  resurrect irrelevant ones.
- **Cold start is explicit.** Unknown users get popularity or
  category-affinity results and the response names the strategy, so
  fallback traffic is measurable instead of silently worse.
- **Offline metrics and experiments answer different questions.**
  NDCG/MRR/Recall on held-out items and query phrasings gate ranking
  changes; the A/B analysis (lift, p-value, CI) is how a change
  would be proven online. Both are implemented, neither is conflated.
- **From-scratch BM25 and metrics.** Small, inspectable
  implementations with hand-computed tests, chosen so the ranking
  maths can be verified rather than trusted.

## Limitations

- Synthetic preferences are template-generated; metric values show
  the methodology works, not expected production CTR.
- Item-item CF is batch and in-memory; production needs incremental
  updates, candidate generation at catalog scale, and freshness
  signals (price/stock) this demo ignores.
- The LTR model trains on synthetic click labels with no position
  bias or exploration — real click logs need debiasing.
- No query understanding (synonyms, spelling, intent) beyond
  tokenization.
