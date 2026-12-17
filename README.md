# E-commerce Search & Recommendations

Personalized product recommendations and search ranking for an e-commerce
catalog: item-item collaborative filtering with a cold-start fallback,
BM25 lexical relevance combined with a pointwise learning-to-rank model,
offline ranking evaluation (NDCG / MRR / Recall), and A/B test analysis
for CTR experiments. Served as a small FastAPI service.

> **Honest scope:** This is a portfolio implementation built on **fully
> synthetic data** generated locally from templates with a fixed seed. It
> is not employer code, uses no employer or customer data, and every number
> below comes from a synthetic run you can reproduce with the commands
> shown. It demonstrates the design and evaluation methodology of
> production search/recommendation systems at compact scale.

Author profile: https://github.com/venkateswararaoganguru-hue

## Problem

Two ranking problems sit at the heart of e-commerce discovery:

1. **Recommendations** — given a user's view/click/purchase history, rank
   unseen products they are likely to engage with, including for brand-new
   users with no history (cold start).
2. **Search** — given a query, rank matching products by lexical relevance
   plus learned signals (popularity, rating, price, user affinity), and
   prove ranking changes help with offline metrics and controlled
   experiments rather than intuition.

## Architecture

```
                 synthetic catalog / users / interactions (seeded)
                                   |
              +--------------------+--------------------+
              |                                         |
   ItemItemRecommender                        SearchRanker
   - user-item matrix (view=1,                - BM25 index (from scratch)
     click=2, purchase=4)                     - pointwise learning-to-rank:
   - item-item cosine similarity                scikit-learn HistGradientBoosting
   - cold start: popularity +                   on query-product features
     category/content affinity                - final score blends LTR
              |                                   probability + normalized BM25
              +--------------------+--------------------+
                                   |
                        FastAPI service (app/main.py)
                        GET /health
                        GET /recommend/{user_id}
                        GET /search?q=...&user_id=...

   Offline: app/evaluate.py  ->  NDCG@k, MRR, Recall@k (held-out items /
   held-out query phrasings) + simulated CTR A/B test (z-test, lift, CI)
```

## Implemented features

- **Synthetic data generation** (`app/data.py`) — 240 products across
  8 categories, 400 users with category preferences, and seeded
  view/click/purchase interactions weighted by preference and popularity.
- **Item-item collaborative filtering** (`app/recommender.py`) — cosine
  similarity over the user-item interaction matrix; seen items are never
  re-recommended.
- **Cold-start fallback** — unknown/new users get popularity-ranked items,
  or category-affinity results when a category is known or supplied
  (`?category=headphones`). The response names the strategy used.
- **Search ranking** (`app/search.py`) — Okapi BM25 implemented from
  scratch over product documents, plus a pointwise learning-to-rank model
  (scikit-learn `HistGradientBoostingClassifier`) trained on synthetic
  click labels over query-product features: BM25 score, title overlap,
  popularity, rating, normalized price, and user category affinity.
  Zero-lexical-relevance products are excluded, as a search engine would.
- **Offline evaluation** (`app/metrics.py`, `app/evaluate.py`) — NDCG@k,
  MRR, and Recall@k with hand-computed unit tests; recommendations are
  scored against held-out items per user, search against held-out query
  phrasings with category-level relevance.
- **A/B test analysis** (`app/metrics.py`) — two-proportion z-test with
  absolute/relative lift, p-value, and a 95% confidence interval for the
  difference, for CTR-style ranking experiments.
- **API + tests + Docker** — FastAPI endpoints, a pytest suite (17 tests),
  and a `Dockerfile`.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m pytest -q                 # run the test suite
python -m app.evaluate --seed 42    # offline evaluation (synthetic)
uvicorn app.main:app --reload       # serve on http://127.0.0.1:8000
```

Or with Docker:

```bash
docker build -t ecommerce-search-recommendations .
docker run -p 8000:8000 ecommerce-search-recommendations
```

## API examples

```bash
curl http://127.0.0.1:8000/health

# Personalized recommendations (item-item CF)
curl "http://127.0.0.1:8000/recommend/user_0000?k=5"

# Cold-start user (popularity / category fallback, strategy is reported)
curl "http://127.0.0.1:8000/recommend/new_visitor?k=5&category=headphones"

# Search, optionally personalized
curl "http://127.0.0.1:8000/search?q=wireless+noise+cancelling+headphones&k=5"
curl "http://127.0.0.1:8000/search?q=running+shoes&user_id=user_0000&k=5"
```

Example search response (abridged):

```json
{
  "query": "wireless noise cancelling headphones",
  "user_id": null,
  "results": [
    {
      "product_id": "prod_0041",
      "title": "EcoLiving Wireless Noise Cancelling Headphones red model 12",
      "category": "headphones",
      "score": 0.9781,
      "bm25_score": 8.9429
    }
  ]
}
```

## Evaluation results (synthetic, reproducible)

Command: `python -m app.evaluate --seed 42 --k 10`
(240 synthetic products, 400 synthetic users.)

| Surface | NDCG@10 | MRR | Recall@10 |
| --- | ---: | ---: | ---: |
| Recommendations (held-out items) | 0.1532 | 0.2420 | 0.1945 |
| Search (held-out query phrasings) | 1.0000 | 1.0000 | 0.3333 |

How to read these:

- **Recommendations** are scored against each user's held-out interacted
  items, so NDCG/MRR/Recall measure whether collaborative filtering
  resurfaces genuinely preferred products. Values well below 1.0 are
  expected: many held-out items are effectively unpredictable from the
  remaining history in this small synthetic catalog.
- **Search** relevance is category-level and the synthetic catalog has
  cleanly separated category vocabulary, so top-10 results are entirely
  from the intended category (NDCG/MRR = 1.0). Recall@10 is capped at
  10/30 = 0.3333 because each category has 30 relevant products. Real
  catalogs have overlapping vocabulary, synonyms, and noisy clicks, so
  real search metrics are far less tidy — the point here is a correct,
  tested evaluation harness, not the absolute values.
- **Simulated A/B test:** the CLI also simulates a CTR experiment
  (true control CTR 10.0%, treatment 11.5%, 20,000 users per arm, seed 42).
  Observed: control 9.625%, treatment 11.370%, relative lift +18.13%,
  z = 5.69, p < 0.000001, 95% CI for the absolute difference
  [+1.14, +2.35] percentage points. This is a simulation demonstrating the
  analysis code, not a real experiment result.

## Production scale-out design (not implemented here)

How this design would grow to production scale — **design only**, none of
the following is in this repository:

- **Event ingestion:** clickstream events (view/click/purchase) streamed
  via Kafka or Kinesis into a feature/interaction store, replacing the
  in-memory synthetic generator; batch ETL and model retraining scheduled
  with Airflow.
- **Search serving:** product documents indexed in Elasticsearch/OpenSearch
  for BM25 retrieval at catalog scale, with the learning-to-rank model
  re-ranking the top candidates (two-stage retrieval + ranking).
- **Recommendation serving:** item-item similarities or embeddings computed
  offline, stored in a low-latency key-value store, and blended with
  real-time session signals; cold-start handled by popularity/category
  priors exactly as in the fallback here.
- **Experimentation:** ranking changes shipped behind an A/B framework with
  CTR/conversion guardrails, analyzed with the same two-proportion test
  (plus sequential-testing corrections) implemented in `app/metrics.py`.
- **Monitoring:** online NDCG proxies, click-position bias correction,
  catalog coverage, and latency budgets per surface.

## Limitations

- Synthetic templates make categories lexically separable; there is no
  synonym handling, spelling correction, query understanding, or
  position-bias modeling.
- The LTR model trains on synthetic click labels derived from category
  relevance — a stand-in for real click logs with debiasing.
- Everything is in-memory and single-process; no persistence, caching, or
  authentication.
- Collaborative filtering is plain item-item cosine (no matrix
  factorization or embeddings) to keep the implementation inspectable.

## Tech stack (actually used)

Python, NumPy, scikit-learn, FastAPI, Uvicorn, Pydantic, pytest, Docker.
