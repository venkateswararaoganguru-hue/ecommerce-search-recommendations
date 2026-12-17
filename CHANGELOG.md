# Changelog

All notable changes to this project are documented here. Dates are the
actual dates changes were made.

## 2026-12-17

Initial public portfolio release of E-commerce Search & Recommendations.

### Added
- Item-item collaborative filtering with cold-start fallback, from-scratch BM25 plus pointwise learning-to-rank search, offline NDCG/MRR/Recall evaluation, and CTR A/B test analysis, on seeded synthetic data.
- Architecture guide in `docs/architecture.md` (component map, data
  flow, design decisions, limitations).
- `Makefile` with install/test/run targets matching the README
  commands, and an MIT `LICENSE`.
- 19 tests passing, including new tokenization and empty-relevance metric coverage.
