"""Edge cases for tokenization and ranking metrics."""

from app.metrics import ndcg_for_ranking, recall_at_k, reciprocal_rank
from app.search import tokenize


def test_tokenize_lowercases_and_strips_punctuation():
    tokens = tokenize("Wireless HEADPHONES, noise-cancelling!")
    assert "wireless" in tokens
    assert "headphones" in tokens
    assert all(token == token.lower() for token in tokens)


def test_metrics_with_no_relevant_items_score_zero():
    assert ndcg_for_ranking(["p1", "p2"], set(), k=2) == 0.0
    assert reciprocal_rank(["p1", "p2"], set()) == 0.0
    assert recall_at_k(["p1", "p2"], set(), k=2) == 0.0
