import pytest

from app.data import generate_dataset
from app.recommender import ItemItemRecommender
from app.search import SearchRanker


@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(seed=42, n_users=120)


@pytest.fixture(scope="module")
def recommender(dataset):
    return ItemItemRecommender(dataset, dataset.interactions)


@pytest.fixture(scope="module")
def ranker(dataset):
    return SearchRanker(dataset, seed=42)


def test_known_user_gets_cf_recommendations_excluding_seen(recommender, dataset):
    user_id = dataset.user_ids[0]
    results, strategy = recommender.recommend(user_id, k=10)
    assert strategy == "item-item-cf"
    assert len(results) == 10
    seen = set(dataset.interactions[user_id])
    assert seen.isdisjoint(p.product_id for p, _ in results)


def test_cold_start_user_gets_recommendations(recommender):
    results, strategy = recommender.recommend("brand_new_user", k=10)
    assert strategy == "cold-start-popularity"
    assert len(results) == 10


def test_cold_start_category_affinity(recommender):
    results, strategy = recommender.recommend(
        "brand_new_user", k=5, category="headphones"
    )
    assert strategy == "cold-start-category"
    assert all(p.category == "headphones" for p, _ in results)


def test_search_returns_relevant_item_first(ranker):
    results = ranker.search("wireless noise cancelling headphones", k=10)
    assert results
    assert results[0][0].category == "headphones"
    # Most of the top results should be from the intended category.
    categories = [p.category for p, _, _ in results]
    assert categories.count("headphones") >= 8


def test_search_other_categories(ranker):
    assert ranker.search("espresso coffee maker", k=5)[0][0].category == "coffee"
    assert ranker.search("non slip yoga mat", k=5)[0][0].category == "yoga"


def test_search_no_match_returns_empty(ranker):
    assert ranker.search("zzzzqqqq nonexistentterm", k=5) == []


def test_dataset_is_deterministic():
    a = generate_dataset(seed=7, n_users=10)
    b = generate_dataset(seed=7, n_users=10)
    assert [p.title for p in a.products] == [p.title for p in b.products]
    assert a.interactions == b.interactions
