import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(seed=42))


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["data"] == "synthetic"
    assert body["products"] > 0


def test_recommend_known_and_cold_start(client):
    known = client.get("/recommend/user_0000", params={"k": 5})
    assert known.status_code == 200
    assert known.json()["strategy"] == "item-item-cf"
    assert len(known.json()["recommendations"]) == 5

    cold = client.get("/recommend/never_seen_before", params={"k": 5})
    assert cold.status_code == 200
    assert cold.json()["strategy"].startswith("cold-start")
    assert len(cold.json()["recommendations"]) == 5


def test_search_endpoint(client):
    response = client.get(
        "/search", params={"q": "wireless noise cancelling headphones", "k": 5}
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert results
    assert results[0]["category"] == "headphones"
    assert "bm25_score" in results[0]
