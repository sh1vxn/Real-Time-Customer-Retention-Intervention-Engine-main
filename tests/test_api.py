from fastapi.testclient import TestClient

from src.api.app import app

# Create a test client (simulates a browser)
client = TestClient(app)


def test_read_main():
    """Check if the home page is active."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "active", "model_version": "v1"}


def test_predict_churn_risky():
    """Check if the model correctly flags a risky customer."""
    payload = {
        "age": 30,
        "tenure_months": 1,
        "monthly_charges": 120.0,
        "avg_daily_usage_min": 5,
        "payment_fails_last_3m": 3,
        "last_interaction_sentiment": -0.9,
    }
    response = client.post("/predict_churn", json=payload)
    assert response.status_code == 200
    assert response.json()["risk_label"] == "High Risk"


def test_predict_churn_safe():
    """Check if the model correctly identifies a safe customer."""
    payload = {
        "age": 45,
        "tenure_months": 60,
        "monthly_charges": 50.0,
        "avg_daily_usage_min": 200,
        "payment_fails_last_3m": 0,
        "last_interaction_sentiment": 0.8,
    }
    response = client.post("/predict_churn", json=payload)
    assert response.status_code == 200
    assert response.json()["risk_label"] == "Safe"


def test_rejects_out_of_range_input():
    """Invalid values must be rejected with 422, not scored."""
    payload = {
        "age": -5,
        "tenure_months": 1,
        "monthly_charges": 50.0,
        "avg_daily_usage_min": 5,
        "payment_fails_last_3m": 0,
        "last_interaction_sentiment": 5.0,
    }
    assert client.post("/predict_churn", json=payload).status_code == 422


def test_response_shape():
    payload = {
        "age": 30,
        "tenure_months": 10,
        "monthly_charges": 70.0,
        "avg_daily_usage_min": 50,
        "payment_fails_last_3m": 0,
        "last_interaction_sentiment": 0.0,
    }
    body = client.post("/predict_churn", json=payload).json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_label"] in {"High Risk", "Safe"}


def test_health_and_metrics():
    assert client.get("/health").json()["status"] == "ready"
    assert "runtime" in client.get("/metrics").json()


def test_api_key_enforced(monkeypatch):
    monkeypatch.setenv("SENTINEL_API_KEY", "secret")
    payload = {
        "age": 30,
        "tenure_months": 10,
        "monthly_charges": 70.0,
        "avg_daily_usage_min": 50,
        "payment_fails_last_3m": 0,
        "last_interaction_sentiment": 0.0,
    }
    assert client.post("/predict_churn", json=payload).status_code == 401
    ok = client.post("/predict_churn", json=payload, headers={"X-API-Key": "secret"})
    assert ok.status_code == 200


def test_predict_by_id_uses_online_store(monkeypatch):
    import src.api.app as api

    class FakeResult:
        def to_dict(self):
            return {
                "age": [40],
                "tenure_months": [3],
                "monthly_charges": [110.0],
                "avg_daily_usage_min": [10],
                "payment_fails_last_3m": [2],
                "last_interaction_sentiment": [-0.8],
            }

    class FakeStore:
        def get_online_features(self, features, entity_rows):
            return FakeResult()

    monkeypatch.setattr(api, "get_feature_store", lambda: FakeStore())
    r = client.get("/predict_churn/7")
    assert r.status_code == 200 and r.json()["customer_id"] == 7


def test_predict_by_id_unknown_customer(monkeypatch):
    import src.api.app as api

    class Empty:
        def to_dict(self):
            return {f: [None] for f in api.FEATURES}

    class Store:
        def get_online_features(self, features, entity_rows):
            return Empty()

    monkeypatch.setattr(api, "get_feature_store", lambda: Store())
    assert client.get("/predict_churn/999999").status_code == 404
