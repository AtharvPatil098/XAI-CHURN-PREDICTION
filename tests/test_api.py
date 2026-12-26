"""Integration tests for FastAPI serving endpoints (using a mocked model/explainer)."""

from fastapi.testclient import TestClient

from src.serving import app as serving_app


class _DummyModel:
    def predict_proba(self, X):
        import numpy as np

        return np.array([[0.2, 0.8] for _ in range(len(X))])


class _DummyExplainer:
    def shap_values(self, X):
        import numpy as np

        return np.array([[0.1 * (i + 1) for i in range(X.shape[1])] for _ in range(len(X))])


def test_health_endpoint() -> None:
    serving_app.state["model"] = _DummyModel()
    serving_app.state["explainer"] = _DummyExplainer()
    client = TestClient(serving_app.app)

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_endpoint_returns_shap_drivers() -> None:
    serving_app.state["model"] = _DummyModel()
    serving_app.state["explainer"] = _DummyExplainer()
    client = TestClient(serving_app.app)

    resp = client.post("/predict?top_k=3", json={})
    assert resp.status_code == 200
    body = resp.json()
    assert body["churn_probability"] == 0.8
    assert body["predicted_churn"] == 1
    assert len(body["top_shap_drivers"]) == 3


def test_metrics_endpoint_exposed() -> None:
    client = TestClient(serving_app.app)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "http_requests_total" in resp.text or "http_request" in resp.text
