import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import api


class FakeBaseline:
    """Positive when the text contains 'good'. Keeps the tests independent of trained files."""

    def predict_proba(self, texts):
        return np.array([[0.1, 0.9] if "good" in t else [0.8, 0.2] for t in texts])


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "BASELINE_PATH", str(tmp_path / "none.joblib"))
    monkeypatch.setattr(api, "TRANSFORMER_DIR", str(tmp_path / "none"))
    with TestClient(api.app) as c:
        api.models["baseline"] = FakeBaseline()
        yield c


def test_health_lists_loaded_models(client):
    assert client.get("/health").json() == {"status": "ok", "models_loaded": ["baseline"]}


@pytest.mark.parametrize("text,label,confidence", [("Good film", "positive", 0.9), ("Bad film", "negative", 0.8)])
def test_predict(client, text, label, confidence):
    r = client.post("/predict", json={"text": text, "model": "baseline"})
    assert r.status_code == 200
    body = r.json()
    assert (body["text"], body["label"], body["model_used"]) == (text, label, "baseline")
    assert body["confidence"] == pytest.approx(confidence)


def test_missing_model_returns_503(client):
    assert client.post("/predict", json={"text": "hello"}).status_code == 503  # default: transformer


@pytest.mark.parametrize("payload", [
    {"text": "", "model": "baseline"},
    {"text": "  \n ", "model": "baseline"},
    {"text": "x" * (api.MAX_TEXT_CHARS + 1), "model": "baseline"},
    {"text": "ok", "model": "gpt"},
    {"text": "ok", "model": "baseline", "extra": 1},
    {"model": "baseline"},
])
def test_invalid_requests_return_422(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_longest_allowed_text(client):
    assert client.post("/predict", json={"text": "x" * api.MAX_TEXT_CHARS, "model": "baseline"}).status_code == 200


def test_batch_keeps_order(client):
    r = client.post("/predict/batch", json={"texts": ["good", "bad", "good"], "model": "baseline"})
    assert [p["label"] for p in r.json()["predictions"]] == ["positive", "negative", "positive"]


@pytest.mark.parametrize("texts", [[], ["ok"] * (api.MAX_BATCH_SIZE + 1), ["ok", " "]])
def test_invalid_batches_return_422(client, texts):
    assert client.post("/predict/batch", json={"texts": texts, "model": "baseline"}).status_code == 422
