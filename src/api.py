"""
api.py

A small FastAPI demo exposing the trained model(s) for live predictions.

Run:
    uvicorn src.api:app --reload --port 8000

Then either open http://localhost:8000/docs for the interactive Swagger UI,
or:
    curl -X POST http://localhost:8000/predict \\
         -H "Content-Type: application/json" \\
         -d '{"text": "This movie was absolutely incredible!", "model": "baseline"}'
"""

import os
import sys
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import clean_text

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE_PATH = os.path.join(HERE, "models", "baseline_tfidf_logreg.joblib")
TRANSFORMER_DIR = os.path.join(HERE, "models", "distilbert_sentiment")

LABELS = {0: "negative", 1: "positive"}
MAX_TEXT_CHARS = 5_000
MAX_BATCH_SIZE = 32

models = {}  # populated at startup


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- startup: load whichever models are available on disk ---
    if os.path.exists(BASELINE_PATH):
        import joblib
        models["baseline"] = joblib.load(BASELINE_PATH)
        print(f"Loaded baseline model from {BASELINE_PATH}")
    else:
        print(f"No baseline model found at {BASELINE_PATH} (train one with src/baseline_model.py)")

    if os.path.isdir(TRANSFORMER_DIR):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER_DIR)
        model.eval()
        models["transformer"] = (tokenizer, model)
        print(f"Loaded transformer model from {TRANSFORMER_DIR}")
    else:
        print(f"No transformer model found at {TRANSFORMER_DIR} (train one with src/transformer_model.py)")

    yield
    models.clear()


app = FastAPI(title="Sentiment Analysis API", lifespan=lifespan)

# Surrounding whitespace is stripped first, so a blank text fails min_length.
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TEXT_CHARS)]
ModelName = Literal["baseline", "transformer"]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: Text
    model: ModelName = "transformer"


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    texts: Annotated[list[Text], Field(min_length=1, max_length=MAX_BATCH_SIZE)]
    model: ModelName = "transformer"


class PredictResponse(BaseModel):
    text: str
    model_used: str
    label: str
    confidence: float


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]


def _positive_probabilities(texts: list[str], model_name: str) -> list[float]:
    if model_name not in models:
        raise HTTPException(status_code=503, detail=f"The {model_name} model is not trained/loaded yet.")

    if model_name == "baseline":
        return models["baseline"].predict_proba([clean_text(t) for t in texts])[:, 1].tolist()

    import torch
    tokenizer, model = models["transformer"]
    inputs = tokenizer(texts, return_tensors="pt", truncation=True, max_length=256, padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    return torch.softmax(logits, dim=-1)[:, 1].tolist()


def _predict(texts: list[str], model_name: str) -> list[PredictResponse]:
    return [
        PredictResponse(text=text, model_used=model_name, label=LABELS[int(p >= 0.5)], confidence=max(p, 1 - p))
        for text, p in zip(texts, _positive_probabilities(texts, model_name))
    ]


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": sorted(models)}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    return _predict([req.text], req.model)[0]


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest):
    return BatchPredictResponse(predictions=_predict(req.texts, req.model))
