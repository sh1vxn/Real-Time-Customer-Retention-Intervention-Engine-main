import logging
import os
import sys
import time
from collections import Counter
from typing import Optional

# Block PySpark on Windows to prevent SHAP crashes
sys.modules.setdefault("pyspark", None)

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from fastapi import Depends, FastAPI, Header, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.config import (  # noqa: E402
    CFG,
    FEATURE_STORE_PATH,
    FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    THRESHOLD,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api")

# --- 1. RESOURCE LOADING ---
model = None
explainer = None
feature_store = None
START_TIME = time.time()
STATS = Counter()

try:
    model = joblib.load(MODEL_PATH)
    logger.info("Model loaded successfully.")
except Exception as e:
    logger.error(f"FATAL: Could not load model from {MODEL_PATH}. {e}")
    raise RuntimeError(f"Model loading failed: {MODEL_PATH}") from e

try:
    explainer = shap.TreeExplainer(model)
except Exception as e:
    logger.warning(f"SHAP initialization failed; explainability disabled. Error: {e}")


def get_feature_store():
    """Lazy Feast handle (online store). None if Feast/registry is unavailable."""
    global feature_store
    if feature_store is None:
        try:
            from feast import FeatureStore

            feature_store = FeatureStore(repo_path=str(FEATURE_STORE_PATH))
        except Exception as e:  # pragma: no cover - environment dependent
            logger.warning(f"Feast unavailable: {e}")
    return feature_store


# --- 2. AUTH (optional): set SENTINEL_API_KEY to require an X-API-Key header ---
def require_api_key(x_api_key: Optional[str] = Header(default=None)):
    expected = os.getenv("SENTINEL_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# --- 3. SCHEMAS ---
class CustomerData(BaseModel):
    age: int = Field(ge=18, le=120)
    tenure_months: int = Field(ge=0, le=600)
    monthly_charges: float = Field(ge=0, le=10_000)
    avg_daily_usage_min: int = Field(ge=0, le=1440)
    payment_fails_last_3m: int = Field(ge=0, le=100)
    last_interaction_sentiment: float = Field(ge=-1.0, le=1.0)


app = FastAPI(title=CFG["app"]["title"], version=str(CFG["app"]["version"]))


def _score(features: dict) -> dict:
    input_df = pd.DataFrame([features])[FEATURES]
    probability = float(model.predict_proba(input_df)[:, 1][0])
    risk_label = "High Risk" if probability > THRESHOLD else "Safe"

    explanation = {}
    if explainer is not None:
        try:
            shap_values = explainer.shap_values(input_df)
            if isinstance(shap_values, list):  # older SHAP: [class0, class1]
                shap_values = shap_values[1]
            explanation = {k: float(v) for k, v in zip(FEATURES, shap_values[0])}
        except Exception as e:
            logger.warning(f"SHAP calculation failed during request: {e}")
            explanation = {"error": "Explanation unavailable"}

    STATS["predictions"] += 1
    STATS["high_risk" if risk_label == "High Risk" else "safe"] += 1
    return {
        "churn_probability": round(probability, 4),
        "risk_label": risk_label,
        "explanation": explanation,
        "model_version": MODEL_VERSION,
    }


# --- 4. ENDPOINTS ---
@app.get("/")
def health_check():
    return {"status": "active", "model_version": MODEL_VERSION}


@app.get("/health")
def readiness():
    """Readiness probe: 503 until the model is loaded."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "ready",
        "shap": explainer is not None,
        "uptime_seconds": round(time.time() - START_TIME, 1),
    }


@app.get("/metrics")
def metrics():
    """Request counters plus the offline evaluation metrics saved at training time."""
    offline = None
    if METRICS_PATH.exists():
        import json

        offline = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {"runtime": dict(STATS), "model_metrics": offline}


@app.post("/predict_churn", dependencies=[Depends(require_api_key)])
def predict(data: CustomerData):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        return _score(data.model_dump())
    except Exception as e:
        STATS["errors"] += 1
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail="Internal prediction error") from e


@app.get("/predict_churn/{customer_id}", dependencies=[Depends(require_api_key)])
def predict_by_id(customer_id: int):
    """Real-time scoring: fetch the customer's latest features from the Feast online store."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    fs = get_feature_store()
    if fs is None:
        raise HTTPException(status_code=503, detail="Feature store unavailable")
    try:
        online = fs.get_online_features(
            features=[f"churn_features:{f}" for f in FEATURES],
            entity_rows=[{"customer_id": customer_id}],
        ).to_dict()
        row = {f: online[f][0] for f in FEATURES}
    except Exception:
        logger.exception("Online feature lookup failed")
        raise HTTPException(status_code=503, detail="Online feature lookup failed")
    if any(v is None for v in row.values()):
        raise HTTPException(
            status_code=404,
            detail="Customer not found in online store (run `make materialize`)",
        )
    try:
        return {"customer_id": customer_id, **_score(row)}
    except Exception as e:
        STATS["errors"] += 1
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail="Internal prediction error") from e
