import json
import logging
from datetime import datetime, timezone

import joblib
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import (
    FEATURE_STORE_PATH,
    FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    RANDOM_STATE,
    RAW_PATH,
    TARGET,
    TEST_SIZE,
    THRESHOLD,
)
from src.features.build_features import split_xy

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_training_data() -> pd.DataFrame:
    """Point-in-time-correct features from Feast, joined with labels from raw data."""
    from feast import FeatureStore  # imported lazily so unit tests don't need Feast

    logger.info("Connecting to Feature Store...")
    fs = FeatureStore(repo_path=str(FEATURE_STORE_PATH))

    raw = pd.read_parquet(RAW_PATH)
    entity_df = raw[["customer_id", "event_timestamp"]]

    logger.info("Retrieving historical features...")
    features = fs.get_historical_features(
        entity_df=entity_df,
        features=[f"churn_features:{f}" for f in FEATURES],
    ).to_df()

    labels = raw[["customer_id", TARGET]]
    df = features.merge(labels, on="customer_id", how="inner").dropna()
    if df.empty:
        raise RuntimeError(
            "Feast returned no rows. Run `feast apply` in data/feature_store and "
            "regenerate data with src/data/make_dataset.py."
        )
    return df


def train_and_evaluate(df: pd.DataFrame):
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    model = xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs > THRESHOLD).astype(int)
    metrics = {
        "auc": float(roc_auc_score(y_test, probs)),
        "average_precision": float(average_precision_score(y_test, probs)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "baseline_churn_rate": float(y_test.mean()),
        "threshold": THRESHOLD,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    return model, metrics


def train():
    df = get_training_data()
    model, metrics = train_and_evaluate(df)
    logger.info("Metrics: %s", metrics)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Model saved to %s, metrics to %s", MODEL_PATH, METRICS_PATH)


if __name__ == "__main__":
    train()
