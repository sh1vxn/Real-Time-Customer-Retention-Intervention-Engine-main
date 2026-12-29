"""Tests that do not depend on the committed binary model or on Feast."""

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES
from src.data.make_dataset import generate_customer_profiles
from src.features.build_features import select_features

xgb = pytest.importorskip("xgboost")


def test_select_features_order_and_missing():
    df = generate_customer_profiles(10)
    assert list(select_features(df).columns) == FEATURES
    with pytest.raises(ValueError):
        select_features(df.drop(columns=["age"]))


def test_train_and_evaluate_metrics():
    from src.models.train_model import train_and_evaluate

    model, metrics = train_and_evaluate(generate_customer_profiles(1500))
    assert 0.5 < metrics["auc"] <= 1.0
    assert 0.0 <= metrics["precision"] <= 1.0
    assert metrics["n_train"] + metrics["n_test"] == 1500
    assert model.predict_proba(select_features(generate_customer_profiles(5))).shape == (5, 2)


def test_batch_prediction(tmp_path, monkeypatch):
    from src.models import predict_model

    df = generate_customer_profiles(50)
    src = tmp_path / "in.parquet"
    df.to_parquet(src)

    class Fake:
        def predict_proba(self, X):
            p = np.linspace(0, 1, len(X))
            return np.c_[1 - p, p]

    monkeypatch.setattr(predict_model, "load_model", lambda env="production": Fake())
    out = predict_model.make_predictions(src, tmp_path / "out.csv")
    assert set(out["risk_label"]) == {"High Risk", "Safe"}
    assert (tmp_path / "out.csv").exists()


def test_batch_missing_column(tmp_path):
    from src.models import predict_model

    p = tmp_path / "bad.csv"
    pd.DataFrame({"customer_id": [1]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        predict_model.make_predictions(p, tmp_path / "o.csv")
