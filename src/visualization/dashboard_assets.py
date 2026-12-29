"""Generate the README dashboard images from the real model and hold-out data."""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src.config import (  # noqa: E402
    FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    RAW_PATH,
    TARGET,
    TEST_SIZE,
    THRESHOLD,
)

OUT = Path("docs/images")
BLUE, RED, GREY = "#2563eb", "#dc2626", "#6b7280"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    df = pd.read_parquet(RAW_PATH)
    _, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df[TARGET]
    )
    probs = model.predict_proba(test[FEATURES])[:, 1]

    fig = plt.figure(figsize=(15, 9))
    fig.suptitle(
        "Project Sentinel - Model Dashboard (hold-out set, synthetic data)",
        fontsize=16,
        fontweight="bold",
    )
    gs = fig.add_gridspec(2, 4, height_ratios=[0.45, 1.4], hspace=0.4, wspace=0.95)

    # KPI tiles
    tiles = [
        ("AUC-ROC", f"{metrics['auc']:.3f}"),
        ("Precision", f"{metrics['precision']:.2f}"),
        ("Recall", f"{metrics['recall']:.2f}"),
        ("Baseline churn", f"{metrics['baseline_churn_rate']:.1%}"),
    ]
    for i, (name, val) in enumerate(tiles):
        ax = fig.add_subplot(gs[0, i])
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, color="#eff6ff", transform=ax.transAxes))
        ax.text(
            0.5,
            0.58,
            val,
            ha="center",
            va="center",
            fontsize=26,
            fontweight="bold",
            color=BLUE,
            transform=ax.transAxes,
        )
        ax.text(
            0.5,
            0.15,
            name,
            ha="center",
            va="center",
            fontsize=12,
            color=GREY,
            transform=ax.transAxes,
        )

    # ROC
    ax = fig.add_subplot(gs[1, 0:1])
    fpr, tpr, _ = roc_curve(test[TARGET], probs)
    ax.plot(fpr, tpr, color=BLUE, lw=2, label=f"AUC = {metrics['auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color=GREY)
    ax.set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right")

    # Score distribution
    ax = fig.add_subplot(gs[1, 1:2])
    ax.hist(probs[test[TARGET] == 0], bins=30, alpha=0.7, color=BLUE, label="Stayed")
    ax.hist(probs[test[TARGET] == 1], bins=30, alpha=0.7, color=RED, label="Churned")
    ax.axvline(THRESHOLD, color="black", ls="--", label=f"Threshold {THRESHOLD}")
    ax.set(title="Predicted probability", xlabel="Probability", ylabel="Customers (log)")
    ax.set_yscale("log")
    ax.legend(loc="upper center", fontsize=8)

    # Feature importance
    ax = fig.add_subplot(gs[1, 2:3])
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    ax.barh(imp.index, imp.values, color=BLUE)
    ax.set(title="Feature importance (XGBoost)")
    ax.tick_params(axis="y", labelsize=8)

    # Churn rate by driver
    ax = fig.add_subplot(gs[1, 3:4])
    rates = {
        "0 payment fails": df[df.payment_fails_last_3m == 0][TARGET].mean(),
        "1+ payment fails": df[df.payment_fails_last_3m >= 1][TARGET].mean(),
        "Tenure < 6 mo": df[df.tenure_months < 6][TARGET].mean(),
        "Tenure > 24 mo": df[df.tenure_months > 24][TARGET].mean(),
        "Sentiment < -0.5": df[df.last_interaction_sentiment < -0.5][TARGET].mean(),
    }
    ax.barh(list(rates), [v * 100 for v in rates.values()], color=RED)
    ax.set(title="Churn rate by segment (%)")
    ax.tick_params(axis="y", labelsize=8)

    fig.savefig(OUT / "dashboard.png", dpi=130, bbox_inches="tight")
    print(f"Saved {OUT / 'dashboard.png'}")


if __name__ == "__main__":
    main()
