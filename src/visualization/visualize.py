from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split

from src.config import MODEL_PATH, RANDOM_STATE, RAW_PATH, TARGET, TEST_SIZE
from src.features.build_features import select_features


def plot_performance(model_path, data_path, output_folder="docs/images"):
    """Generates evaluation plots for the README."""

    # Load resources
    model = joblib.load(model_path)
    df = pd.read_parquet(data_path)

    # Evaluate on the SAME held-out split used in training (not the full data,
    # which includes training rows and inflates the metrics).
    _, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df[TARGET]
    )
    X = select_features(test_df)
    y = test_df[TARGET]

    # Predict
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]

    # Setup Output
    Path(output_folder).mkdir(parents=True, exist_ok=True)

    # 1. Confusion Matrix
    cm = confusion_matrix(y, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title("Confusion Matrix (Production Model)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"{output_folder}/confusion_matrix.png", bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_folder}/confusion_matrix.png")

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y, probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")
    plt.savefig(f"{output_folder}/roc_curve.png", bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_folder}/roc_curve.png")


if __name__ == "__main__":
    plot_performance(model_path=MODEL_PATH, data_path=RAW_PATH)
