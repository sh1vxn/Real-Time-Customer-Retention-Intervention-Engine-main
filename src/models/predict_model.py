import logging
import sys
from pathlib import Path

import joblib
import pandas as pd

from src.config import MODEL_PATH, RAW_PATH, ROOT, THRESHOLD
from src.features.build_features import select_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)


def load_model(env="production"):
    """Load the model from models/<env>. 'production' uses the configured path."""
    if env == "production":
        model_path = MODEL_PATH
    else:
        candidates = sorted((ROOT / "models" / env).glob("*.joblib"))
        if not candidates:
            raise FileNotFoundError(f"No model found in models/{env}!")
        model_path = candidates[0]
    if not Path(model_path).exists():
        raise FileNotFoundError(f"No model found at {model_path}")
    logger.info("Loading %s model from: %s", env, model_path)
    return joblib.load(model_path)


def make_predictions(input_file, output_file, env="production"):
    """Runs batch predictions and writes a CSV."""
    input_file = str(input_file)
    df = pd.read_parquet(input_file) if input_file.endswith(".parquet") else pd.read_csv(input_file)
    if "customer_id" not in df.columns:
        raise ValueError("Input file is missing column: customer_id")
    X = select_features(df)

    model = load_model(env)
    logger.info("Scoring %d customers...", len(df))
    probs = model.predict_proba(X)[:, 1]

    results = df[["customer_id"]].copy()
    results["churn_probability"] = probs
    results["risk_label"] = probs > THRESHOLD
    results["risk_label"] = results["risk_label"].map({True: "High Risk", False: "Safe"})

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    logger.info("Predictions saved to %s", output_path)
    return results


if __name__ == "__main__":
    env = sys.argv[1] if len(sys.argv) > 1 else "production"
    make_predictions(RAW_PATH, ROOT / "data" / "processed" / "batch_predictions.csv", env=env)
