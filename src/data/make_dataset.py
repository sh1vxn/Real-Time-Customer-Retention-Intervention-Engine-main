from pathlib import Path

import numpy as np
import pandas as pd


def generate_customer_profiles(n=5000, seed=42):
    """Generate synthetic telecom customers.

    Dtypes match the Feast feature view (customer_id INT64, usage INT64,
    charges FLOAT32-compatible) so `feast apply` / training do not fail on
    type mismatches.
    """
    rng = np.random.default_rng(seed)
    now = pd.Timestamp.now()

    df = pd.DataFrame(
        {
            "customer_id": np.arange(n, dtype="int64"),  # Feast entity is INT64
            "age": rng.integers(18, 90, n),
            "tenure_months": rng.integers(0, 72, n),
            "monthly_charges": rng.uniform(20, 120, n),
            "avg_daily_usage_min": rng.integers(0, 500, n),  # INT64 in Feast
            "payment_fails_last_3m": rng.choice([0, 1, 2, 3], size=n, p=[0.8, 0.1, 0.05, 0.05]),
            "last_interaction_sentiment": rng.uniform(-1, 1, n),
            "event_timestamp": now,
            "created_timestamp": now,
        }
    )

    # Vectorised "real world" churn logic (was a slow row-wise apply)
    score = np.full(n, 0.1)
    score += np.where(df["payment_fails_last_3m"] >= 1, 0.50, 0)
    score += np.where(df["last_interaction_sentiment"] < -0.5, 0.30, 0)
    score += np.where(df["tenure_months"] < 6, 0.20, 0)
    score += np.where(df["monthly_charges"] > 100, 0.10, 0)
    score -= np.where(df["tenure_months"] > 24, 0.20, 0)
    score -= np.where(df["avg_daily_usage_min"] > 200, 0.10, 0)
    score = np.clip(score, 0, 1)

    df["churn"] = (rng.random(n) < score).astype("int64")
    return df


if __name__ == "__main__":
    output_path = Path("data/raw")
    output_path.mkdir(parents=True, exist_ok=True)

    df = generate_customer_profiles(5000)
    df.to_parquet(output_path / "telco_churn_simulated.parquet")
    print(f"Generated {len(df)} profiles with valid timestamps.")
