"""Single source of truth for paths, features and thresholds (config/config.yaml)."""

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "config.yaml"


@lru_cache(maxsize=1)
def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path_of(relative: str) -> Path:
    """Resolve a config path against the repo root (independent of the CWD)."""
    return ROOT / relative


CFG = load_config()
FEATURES = list(CFG["model"]["features"])
TARGET = CFG["model"]["target"]
THRESHOLD = float(CFG["app"]["min_churn_probability"])
MODEL_PATH = path_of(CFG["model"]["path"])
METRICS_PATH = path_of(CFG["model"]["metrics_path"])
RAW_PATH = path_of(CFG["data"]["raw_path"])
FEATURE_STORE_PATH = path_of(CFG["data"]["feature_store_path"])
MODEL_VERSION = CFG["model"]["version"]
TEST_SIZE = CFG["training"]["test_size"]
RANDOM_STATE = CFG["training"]["random_state"]
