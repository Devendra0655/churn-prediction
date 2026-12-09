import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = BASE_DIR / "config.json"
REQUIRED_SETTINGS = [
    "dataset_path",
    "target",
    "id_column",
    "test_size",
    "random_state",
    "model",
    "top_features",
    "models_dir",
    "reports_dir",
]


def load_config() -> dict:
    """Load config.json and verify that every required setting is present."""
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Configuration file not found at {CONFIG_PATH}.")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED_SETTINGS if key not in config]
    if missing:
        raise ValueError(f"Missing configuration settings: {missing}")
    return config
