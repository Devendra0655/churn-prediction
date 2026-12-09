import pandas as pd

from src.config import BASE_DIR


def load_churn(config: dict) -> tuple[pd.DataFrame, dict]:
    """Load the churn CSV, clean it and return the data with a cleaning summary."""
    path = BASE_DIR / config["dataset_path"]
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Follow data/README.md to download it.")
    raw = pd.read_csv(path)
    data = raw.drop(columns=config["id_column"])
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data["SeniorCitizen"] = data["SeniorCitizen"].map({0: "No", 1: "Yes"})
    data[config["target"]] = data[config["target"]].map({"Yes": 1, "No": 0})
    data = data.dropna(subset=[config["target"]]).drop_duplicates().reset_index(drop=True)
    summary = {
        "raw_rows": len(raw),
        "columns": raw.shape[1],
        "duplicates_removed": len(raw) - len(data),
        "missing_total_charges": int(data["TotalCharges"].isna().sum()),
        "rows": len(data),
        "churn_rate": float(data[config["target"]].mean()),
    }
    return data, summary


def split_columns(features: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return the numerical and categorical column names of the feature table."""
    numeric = features.select_dtypes("number").columns.tolist()
    return numeric, [column for column in features.columns if column not in numeric]
