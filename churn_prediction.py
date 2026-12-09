import json
import sys

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import BASE_DIR, load_config
from src.data import load_churn, split_columns
from src.modeling import build_pipeline, evaluate, feature_importances
from src.plots import plot_feature_importance
from src.report import write_report


def run(config: dict) -> None:
    """Load, train, evaluate and write every output of the churn project."""
    data, summary = load_churn(config)
    features, target = data.drop(columns=config["target"]), data[config["target"]]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=config["test_size"], random_state=config["random_state"], stratify=target
    )
    model = build_pipeline(config, *split_columns(features)).fit(x_train, y_train)
    predicted, probability = model.predict(x_test), model.predict_proba(x_test)[:, 1]
    scores = evaluate(y_test, predicted, probability)
    importances = feature_importances(model)
    models_dir, reports_dir = BASE_DIR / config["models_dir"], BASE_DIR / config["reports_dir"]
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)
    joblib.dump(model, models_dir / "churn_model.joblib")
    (models_dir / "model_metrics.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    predictions = pd.DataFrame({"actual": y_test.to_numpy(), "predicted": predicted, "probability": probability})
    predictions.to_csv(reports_dir / "test_predictions.csv", index=False)
    importances.rename("importance").to_csv(reports_dir / "feature_importance.csv")
    plot_feature_importance(importances, config["top_features"], reports_dir / "feature_importance.png")
    print(f"Report written to {write_report(config, summary, scores, importances, y_test.mean())}")


def main() -> int:
    """Run the project and turn known failures into friendly messages."""
    try:
        run(load_config())
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
