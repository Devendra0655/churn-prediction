from pathlib import Path

import pandas as pd

from src.config import BASE_DIR

LIMITS = [
    "The model is evaluated on a single stratified split, so the scores carry some sampling noise.",
    "Importances measure how much a feature helps the forest split, not why customers leave, and they favour continuous features.",
    "Hyperparameters were not tuned; cross-validated tuning is the natural next step.",
]


def write_report(config: dict, summary: dict, scores: dict, importances: pd.Series, test_churn_rate: float) -> Path:
    """Write the short markdown report on data, model performance and top features."""
    top = importances.head(5)
    features = "\n".join(f"| {name} | {value:.4f} |" for name, value in top.items())
    baseline = max(test_churn_rate, 1 - test_churn_rate)
    text = f"""# Customer Churn Model Report

## Data

- {summary['raw_rows']:,} customers and {summary['columns']} columns; {summary['duplicates_removed']} duplicate rows removed, leaving {summary['rows']:,}.
- Churn rate: {summary['churn_rate']:.1%}. {summary['missing_total_charges']} blank TotalCharges values were imputed with the median.

## Model

RandomForestClassifier ({config['model']['n_estimators']} trees, class_weight={config['model']['class_weight']}) after median/standard-scaling for numbers and most-frequent/one-hot encoding for categories. Stratified {1 - config['test_size']:.0%}/{config['test_size']:.0%} split, random_state {config['random_state']}.

## Performance on the test set

| Metric | Score |
|---|---:|
| Accuracy | {scores['Accuracy']:.4f} |
| Precision | {scores['Precision']:.4f} |
| Recall | {scores['Recall']:.4f} |
| F1 | {scores['F1']:.4f} |
| ROC-AUC | {scores['ROC-AUC']:.4f} |
| Balanced accuracy | {scores['Balanced accuracy']:.4f} |

Confusion matrix: TN {scores['TN']}, FP {scores['FP']}, FN {scores['FN']}, TP {scores['TP']}.

Always predicting the majority class would score {baseline:.4f} accuracy, so accuracy alone says little; recall ({scores['Recall']:.1%}) shows how many churners are caught and precision ({scores['Precision']:.1%}) how many alerts are correct.

## Top features

![Feature importance](feature_importance.png)

| Feature | Importance |
|---|---:|
{features}

## Limitations

{chr(10).join(f'- {item}' for item in LIMITS)}
"""
    path = BASE_DIR / config["reports_dir"] / "model_report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
