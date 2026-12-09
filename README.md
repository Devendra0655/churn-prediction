# Customer Churn Prediction (Random Forest)

> Requires Python 3.12+.

## Overview

Predicts which telecom customers will churn. The project loads and cleans the Telco churn data, builds a preprocessing pipeline (imputation, scaling, one-hot encoding), fits a `RandomForestClassifier`, plots feature importance and writes a short performance report.

## Dataset

Telco Customer Churn (IBM sample data): 7,043 rows, 21 columns, target `Churn`. Download steps are in [data/README.md](data/README.md); save the file as `data/Telco-Customer-Churn.csv`.

## Setup

```
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

```
python churn_prediction.py
```

## Project Structure

```
config.json              dataset path, split and model settings
churn_prediction.py      entry script
src/config.py            config loading
src/data.py              load and clean the data
src/modeling.py          pipeline, metrics, feature importances
src/plots.py             feature importance bar chart
src/report.py            markdown report
data/README.md           dataset download steps
models/                  churn_model.joblib, model_metrics.json (created by the run)
reports/                 feature_importance.png/.csv, test_predictions.csv, model_report.md
```

## Results

Test set (stratified 80/20 split, random_state 42):

| Metric | Score |
|---|---:|
| Accuracy | 0.7687 |
| Precision | 0.5580 |
| Recall | 0.6075 |
| F1 | 0.5817 |
| ROC-AUC | 0.8147 |
| Balanced accuracy | 0.7171 |

Confusion matrix: TN 854, FP 179, FN 146, TP 226.

Top features:

| Feature | Importance |
|---|---:|
| TotalCharges | 0.1431 |
| tenure | 0.1296 |
| MonthlyCharges | 0.1218 |
| Contract_Month-to-month | 0.0695 |
| OnlineSecurity_No | 0.0363 |

![Feature importance](reports/feature_importance.png)

Full write-up: [reports/model_report.md](reports/model_report.md).

## Limitations

- Single train/test split, no hyperparameter tuning.
- Impurity-based importances are not causal and favour continuous features.
- Only about a quarter of customers churn, so accuracy alone is misleading (always predicting "no churn" scores about 73.5%).

## Conclusion

The forest separates churners from stayers reasonably well (ROC-AUC 0.81). Tenure, charges and a month-to-month contract drive the predictions, which matches the intuition that new, high-bill, flexible-contract customers leave most. Next step: tune with cross-validation and compare against gradient boosting.
