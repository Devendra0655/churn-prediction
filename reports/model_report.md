# Customer Churn Model Report

## Data

- 7,043 customers and 21 columns; 22 duplicate rows removed, leaving 7,021.
- Churn rate: 26.4%. 11 blank TotalCharges values were imputed with the median.

## Model

RandomForestClassifier (300 trees, class_weight=balanced) after median/standard-scaling for numbers and most-frequent/one-hot encoding for categories. Stratified 80%/20% split, random_state 42.

## Performance on the test set

| Metric | Score |
|---|---:|
| Accuracy | 0.7687 |
| Precision | 0.5580 |
| Recall | 0.6075 |
| F1 | 0.5817 |
| ROC-AUC | 0.8148 |
| Balanced accuracy | 0.7171 |

Confusion matrix: TN 854, FP 179, FN 146, TP 226.

Always predicting the majority class would score 0.7352 accuracy, so accuracy alone says little; recall (60.8%) shows how many churners are caught and precision (55.8%) how many alerts are correct.

## Top features

![Feature importance](feature_importance.png)

| Feature | Importance |
|---|---:|
| TotalCharges | 0.1431 |
| tenure | 0.1296 |
| MonthlyCharges | 0.1218 |
| Contract_Month-to-month | 0.0695 |
| OnlineSecurity_No | 0.0363 |

## Limitations

- The model is evaluated on a single stratified split, so the scores carry some sampling noise.
- Importances measure how much a feature helps the forest split, not why customers leave, and they favour continuous features.
- Hyperparameters were not tuned; cross-validated tuning is the natural next step.
