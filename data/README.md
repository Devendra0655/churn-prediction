# Dataset

Download the **Telco Customer Churn** dataset (IBM sample data) and save it as `data/Telco-Customer-Churn.csv`.

- Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn (a free Kaggle login is required). The file inside is named `WA_Fn-UseC_-Telco-Customer-Churn.csv`; rename it to `Telco-Customer-Churn.csv`.
- No-login mirror of the same file: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv (open it and use **Save as**, or run the command below).
- Target: `Churn` (Yes / No)
- Expected shape: 7,043 rows, 21 columns
- Columns: customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges, Churn

PowerShell download:

```
Invoke-WebRequest https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv -OutFile data\Telco-Customer-Churn.csv
```

Quick check (expected `(7043, 21)`):

```
python -c "import pandas as pd; print(pd.read_csv('data/Telco-Customer-Churn.csv').shape)"
```

The CSV is listed in `.gitignore` and is not committed.
