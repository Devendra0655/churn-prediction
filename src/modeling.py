import pandas as pd
from sklearn import metrics as skm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_pipeline(config: dict, numeric: list[str], categorical: list[str]) -> Pipeline:
    """Build the preprocessing pipeline followed by a RandomForestClassifier."""
    numeric_steps = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer(
        [("num", numeric_steps, numeric), ("cat", categorical_steps, categorical)],
        verbose_feature_names_out=False,
    )
    forest = RandomForestClassifier(random_state=config["random_state"], **config["model"])
    return Pipeline([("preprocess", preprocess), ("model", forest)])


def evaluate(actual: pd.Series, predicted: pd.Series, probability: pd.Series) -> dict[str, float]:
    """Compute classification metrics and confusion matrix counts."""
    tn, fp, fn, tp = skm.confusion_matrix(actual, predicted).ravel()
    return {
        "Accuracy": skm.accuracy_score(actual, predicted),
        "Precision": skm.precision_score(actual, predicted),
        "Recall": skm.recall_score(actual, predicted),
        "F1": skm.f1_score(actual, predicted),
        "ROC-AUC": skm.roc_auc_score(actual, probability),
        "Balanced accuracy": skm.balanced_accuracy_score(actual, predicted),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def feature_importances(model: Pipeline) -> pd.Series:
    """Return the forest's feature importances sorted from largest to smallest."""
    names = model.named_steps["preprocess"].get_feature_names_out()
    return pd.Series(model.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False)
