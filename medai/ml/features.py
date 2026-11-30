"""Step 3 - clinically motivated feature engineering as a sklearn transformer (travels inside the pickle)."""
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from .config import DATASETS, AGE_BINS, AGE_LABELS, BMI_BINS, BMI_LABELS

def _cat(v):
    if pd.isna(v): return np.nan
    return str(int(v)) if isinstance(v, (int, float, np.number)) and float(v).is_integer() else str(v)

def _div(a, b): return (a / b.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)

class Engineer(BaseEstimator, TransformerMixin):
    def __init__(self, name="diabetes"): self.name = name
    def fit(self, X, y=None): return self
    def transform(self, X):
        X = pd.DataFrame(X).copy(); cfg = DATASETS[self.name]
        for c in cfg["cat_cast"]: X[c] = X[c].map(_cat).astype(object)
        for c in X.columns:
            if c not in cfg["cat_cast"] and not pd.api.types.is_numeric_dtype(X[c]): X[c] = X[c].astype(object)
        age = pd.to_numeric(X[cfg["age"]], errors="coerce")
        X["age_group"] = pd.cut(age, AGE_BINS, labels=AGE_LABELS).astype(object)
        if self.name == "diabetes":
            X["bmi_class"] = pd.cut(X["BMI"], BMI_BINS, labels=BMI_LABELS).astype(object)
            X["glucose_x_bmi"] = X["Glucose"] * X["BMI"] / 100
            X["insulin_glucose_ratio"] = _div(X["Insulin"], X["Glucose"])
            X["age_x_bmi"] = X["Age"] * X["BMI"] / 100
        elif self.name == "heart":
            X["hr_pct_of_max"] = _div(X["thalach"], 220 - X["age"])
            X["chol_per_age"] = _div(X["chol"], X["age"])
            X["bp_x_age"] = X["trestbps"] * X["age"] / 100
            X["st_per_hr"] = _div(X["oldpeak"], X["thalach"])
        elif self.name == "kidney":
            X["urea_creatinine_ratio"] = _div(X["bu"], X["sc"])
            X["hemo_pcv_ratio"] = _div(X["hemo"], X["pcv"])
            X["glucose_x_age"] = X["bgr"] * X["age"] / 100
        return X
