"""Pipeline builder + calibrated model wrapper (Platt scaling on out-of-fold probabilities)."""
import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector as sel
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from .features import Engineer

def make_models(seed=42):
    m = {"logreg": LogisticRegression(max_iter=3000, class_weight="balanced"),
         "decision_tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=seed),
         "random_forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1),
         "hist_gb": HistGradientBoostingClassifier(random_state=seed),
         "neural_net": MLPClassifier((32, 16), max_iter=1500, early_stopping=True, random_state=seed)}
    try:
        from xgboost import XGBClassifier; m["xgboost"] = XGBClassifier(n_estimators=250, max_depth=3, learning_rate=.05, eval_metric="logloss", random_state=seed)
    except Exception: pass
    try:
        from lightgbm import LGBMClassifier; m["lightgbm"] = LGBMClassifier(n_estimators=250, learning_rate=.05, verbose=-1, random_state=seed)
    except Exception: pass
    return m

GRIDS = {"logreg": {"model__C": [.01, .1, 1, 10]}, "random_forest": {"model__max_depth": [4, 6, 8, None], "model__min_samples_leaf": [1, 3, 5]},
         "hist_gb": {"model__learning_rate": [.03, .06, .1], "model__max_depth": [2, 3, 4], "model__min_samples_leaf": [10, 20]},
         "xgboost": {"model__max_depth": [2, 3, 4], "model__learning_rate": [.03, .05, .1]}, "lightgbm": {"model__num_leaves": [4, 8, 16]},
         "neural_net": {"model__alpha": [1e-4, 1e-3, 1e-2]}, "decision_tree": {"model__max_depth": [3, 4, 5, 7]}}

def build(name, est):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), sel(dtype_include="number")),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), sel(dtype_exclude="number"))])
    return Pipeline([("fe", Engineer(name)), ("pre", pre), ("model", est)])

def _logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p)).reshape(-1, 1)

class CalibratedModel:
    """pipe -> raw probability; cal -> calibrated probability."""
    def __init__(self, pipe, oof_raw, y):
        self.pipe = pipe; self.cal = LogisticRegression(C=1e4).fit(_logit(oof_raw), y)
    def raw(self, X): return self.pipe.predict_proba(X)[:, 1]
    def proba(self, X): return self.cal.predict_proba(_logit(self.raw(X)))[:, 1]
