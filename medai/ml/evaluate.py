"""Step 5 - metrics, fairness, permutation importance and evaluation plots."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.calibration import calibration_curve
from .config import AGE_BINS, AGE_LABELS

def metrics(y, p, thr):
    pred = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    r = lambda v: round(float(v), 4)
    return dict(accuracy=r(accuracy_score(y, pred)), precision=r(precision_score(y, pred, zero_division=0)), recall=r(recall_score(y, pred)),
                specificity=r(tn / max(tn + fp, 1)), f1=r(f1_score(y, pred)), roc_auc=r(roc_auc_score(y, p)), pr_auc=r(average_precision_score(y, p)),
                brier=r(brier_score_loss(y, p)), threshold=r(thr), confusion=[[int(tn), int(fp)], [int(fn), int(tp)]])

def fairness(X, y, p, thr, age_col, sex_col):
    groups = {"age_group": pd.cut(X[age_col], AGE_BINS, labels=AGE_LABELS).astype(str)}
    if sex_col: groups["sex"] = X[sex_col].astype(str)
    rows = []
    for gname, g in groups.items():
        g = g.fillna("missing").astype(str)
        for val in sorted(g.unique()):
            m = (g == val).values; yy, pp = y.values[m], (p[m] >= thr).astype(int)
            if len(yy) < 8: continue
            tn, fp, fn, tp = confusion_matrix(yy, pp, labels=[0, 1]).ravel()
            rows.append(dict(group=gname, value=val, n=int(m.sum()), accuracy=round(float((yy == pp).mean()), 3),
                             recall=round(tp / max(tp + fn, 1), 3), fpr=round(fp / max(fp + tn, 1), 3), fnr=round(fn / max(fn + tp, 1), 3)))
    return rows

def perm_importance(proba_fn, X, y, repeats=8, seed=0):
    rng = np.random.default_rng(seed); base = roc_auc_score(y, proba_fn(X)); out = {}
    for c in X.columns:
        drops = []
        for _ in range(repeats):
            Xp = X.copy(); Xp[c] = rng.permutation(Xp[c].values); drops.append(base - roc_auc_score(y, proba_fn(Xp)))
        out[c] = round(float(np.mean(drops)), 4)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))

def plots(d, name, y, p_raw, p_cal, thr, comp, imp):
    d.mkdir(parents=True, exist_ok=True); sns.set_theme(style="whitegrid")
    def save(f, n): f.tight_layout(); f.savefig(d / n, dpi=110); plt.close(f)
    f, a = plt.subplots(figsize=(4.5, 4)); fpr, tpr, _ = roc_curve(y, p_cal); a.plot(fpr, tpr, lw=2, label=f"AUC {roc_auc_score(y, p_cal):.3f}"); a.plot([0, 1], [0, 1], "--", c="grey")
    a.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve"); a.legend(); save(f, "roc_curve.png")
    f, a = plt.subplots(figsize=(3.8, 3.4)); sns.heatmap(confusion_matrix(y, p_cal >= thr), annot=True, fmt="d", cmap="Blues", cbar=False, ax=a); a.set(xlabel="Predicted", ylabel="Actual", title="Confusion matrix"); save(f, "confusion_matrix.png")
    f, a = plt.subplots(figsize=(4.5, 4)); bins = 5
    for lab, p in (("uncalibrated", p_raw), ("calibrated", p_cal)):
        fo, mp = calibration_curve(y, p, n_bins=bins, strategy="quantile"); a.plot(mp, fo, "o-", label=f"{lab} (Brier {brier_score_loss(y, p):.3f})")
    a.plot([0, 1], [0, 1], "--", c="grey"); a.set(xlabel="Predicted probability", ylabel="Observed frequency", title="Reliability diagram"); a.legend(); save(f, "calibration.png")
    f, a = plt.subplots(figsize=(6, 3.6)); df = pd.DataFrame(comp).T.sort_values("cv_auc"); a.barh(df.index, df["cv_auc"], color="#0E7C86"); a.set(xlim=(max(.5, df.cv_auc.min() - .05), 1), xlabel="CV ROC-AUC", title="Model comparison (5-fold, train set)"); save(f, "model_comparison.png")
    top = list(imp.items())[:12][::-1]; f, a = plt.subplots(figsize=(5.5, 4)); a.barh([k for k, _ in top], [v for _, v in top], color="#B4234B"); a.set(xlabel="AUC drop when shuffled", title="Permutation importance (test)"); save(f, "feature_importance.png")
