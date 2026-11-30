"""Step 2 - reusable EDA: summary json + plots saved to artifacts/eda/<dataset>/."""
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from .config import ARTIFACTS
sns.set_theme(style="whitegrid", palette="crest")

def summarize(raw, X, y, log):
    num = X.select_dtypes("number").columns
    out = {"raw_shape": list(raw.shape), "clean_shape": list(X.shape), "columns": list(X.columns), "dtypes": {c: str(t) for c, t in X.dtypes.items()},
           "missing": {c: int(v) for c, v in X.isna().sum().items() if v}, "missing_pct": {c: round(float(v) * 100, 1) for c, v in X.isna().mean().items() if v},
           "raw_duplicates": int(raw.duplicated().sum()), "unique_values": {c: int(X[c].nunique()) for c in X.columns},
           "target_distribution": {str(k): int(v) for k, v in y.value_counts().items()}, "cleaning_log": log}
    q1, q3 = X[num].quantile(.25), X[num].quantile(.75); iqr = q3 - q1
    out["outliers_iqr"] = {c: int(((X[c] < q1[c] - 1.5 * iqr[c]) | (X[c] > q3[c] + 1.5 * iqr[c])).sum()) for c in num}
    return out

def run_eda(name, raw, X, y, log):
    d = ARTIFACTS / "eda" / name; d.mkdir(parents=True, exist_ok=True)
    s = summarize(raw, X, y, log); (d / "summary.json").write_text(json.dumps(s, indent=2))
    num = list(X.select_dtypes("number").columns); cat = [c for c in X.columns if c not in num]; df = X.assign(target=y)
    def save(fig, n): fig.tight_layout(); fig.savefig(d / n, dpi=110); plt.close(fig)
    f, a = plt.subplots(figsize=(4.5, 3.5)); sns.countplot(x=y, ax=a); a.set_title("Target distribution"); save(f, "target_distribution.png")
    miss = X.isna().mean().sort_values(ascending=False); miss = miss[miss > 0]
    if len(miss): f, a = plt.subplots(figsize=(6, .3 * len(miss) + 1.5)); sns.barplot(x=miss.values * 100, y=miss.index, ax=a); a.set_xlabel("% missing"); a.set_title("Missing values"); save(f, "missing_values.png")
    def grid(cols, fn, fname, title):
        if not cols: return
        n = len(cols); c = 4; r = int(np.ceil(n / c)); f, axs = plt.subplots(r, c, figsize=(3.4 * c, 2.8 * r)); axs = np.array(axs).reshape(-1)
        for ax, col in zip(axs, cols): fn(ax, col); ax.set_title(col, fontsize=9); ax.set_xlabel(""); ax.set_ylabel("")
        for ax in axs[n:]: ax.axis("off")
        f.suptitle(title); save(f, fname)
    grid(num, lambda ax, c: sns.histplot(df[c].dropna(), kde=True, ax=ax), "histograms_kde.png", "Feature distributions (histogram + KDE)")
    grid(num, lambda ax, c: sns.boxplot(data=df, x="target", y=c, ax=ax), "boxplots_vs_target.png", "Disease vs feature (boxplots)")
    grid(cat[:12], lambda ax, c: sns.countplot(data=df, x=c, hue="target", ax=ax, legend=False), "categorical_vs_target.png", "Categorical features by outcome")
    f, a = plt.subplots(figsize=(max(6, .55 * len(num)), max(5, .5 * len(num)))); sns.heatmap(df[num + ["target"]].corr(), cmap="vlag", center=0, annot=len(num) < 14, fmt=".2f", ax=a); a.set_title("Correlation matrix"); save(f, "correlation_matrix.png")
    top = df[num + ["target"]].corr()["target"].drop("target").abs().sort_values(ascending=False).index[:4].tolist()
    g = sns.pairplot(df[top + ["target"]].dropna(), hue="target", corner=True, plot_kws=dict(s=14, alpha=.6)); g.savefig(d / "pairplot_top_features.png", dpi=90); plt.close("all")
    return s
