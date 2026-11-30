"""Train every disease model: python -m ml.train [diabetes heart kidney]
split -> CV compare -> tune -> out-of-fold calibration -> threshold (F2) -> test evaluation -> fairness -> pickle."""
import sys, json, time, datetime as dt, joblib, numpy as np
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, fbeta_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from .config import ARTIFACTS, DATASETS, MODELS_DIR
from .data import load
from .eda import run_eda
from .evaluate import fairness, metrics, perm_importance, plots
from .explain import baseline_of
from .model import CalibratedModel, GRIDS, build, make_models

def train(name, seed=42):
    cfg = DATASETS[name]; t0 = time.time(); print(f"\n=== {name} ===")
    raw, X, y, log = load(name); eda = run_eda(name, raw, X, y, log); print("EDA saved; cleaning:", *log, sep="\n  - ")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=seed)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed); comp = {}
    for n, est in make_models(seed).items():
        p = cross_val_predict(build(name, est), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        comp[n] = dict(cv_auc=round(roc_auc_score(ytr, p), 4), cv_f1=round(f1_score(ytr, p >= .5), 4), cv_recall=round(recall_score(ytr, p >= .5), 4))
        print(f"  {n:14s} {comp[n]}")
    best = max(comp, key=lambda k: comp[k]["cv_auc"]); est = make_models(seed)[best]
    if best in GRIDS:
        s = RandomizedSearchCV(build(name, est), GRIDS[best], n_iter=8, cv=3, scoring="roc_auc", random_state=seed, n_jobs=1).fit(Xtr, ytr)
        pipe = s.best_estimator_; tuned = {k.replace("model__", ""): v for k, v in s.best_params_.items()}; print("  tuned", best, tuned, round(s.best_score_, 4))
    else: pipe, tuned = build(name, est), {}
    oof = cross_val_predict(clone(pipe), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    model = CalibratedModel(clone(pipe).fit(Xtr, ytr), oof, ytr)
    oof_cal = model.cal.predict_proba(np.log(np.clip(oof, 1e-6, 1 - 1e-6) / (1 - np.clip(oof, 1e-6, 1 - 1e-6))).reshape(-1, 1))[:, 1]
    grid = np.arange(.05, .95, .01); f1s = np.array([f1_score(ytr, oof_cal >= t) for t in grid]); rec = np.array([recall_score(ytr, oof_cal >= t) for t in grid])
    ok = rec >= .80; thr = float(grid[int(np.argmax(np.where(ok, f1s, -1)))] if ok.any() else grid[int(np.argmax(f1s))])  # best F1 with sensitivity >= 80% (screening)
    p_raw, p_cal = model.raw(Xte), model.proba(Xte); m = metrics(yte, p_cal, thr); m["brier_uncalibrated"] = round(brier_score_loss(yte, p_raw), 4)
    print("  TEST", {k: v for k, v in m.items() if k != "confusion"})
    imp = perm_importance(model.proba, Xte, yte); fair = fairness(Xte, yte, p_cal, thr, cfg["age"], cfg["sex"])
    d = ARTIFACTS / "models" / name; plots(d, name, yte, p_raw, p_cal, thr, comp, imp)
    report = dict(name=name, title=cfg["title"], best_model=best, tuned_params=tuned, comparison=comp, test_metrics=m, importance=imp, fairness=fair, eda=eda, why=cfg["why"])
    (d / "report.json").write_text(json.dumps(report, indent=2, default=str))
    ver = dt.datetime.now().strftime("%Y%m%d-%H%M")
    bundle = dict(name=name, title=cfg["title"], version=ver, model_type=best, model=model, threshold=thr, features=list(X.columns), fields=cfg["fields"],
                  baseline=baseline_of(Xtr), metrics=m, importance=imp, dataset=cfg["file"], n_samples=len(X), why=cfg["why"], trained_at=dt.datetime.now().isoformat(timespec="seconds"))
    MODELS_DIR.mkdir(exist_ok=True); joblib.dump(bundle, MODELS_DIR / f"{name}_model.pkl")
    reg = MODELS_DIR / "registry.json"; r = {x["name"]: x for x in json.loads(reg.read_text())} if reg.exists() else {}
    r[name] = dict(name=name, version=ver, model_type=best, metrics={k: v for k, v in m.items() if k != "confusion"}, dataset=cfg["file"], path=f"{name}_model.pkl")
    reg.write_text(json.dumps(list(r.values()), indent=2)); print(f"  saved models/{name}_model.pkl in {time.time() - t0:.0f}s")

if __name__ == "__main__":
    for n in (sys.argv[1:] or DATASETS): train(n)
