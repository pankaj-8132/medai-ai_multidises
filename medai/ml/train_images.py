"""Classical image models (no PyTorch needed):  python -m ml.train_images [pneumonia tuberculosis lung_cancer]
grayscale -> CLAHE -> 128px -> HOG + intensity histogram -> scaler -> LogReg / HistGB (CV) -> sigmoid calibration -> models/image_<task>.pkl"""
import sys, json, datetime as dt, joblib, numpy as np
import cv2
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .config import ARTIFACTS, MODELS_DIR
from .imagedata import collect, make_splits
_hog = cv2.HOGDescriptor((128, 128), (32, 32), (16, 16), (16, 16), 9)

def features(gray):
    g = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.resize(gray, (128, 128)))
    return np.concatenate([_hog.compute(g).ravel(), cv2.calcHist([g], [0], None, [32], [0, 256]).ravel() / g.size])

def load(items):
    X, y = [], []
    for p, l in items:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is not None: X.append(features(g)); y.append(l)
    return np.array(X), np.array(y)

def train(task):
    items = collect(task)
    if len(items) < 20: raise SystemExit(f"[{task}] need images in data\\images\\{task}\\<class>\\ (found {len(items)}).")
    tr, va, te = make_splits(items); print(f"[{task}] train {len(tr)}  val {len(va)}  test {len(te)}")
    Xtr, ytr = load(tr + va); Xte, yte = load(te); classes = sorted(set(ytr)); print("classes:", {c: int((ytr == c).sum()) for c in classes})
    cands = {"logreg": LogisticRegression(max_iter=2000, class_weight="balanced", C=.05), "hist_gb": HistGradientBoostingClassifier(random_state=42)}
    cv = {n: float(cross_val_score(make_pipeline(StandardScaler(), e), Xtr, ytr, cv=3, scoring="balanced_accuracy").mean()) for n, e in cands.items()}; best = max(cv, key=cv.get); print("CV balanced accuracy:", cv, "-> best:", best)
    model = CalibratedClassifierCV(make_pipeline(StandardScaler(), cands[best]), method="sigmoid", cv=3).fit(Xtr, ytr)
    pred, proba = model.predict(Xte), model.predict_proba(Xte); rep = classification_report(yte, pred, output_dict=True, zero_division=0)
    auc = float(roc_auc_score(yte, proba[:, 1])) if len(classes) == 2 else float(roc_auc_score(yte, proba, multi_class="ovr", labels=list(model.classes_)))
    m = dict(roc_auc=round(auc, 4), accuracy=round(rep["accuracy"], 4), report=rep, confusion=confusion_matrix(yte, pred, labels=list(model.classes_)).tolist()); print("TEST", {k: v for k, v in m.items() if k not in ("report", "confusion")})
    d = ARTIFACTS / "models" / f"image_{task}"; d.mkdir(parents=True, exist_ok=True); (d / "report.json").write_text(json.dumps(dict(cv=cv, best=best, metrics=m), indent=2))
    MODELS_DIR.mkdir(exist_ok=True); joblib.dump(dict(task=task, model=model, classes=list(model.classes_), model_type=best, metrics=m, trained_at=dt.datetime.now().isoformat(timespec="seconds"), n_images=len(ytr) + len(yte)), MODELS_DIR / f"image_{task}.pkl"); print(f"saved models/image_{task}.pkl")

if __name__ == "__main__":
    for t in sys.argv[1:] or ["pneumonia", "tuberculosis", "lung_cancer"]:
        try: train(t)
        except SystemExit as e: print(e)
