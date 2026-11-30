"""Inference service shared by the API: schema, predict, what-if, risk levels, data quality, doctor questions."""
import joblib, numpy as np, pandas as pd
from .config import DATASETS, MODELS_DIR
from .explain import occlusion
_CACHE = {}
DISCLAIMER = "This AI-generated result is for decision support and educational purposes only and must be reviewed by a qualified healthcare professional."

def bundle(name):
    if name not in _CACHE:
        p = MODELS_DIR / f"{name}_model.pkl"
        if not p.exists(): raise FileNotFoundError(f"Model '{name}' not trained yet. Run: python -m ml.train {name}")
        _CACHE[name] = joblib.load(p)
    return _CACHE[name]

def available(): return [n for n in DATASETS if (MODELS_DIR / f"{n}_model.pkl").exists()]

def schema():
    out = {}
    for n in available():
        b = bundle(n); out[n] = dict(title=b["title"], fields=b["fields"], version=b["version"], model_type=b["model_type"], metrics={k: v for k, v in b["metrics"].items() if k != "confusion"}, why=b["why"], n_samples=b["n_samples"])
    return out

def _frame(b, inputs):
    row = {}
    for f in b["fields"]:
        v = inputs.get(f["name"]); ok = v is not None and v != ""
        if f["type"] == "number": row[f["name"]] = float(v) if ok else np.nan
        else: row[f["name"]] = (v if ok else np.nan)
    df = pd.DataFrame([row])
    for f in b["fields"]:  # align select dtypes with training (heart codes are numeric; kidney urea codes numeric al/su)
        if f["type"] == "select" and isinstance(f["options"][0][0], (int, float)): df[f["name"]] = pd.to_numeric(df[f["name"]], errors="coerce")
    return df[b["features"]]

def level(score, thr): return "High" if score >= thr else "Moderate" if score >= thr * 0.5 else "Low"

def validate(b, inputs):
    errs = []
    for f in b["fields"]:
        v = inputs.get(f["name"])
        if f["type"] == "number" and v not in (None, ""):
            try: x = float(v)
            except (TypeError, ValueError): errs.append(f"{f['label']} must be a number"); continue
            if not (f["min"] <= x <= f["max"]): errs.append(f"{f['label']} {x} is outside the plausible range {f['min']}-{f['max']}")
    return errs

def predict(name, inputs):
    b = bundle(name); errs = validate(b, inputs)
    if errs: raise ValueError("; ".join(errs))
    df = _frame(b, inputs); score = float(b["model"].proba(df)[0]); lv = level(score, b["threshold"])
    contrib = occlusion(b["model"], df, b["baseline"])
    given = [f["name"] for f in b["fields"] if not pd.isna(df[f["name"]].iloc[0])]; missing = [f for f in b["fields"] if f["name"] not in given]
    imp = list(b["importance"])[:5]
    return dict(disease=name, title=b["title"], risk_score=round(score, 3), risk_level=lv, threshold=round(b["threshold"], 3), screen_positive=score >= b["threshold"],
                contributions=contrib, data_quality=dict(completeness=round(len(given) / len(b["fields"]), 2), missing=[dict(name=f["name"], label=f["label"], important=f["name"] in imp) for f in missing]),
                model=dict(type=b["model_type"], version=b["version"], auc=b["metrics"]["roc_auc"], recall=b["metrics"]["recall"], brier=b["metrics"]["brier"]),
                doctor_questions=doctor_questions(b["title"], lv, contrib, missing), disclaimer=DISCLAIMER,
                note="Contributions describe how the model scored this input, not causes. A calibrated probability is not a guaranteed real-world risk.")

def whatif(name, inputs, changes):
    b = bundle(name); base = predict(name, inputs); mod = {**inputs, **changes}; new = predict(name, mod)
    return dict(baseline=base["risk_score"], hypothetical=new["risk_score"], delta_points=round((new["risk_score"] - base["risk_score"]) * 100, 1), level=new["risk_level"],
                note="Model-estimated risk under hypothetical feature changes; not a prediction of medical outcome.")

def doctor_questions(title, lv, contrib, missing):
    q = [f"My screening for {title.lower()} came out '{lv}'. What follow-up, if any, is appropriate for me?"]
    for c in contrib[:2]:
        if c["contribution"] > 0: q.append(f"My {c['feature']} ({c['value']}) pushed the estimate up. Is this value a concern for me?")
    if missing: q.append(f"Would tests for {', '.join(f['label'] for f in missing[:3])} add useful information?")
    q.append("Should my current medicines be reviewed alongside these results?"); return q
