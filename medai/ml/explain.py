"""Local explanations by occlusion: how much does the calibrated risk change when ONE input is replaced by its
training baseline (median/mode)? Model-agnostic and offline. Describes the model, NOT causal effects."""
import pandas as pd

def baseline_of(X):
    return {c: (float(X[c].median()) if pd.api.types.is_numeric_dtype(X[c]) else X[c].mode().iloc[0]) for c in X.columns}

def occlusion(model, row: pd.DataFrame, baseline: dict, top=8):
    p0 = float(model.proba(row)[0]); out = []
    for c in row.columns:
        if pd.isna(row[c].iloc[0]): continue
        r2 = row.copy(); r2[c] = baseline[c]; out.append({"feature": c, "value": row[c].iloc[0].item() if hasattr(row[c].iloc[0], "item") else row[c].iloc[0],
                                                          "baseline": baseline[c], "contribution": round(p0 - float(model.proba(r2)[0]), 4)})
    return sorted(out, key=lambda d: -abs(d["contribution"]))[:top]
