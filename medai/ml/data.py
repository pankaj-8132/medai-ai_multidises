"""Step 1 - loading, validation and cleaning. Every decision is logged so it can be reported."""
import numpy as np, pandas as pd
from .config import DATASETS, DATA_DIR

def load(name: str):
    cfg = DATASETS[name]; log = []
    raw = pd.read_csv(DATA_DIR / cfg["file"], encoding="utf-8-sig"); raw.columns = [c.strip() for c in raw.columns]
    df = raw.drop(columns=[c for c in cfg.get("drop", []) if c in raw.columns]).copy()
    for c in df.columns:  # kidney file has stray tabs/spaces and '?' placeholders
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(object).map(lambda v: np.nan if pd.isna(v) or str(v).strip() in ("", "?", "nan") else str(v).strip())
    for c in cfg["numeric"]:
        df[c] = pd.to_numeric(df[c], errors="coerce"); log.append(f"{c}: coerced text to numeric (invalid -> missing)")
    for c in cfg["zero_as_nan"]:
        n = int((df[c] == 0).sum()); df[c] = df[c].replace(0, np.nan)
        log.append(f"{c}: {n} physiologically impossible zeros set to missing (row kept, imputed later)")
    n0 = len(df); df = df.drop_duplicates(); log.append(f"duplicates removed: {n0 - len(df)}")
    y = df.pop(cfg["target"]); y = (y == cfg["positive"]).astype(int)
    log.append("missing values are NOT dropped; they are median/mode imputed inside the sklearn Pipeline (fit on train folds only, no leakage)")
    return raw, df.reset_index(drop=True), y.reset_index(drop=True), log
