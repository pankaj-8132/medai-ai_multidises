"""Finds images under data/images/<task>/ and builds train/val/test splits.
Layouts supported:
  <task>/train/<class>/*.jpg , <task>/valid/<class>/*.jpg , <task>/test/<class>/*.jpg   (your own splits are respected)
  <task>/<class>/*.jpg                                                                  (random stratified split)
Class-folder names are normalised (lower-case; metadata such as '_left.hilum_T2_N2_M0_IIIa' is dropped) so train and valid
folders with slightly different names map to the same label."""
import random, re
from pathlib import Path
from sklearn.model_selection import train_test_split
from .config import DATA_DIR
EXT = {".jpg", ".jpeg", ".png", ".bmp"}; SPLITS = {"train": "train", "training": "train", "valid": "val", "val": "val", "validation": "val", "test": "test", "testing": "test"}

def norm_label(name: str) -> str: return re.sub(r"_(left|right|[tT]\d).*$", "", name.strip()).lower()

def collect(task: str):
    root = DATA_DIR / "images" / task; items = []
    for p in root.rglob("*"):
        if p.suffix.lower() not in EXT: continue
        rel = p.relative_to(root).parts[:-1]
        if not rel: continue
        split = next((SPLITS[x.lower()] for x in rel if x.lower() in SPLITS), None)
        cls = next((x for x in reversed(rel) if x.lower() not in SPLITS), None)
        if cls: items.append((p, norm_label(cls), split))
    return items

def make_splits(items, seed=42):
    """returns (train, val, test) lists of (path, label)."""
    by = {s: [(p, l) for p, l, sp in items if sp == s] for s in ("train", "val", "test")}; rest = [(p, l) for p, l, sp in items if sp is None]
    if rest and not any(by.values()):
        y = [l for _, l in rest]; tr, te = train_test_split(rest, test_size=.2, stratify=y, random_state=seed); by["train"], by["test"] = tr, te
    if by["train"] and not by["val"]:
        tr, va = train_test_split(by["train"], test_size=.12, stratify=[l for _, l in by["train"]], random_state=seed); by["train"], by["val"] = tr, va
    if not by["test"]: raise SystemExit("No test images found (need a test folder, or put classes directly under the task folder).")
    return by["train"], by["val"], by["test"]

def cap(items, per_class, seed=42):
    if not per_class: return items
    random.Random(seed).shuffle(items); n, out = {}, []
    for it in items:
        if n.get(it[1], 0) < per_class: n[it[1]] = n.get(it[1], 0) + 1; out.append(it)
    return out
