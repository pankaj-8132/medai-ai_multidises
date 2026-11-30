"""CNN (ResNet18 transfer learning) for chest images.
Usage:  python -m ml.train_cnn pneumonia --epochs 5 --max 1500     (or:  python -m ml.train_cnn all)
Needs: pip install torch torchvision   (GPU used automatically if available)
Images: data/images/<task>/<class>/*.jpg . Saves models/image_<task>_cnn.pt + artifacts/models/image_<task>_cnn/report.json
Pipeline: grayscale->3ch, resize 224, light augmentation, class-weighted loss, best-val checkpoint, temperature-scaled probabilities."""
import argparse, copy, json, random, datetime as dt
import numpy as np, torch, torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T
from .config import ARTIFACTS, MODELS_DIR
from .imagedata import cap, collect, make_splits
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EVAL_TF = T.Compose([T.Resize((224, 224)), T.Grayscale(3), T.ToTensor(), NORM])
TRAIN_TF = T.Compose([T.Resize((240, 240)), T.RandomCrop(224), T.RandomRotation(7), T.ColorJitter(.2, .2), T.Grayscale(3), T.ToTensor(), NORM])

class DS(Dataset):
    def __init__(s, items, tf): s.items, s.tf = items, tf
    def __len__(s): return len(s.items)
    def __getitem__(s, i): p, y = s.items[i]; return s.tf(Image.open(p).convert("L")), y

def logits_of(model, loader, dev):
    model.eval(); L, Y = [], []
    with torch.no_grad():
        for x, y in loader: L.append(model(x.to(dev)).cpu()); Y.append(y)
    return torch.cat(L), torch.cat(Y)

def run(task, epochs, mx, batch):
    random.seed(42); torch.manual_seed(42); dev = "cuda" if torch.cuda.is_available() else "cpu"
    items = collect(task)
    if len(items) < 40: print(f"[{task}] need images in data\\images\\{task}\\<class>\\ (found {len(items)}). Skipping."); return
    tr, va, te = make_splits(items); tr, va, te = cap(tr, mx), cap(va, mx // 4 if mx else 0), te
    classes = sorted({l for _, l in tr + va + te}); enc = lambda it: [(p, classes.index(l)) for p, l in it]; tr, va, te = enc(tr), enc(va), enc(te)
    print(f"[{task}] device {dev}  classes {classes}  train {len(tr)}  val {len(va)}  test {len(te)}"); a = argparse.Namespace(task=task, epochs=epochs, batch=batch)
    mk = lambda it, tf, sh: DataLoader(DS(it, tf), batch_size=a.batch, shuffle=sh, num_workers=0)
    ltr, lva, lte = mk(tr, TRAIN_TF, True), mk(va, EVAL_TF, False), mk(te, EVAL_TF, False)
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT); model.fc = nn.Linear(512, len(classes)); model.to(dev)
    cnt = np.bincount([i[1] for i in tr], minlength=len(classes)); w = torch.tensor(len(tr) / (len(classes) * cnt), dtype=torch.float32).to(dev)
    crit, opt = nn.CrossEntropyLoss(weight=w), torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4); best, best_loss = None, 9e9
    for ep in range(a.epochs):
        model.train(); tot = 0
        for x, y in ltr:
            x, y = x.to(dev), y.to(dev); opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step(); tot += loss.item() * len(y)
        L, Y = logits_of(model, lva, dev); vl = nn.functional.cross_entropy(L, Y).item(); acc = (L.argmax(1) == Y).float().mean().item()
        print(f"epoch {ep+1}/{a.epochs}  train_loss {tot/len(tr):.3f}  val_loss {vl:.3f}  val_acc {acc:.3f}")
        if vl < best_loss: best_loss, best = vl, copy.deepcopy(model.state_dict())
    model.load_state_dict(best); L, Y = logits_of(model, lva, dev)
    T_ = nn.Parameter(torch.ones(1)); o = torch.optim.LBFGS([T_], lr=.1, max_iter=60)
    def closure(): o.zero_grad(); l = nn.functional.cross_entropy(L / T_, Y); l.backward(); return l
    o.step(closure); temp = float(T_.item()); print("temperature", round(temp, 3))
    L, Y = logits_of(model, lte, dev); P = torch.softmax(L / temp, 1).numpy(); y = Y.numpy(); pred = P.argmax(1)
    auc = roc_auc_score(y, P[:, 1]) if len(classes) == 2 else roc_auc_score(y, P, multi_class="ovr")
    rep = classification_report(y, pred, target_names=classes, output_dict=True, zero_division=0)
    m = dict(roc_auc=round(float(auc), 4), accuracy=round(float((pred == y).mean()), 4), report=rep, confusion=confusion_matrix(y, pred).tolist()); print({k: v for k, v in m.items() if k not in ("report", "confusion")})
    MODELS_DIR.mkdir(exist_ok=True); torch.save(dict(state=model.cpu().state_dict(), classes=classes, temperature=temp, metrics=m, trained_at=dt.datetime.now().isoformat(timespec="seconds"), n_images=len(tr) + len(va) + len(te)), MODELS_DIR / f"image_{a.task}_cnn.pt")
    d = ARTIFACTS / "models" / f"image_{a.task}_cnn"; d.mkdir(parents=True, exist_ok=True); (d / "report.json").write_text(json.dumps(m, indent=2)); print("saved models/image_%s_cnn.pt" % a.task)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("task", help="pneumonia | tuberculosis | lung_cancer | all"); ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max", type=int, default=0, help="max training images per class (0 = all)"); ap.add_argument("--batch", type=int, default=32); a = ap.parse_args()
    for t in (["pneumonia", "tuberculosis", "lung_cancer"] if a.task == "all" else [a.task]): run(t, a.epochs, a.max, a.batch)

if __name__ == "__main__": main()
