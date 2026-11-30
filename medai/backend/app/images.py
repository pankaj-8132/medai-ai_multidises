"""Image inference. Prefers the CNN (models/image_<task>_cnn.pt) if present and torch is installed; else the classical model (.pkl)."""
import io, sys
import joblib, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml.config import IMAGE_TASKS, MODELS_DIR
_CNN = {}
NOTE = "Screening aid from a trained model, not a diagnosis. Chest imaging must be read by a radiologist."

def status():
    out = {}
    for t, l in IMAGE_TASKS.items():
        cnn, pkl = (MODELS_DIR / f"image_{t}_cnn.pt").exists(), (MODELS_DIR / f"image_{t}.pkl").exists()
        out[t] = dict(label=l, trained=cnn or pkl, engine="cnn" if cnn else "classical" if pkl else None)
    return out

def _cnn(task, data):
    import torch; from PIL import Image; from torchvision import models, transforms as T
    if task not in _CNN:
        ck = torch.load(MODELS_DIR / f"image_{task}_cnn.pt", map_location="cpu"); m = models.resnet18(); m.fc = torch.nn.Linear(512, len(ck["classes"])); m.load_state_dict(ck["state"]); m.eval(); _CNN[task] = (m, ck)
    m, ck = _CNN[task]
    try: img = Image.open(io.BytesIO(data)).convert("L")
    except Exception: raise ValueError("Not a readable image")
    tf = T.Compose([T.Resize((224, 224)), T.Grayscale(3), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    with torch.no_grad(): pr = torch.softmax(m(tf(img).unsqueeze(0)) / ck["temperature"], 1)[0].numpy()
    return pr, ck["classes"], "resnet18 (CNN)", ck["metrics"]["roc_auc"]

def _classical(task, data):
    import cv2; from ml.train_images import features
    b = joblib.load(MODELS_DIR / f"image_{task}.pkl"); g = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None: raise ValueError("Not a readable image")
    return b["model"].predict_proba(features(g).reshape(1, -1))[0], [str(c) for c in b["classes"]], f"{b['model_type']} (classical)", b["metrics"]["roc_auc"]

def predict(task, data: bytes):
    cnn, pkl = (MODELS_DIR / f"image_{task}_cnn.pt").exists(), (MODELS_DIR / f"image_{task}.pkl").exists()
    if not (cnn or pkl): raise FileNotFoundError(f"No trained model for {task}. Paste images into data/images/{task}/<class>/ and run: python -m ml.train_cnn {task}  (or python -m ml.train_images {task})")
    try: pr, classes, name, auc = _cnn(task, data) if cnn else _classical(task, data)
    except ImportError:
        if not pkl: raise FileNotFoundError("CNN model found but PyTorch is not installed. Run: pip install torch torchvision")
        pr, classes, name, auc = _classical(task, data)
    order = np.argsort(-pr)
    return dict(task=task, predictions=[dict(label=str(classes[i]), probability=round(float(pr[i]), 3)) for i in order], model=name, test_auc=auc, note=NOTE)
