"""Make sure usable models exist: retrain if a .pkl is missing or was built with an incompatible scikit-learn."""
import warnings, joblib
from .config import DATASETS, MODELS_DIR
from .train import train
warnings.filterwarnings("ignore")
for n in DATASETS:
    p = MODELS_DIR / f"{n}_model.pkl"
    try: joblib.load(p)
    except Exception as e:
        print(f"[ensure] retraining {n} ({type(e).__name__})"); train(n)
print("[ensure] models ready")
