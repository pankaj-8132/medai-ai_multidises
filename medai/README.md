# MedAI: multi-disease risk, prescription intelligence and health assistant

Educational decision-support project. **Prediction ≠ diagnosis · association ≠ causation · medicine indication ≠ confirmed disease.**
*This AI-generated result is for decision support and educational purposes only and must be reviewed by a qualified healthcare professional.*

## Run on Windows (VS Code terminal, PowerShell)
```powershell
cd medai
Set-ExecutionPolicy -Scope Process Bypass     # only if scripts are blocked
.\run_windows.ps1                              # creates .venv, installs, trains if needed, starts server
```
Open **http://localhost:8000** (app) and **http://localhost:8000/docs** (API). Pre-trained `.pkl` files are already in `models/`.

Manual: `python -m venv .venv` → `.\.venv\Scripts\Activate.ps1` → `pip install -r requirements.txt` → `python -m ml.train` → `uvicorn backend.app.main:app --reload`
Tests: `pytest backend/tests`  ·  Docker: `docker compose up --build`

## What it does
| Feature | Where |
|---|---|
| Diabetes, heart disease, CKD risk with calibrated probabilities | `ml/`, `/api/predict/{disease}` |
| Per-prediction explanation (occlusion), permutation importance, fairness table | `ml/explain.py`, `ml/evaluate.py` |
| What-if simulator, data-quality score, missing-data guidance, doctor questions | `ml/predict.py` |
| Prescription OCR + image-quality gate, medicine normalization, indications, interactions, duplicate therapy | `backend/app/ocr.py`, `meds.py` |
| Lab parser (ranges only from report) + trend analysis | `backend/app/labs.py` |
| Chest-image screening (pneumonia / TB / lung cancer) | `ml/train_images.py`, `backend/app/images.py` |
| Assistant: safety rules, context-aware answers, retrieval over `knowledge_base/` with sources | `backend/app/chat.py` |
| Dashboard, timeline, early-warning alerts, model lab, printable summary | `frontend/index.html` |

## ML workflow (per dataset, `python -m ml.train`)
1. **Load & validate** (`ml/data.py`): strip stray whitespace, `?` → missing, coerce numerics, impossible zeros (Glucose, BMI…) → missing, drop duplicates. Nothing is blindly deleted.
2. **EDA** (`ml/eda.py` → `artifacts/eda/<name>/`): summary JSON (shape, dtypes, missing, duplicates, uniques, target balance, IQR outliers) + target, missing, histogram/KDE, boxplots vs target, categorical, correlation, pairplot.
3. **Feature engineering** (`ml/features.py`): age groups, BMI class (WHO), glucose×BMI, insulin/glucose, heart-rate % of age-max, chol/age, BP×age, urea/creatinine, Hb/PCV … built inside the sklearn pipeline so it is saved in the `.pkl`. Thresholds live in `ml/config.py`.
4. **Models**: logistic regression, decision tree, random forest, hist-gradient-boosting, neural net (+ XGBoost / LightGBM if installed). Stratified 80/20 split, 5-fold CV, class weights, median/mode imputation and scaling fit on training folds only.
5. **Tuning → calibration → threshold**: randomized search on the best model; Platt calibration on out-of-fold probabilities; threshold = best F1 with ≥80% sensitivity (screening).
6. **Evaluation** (`artifacts/models/<name>/`): accuracy, precision, recall, specificity, F1, ROC-AUC, PR-AUC, Brier before/after calibration, ROC, confusion matrix, reliability diagram, comparison chart, permutation importance, fairness by age/sex.
7. **Save**: `models/<name>_model.pkl` (pipeline + calibrator + threshold + metadata) and `models/registry.json`.

## Image datasets (lung_cancer, pneumonia, tuberculosis)
Those three uploads were empty files, so no image model is trained yet. Put images in `data/images/<condition>/<class>/*.jpg` (e.g. `data/images/pneumonia/NORMAL/…`, `…/PNEUMONIA/…`) and run `python -m ml.train_images`. The pipeline (CLAHE → HOG + histogram → LR/GB → calibration) was tested on synthetic images; a CNN is the natural upgrade.

## Optional OCR
Install Tesseract for Windows (UB-Mannheim build) and add it to PATH. Without it the app still checks image quality and lets you paste text.

## Honest limitations
Small public datasets (Pima: women only; CKD: near-separable, many missing values; heart: ~300 rows) mean metrics are optimistic and not clinically validated. The drug knowledge base is a small demo set (19 drugs, 5 interaction rules) to verify with a pharmacist or a licensed database. No login/database yet (state lives in the browser session). The assistant is retrieval-based (no LLM), so it declines when the knowledge base lacks evidence.
