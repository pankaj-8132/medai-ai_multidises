"""Dataset specs, input-field metadata (drives API + UI forms), and configurable thresholds."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR, MODELS_DIR, ARTIFACTS = ROOT / "data", ROOT / "models", ROOT / "artifacts"
AGE_BINS, AGE_LABELS = [0, 30, 45, 60, 200], ["<30", "30-44", "45-59", "60+"]   # configurable
BMI_BINS, BMI_LABELS = [0, 18.5, 25, 30, 100], ["under", "normal", "over", "obese"]  # WHO adult cut-offs

def N(name, label, lo, hi, default, unit="", core=True): return dict(name=name, label=label, type="number", min=lo, max=hi, default=default, unit=unit, core=core)
def S(name, label, opts, default, core=True): return dict(name=name, label=label, type="select", options=opts, default=default, core=core)
YN = lambda a, b: [[a, "Yes"], [b, "No"]]
YNs = [["yes", "Yes"], ["no", "No"]]
NP = [["notpresent", "not present"], ["present", "present"]]
NA = [["normal", "normal"], ["abnormal", "abnormal"]]

DATASETS = {
 "diabetes": dict(title="Diabetes", file="diabetes.csv", target="Outcome", positive=1, age="Age", sex=None,
   zero_as_nan=["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"], numeric=[], cat_cast=[],
   why="Pima Indians cohort (768 women, 8 features). Predicts diabetes onset flag. Does NOT prove diagnosis; single-population data may not generalise.",
   fields=[N("Pregnancies", "Pregnancies", 0, 20, 2), N("Glucose", "Plasma glucose", 40, 300, 110, "mg/dL"), N("BloodPressure", "Diastolic BP", 30, 140, 72, "mmHg"),
           N("SkinThickness", "Skin-fold thickness", 5, 100, 25, "mm", False), N("Insulin", "Insulin", 10, 900, 80, "µU/mL", False), N("BMI", "BMI", 12, 70, 28, "kg/m²"),
           N("DiabetesPedigreeFunction", "Family-history score", 0.05, 2.5, 0.4, "", False), N("Age", "Age", 18, 90, 40, "yrs")]),
 "heart": dict(title="Heart disease", file="heart.csv", target="target", positive=1, age="age", sex="sex",
   zero_as_nan=[], numeric=[], cat_cast=["cp", "restecg", "slope", "thal"],
   why="Cleveland-style heart dataset (~300 patients, 13 features). Predicts presence of heart disease. Small sample; categorical codes follow the source encoding.",
   fields=[N("age", "Age", 20, 90, 54, "yrs"), S("sex", "Sex", [[1, "Male"], [0, "Female"]], 1), S("cp", "Chest pain type (code)", [[0, "0"], [1, "1"], [2, "2"], [3, "3"]], 0),
           N("trestbps", "Resting systolic BP", 80, 220, 130, "mmHg"), N("chol", "Cholesterol", 100, 600, 240, "mg/dL"), S("fbs", "Fasting sugar > 120 mg/dL", YN(1, 0), 0),
           S("restecg", "Resting ECG (code)", [[0, "0"], [1, "1"], [2, "2"]], 1, False), N("thalach", "Max heart rate", 60, 220, 150, "bpm"), S("exang", "Exercise-induced angina", YN(1, 0), 0),
           N("oldpeak", "ST depression", 0, 7, 1, "", False), S("slope", "ST slope (code)", [[0, "0"], [1, "1"], [2, "2"]], 1, False),
           S("ca", "Major vessels (0-4)", [[i, str(i)] for i in range(5)], 0, False), S("thal", "Thalassemia (code)", [[0, "0"], [1, "1"], [2, "2"], [3, "3"]], 2, False)]),
 "kidney": dict(title="Chronic kidney disease", file="kidney_disease.csv", target="classification", positive="ckd", age="age", sex=None,
   zero_as_nan=[], numeric=["pcv", "wc", "rc"], cat_cast=[], drop=["id"],
   why="UCI CKD dataset (400 patients, 24 features, many missing). Predicts CKD vs not. Features like haemoglobin are partly consequences of CKD, so scores are very high; screening support only.",
   fields=[N("age", "Age", 2, 90, 50, "yrs"), N("bp", "Blood pressure (diastolic)", 40, 180, 80, "mmHg"), N("sg", "Urine specific gravity", 1.005, 1.025, 1.02),
           S("al", "Urine albumin (0-5)", [[i, str(i)] for i in range(6)], 0), S("su", "Urine sugar (0-5)", [[i, str(i)] for i in range(6)], 0),
           N("bgr", "Random blood glucose", 50, 500, 120, "mg/dL"), N("bu", "Blood urea", 5, 400, 35, "mg/dL"), N("sc", "Serum creatinine", 0.3, 20, 1.1, "mg/dL"),
           N("hemo", "Haemoglobin", 3, 18, 14, "g/dL"), N("pcv", "Packed cell volume", 9, 55, 42, "%", False), N("sod", "Sodium", 100, 165, 140, "mEq/L", False),
           N("pot", "Potassium", 2, 10, 4.2, "mEq/L", False), N("wc", "White cell count", 2000, 26000, 7800, "/µL", False), N("rc", "Red cell count", 2, 8, 5, "M/µL", False),
           S("rbc", "Red cells in urine", NA, "normal", False), S("pc", "Pus cells", NA, "normal", False), S("pcc", "Pus cell clumps", NP, "notpresent", False), S("ba", "Bacteria", NP, "notpresent", False),
           S("htn", "Hypertension", YNs, "no"), S("dm", "Diabetes", YNs, "no"), S("cad", "Coronary artery disease", YNs, "no", False),
           S("appet", "Appetite", [["good", "good"], ["poor", "poor"]], "good", False), S("pe", "Pedal oedema", YNs, "no", False), S("ane", "Anaemia", YNs, "no", False)]),
}
IMAGE_TASKS = {"pneumonia": "Pneumonia (chest X-ray)", "tuberculosis": "Tuberculosis (chest X-ray)", "lung_cancer": "Lung cancer (chest imaging)"}
