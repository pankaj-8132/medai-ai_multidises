import sys, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fastapi.testclient import TestClient
from backend.app.main import app
c = TestClient(app)

def test_health(): assert c.get("/api/health").json()["status"] == "ok"
def test_models_schema(): assert {"diabetes", "heart", "kidney"} <= set(c.get("/api/models").json())
def test_predict_valid():
    r = c.post("/api/predict/diabetes", json={"inputs": {"Glucose": 170, "BMI": 36, "Age": 55}}).json()
    assert 0 <= r["risk_score"] <= 1 and r["contributions"] and "disclaimer" in r
def test_predict_invalid(): assert c.post("/api/predict/diabetes", json={"inputs": {"Glucose": 9999}}).status_code == 422
def test_unknown_disease(): assert c.post("/api/predict/xyz", json={"inputs": {}}).status_code == 404
def test_whatif():
    r = c.post("/api/whatif/diabetes", json={"inputs": {"Glucose": 170, "BMI": 36, "Age": 55}, "changes": {"BMI": 26}}).json()
    assert "delta_points" in r
def test_meds_unknown_and_interaction():
    r = c.post("/api/medications/analyze", json={"lines": ["Tab Aspirin 75 mg", "Tab Ibuprofen 400 mg", "Tab Zzxqv 10 mg"]}).json()
    assert any(a["type"] == "interaction" for a in r["alerts"]) and r["medications"][2]["normalized"].startswith("Unknown")
def test_chat_safety(): assert c.post("/api/chat", json={"question": "Can I stop my metformin?"}).json()["mode"] == "safety"
def test_chat_no_evidence(): assert c.post("/api/chat", json={"question": "how to fly a kite"}).json()["mode"] == "no_evidence"
def test_labs():
    r = c.post("/api/labs/parse", json={"text": "HbA1c 7.2 % (4.0 - 5.6)"}).json()
    assert r["results"][0]["status"] == "Above reference range"
def test_bad_upload_extension():
    assert c.post("/api/imaging/pneumonia", files={"file": ("x.exe", io.BytesIO(b"MZ"), "application/octet-stream")}).status_code == 415
def test_oversize_upload():
    assert c.post("/api/prescription/scan", files={"file": ("x.png", io.BytesIO(b"0" * (9 * 1024 * 1024)), "image/png")}).status_code == 413
def test_sql_injection_string_is_inert():
    assert c.post("/api/chat", json={"question": "'; DROP TABLE users;--"}).status_code == 200
