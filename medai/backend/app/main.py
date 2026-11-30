"""FastAPI app: ML inference, prescription intelligence, labs, imaging, assistant. Serves the frontend at /."""
import json, sys, time
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ml import predict as ml
from ml.config import ARTIFACTS, DATASETS
from . import chat, images, labs, meds, ocr

app = FastAPI(title="MedAI - Multi-Disease Risk & Prescription Intelligence", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"], allow_methods=["*"], allow_headers=["*"])
HITS: dict = defaultdict(list); MAX_UPLOAD = 8 * 1024 * 1024; EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

@app.middleware("http")
async def guard(request: Request, call_next):  # rate limit + timing (no medical payloads are logged)
    ip = request.client.host if request.client else "x"; now = time.time(); HITS[ip] = [t for t in HITS[ip] if now - t < 60]
    if request.url.path.startswith("/api") and len(HITS[ip]) > 120: return JSONResponse({"detail": "Too many requests"}, status_code=429)
    HITS[ip].append(now); t0 = time.time(); resp = await call_next(request)
    if request.url.path.startswith("/api"): print(f"{request.method} {request.url.path} {resp.status_code} {(time.time()-t0)*1000:.0f}ms")
    return resp

@app.exception_handler(FileNotFoundError)
async def _nf(_, e): return JSONResponse({"detail": str(e)}, status_code=503)
@app.exception_handler(ValueError)
async def _ve(_, e): return JSONResponse({"detail": str(e)}, status_code=422)

class PredictIn(BaseModel): inputs: dict
class WhatIfIn(BaseModel): inputs: dict; changes: dict
class MedsIn(BaseModel): lines: list[str]; assessments: dict | None = None
class LabsIn(BaseModel): text: str
class TrendIn(BaseModel): values: list[float]
class ChatIn(BaseModel): question: str; context: dict | None = None

async def read_image(f: UploadFile) -> bytes:
    if not (f.filename or "").lower().endswith(EXT): raise HTTPException(415, "Unsupported file type. Upload JPG, PNG, BMP or WEBP.")
    data = await f.read()
    if len(data) > MAX_UPLOAD: raise HTTPException(413, "File too large (max 8 MB).")
    return data

@app.get("/api/health")
def health(): return {"status": "ok", "models": ml.available(), "imaging": images.status()}
@app.get("/api/models")
def models(): return ml.schema()
@app.get("/api/models/{name}/report")
def report(name: str):
    if name not in DATASETS: raise HTTPException(404, "Unknown model")
    p = ARTIFACTS / "models" / name / "report.json"
    if not p.exists(): raise HTTPException(503, "Report missing. Run: python -m ml.train")
    r = json.loads(p.read_text()); r.pop("eda", None)
    r["eda_summary"] = json.loads((ARTIFACTS / "eda" / name / "summary.json").read_text())
    r["images"] = {"model": sorted(x.name for x in (ARTIFACTS / "models" / name).glob("*.png")), "eda": sorted(x.name for x in (ARTIFACTS / "eda" / name).glob("*.png"))}
    return r
@app.post("/api/predict/{disease}")
def predict(disease: str, b: PredictIn):
    if disease not in DATASETS: raise HTTPException(404, "Unknown disease model")
    return ml.predict(disease, b.inputs)
@app.post("/api/whatif/{disease}")
def whatif(disease: str, b: WhatIfIn):
    if disease not in DATASETS: raise HTTPException(404, "Unknown disease model")
    return ml.whatif(disease, b.inputs, b.changes)
@app.post("/api/medications/analyze")
def analyze(b: MedsIn): return meds.analyze(b.lines, b.assessments)
@app.post("/api/prescription/scan")
async def scan(file: UploadFile = File(...)):
    data = await read_image(file); q = ocr.quality(data)
    if not q["ok"]: return dict(quality=q, ocr=None, analysis=None)
    o = ocr.ocr_text(data); a = meds.analyze(o["text"].splitlines()) if o["text"].strip() else None
    return dict(quality=q, ocr=o, analysis=a)
@app.post("/api/labs/parse")
def parse(b: LabsIn): return labs.parse_labs(b.text)
@app.post("/api/labs/trend")
def trend(b: TrendIn): return {"trend": labs.trend(b.values), "note": "Direction across the available values only; not a diagnosis."}
@app.get("/api/imaging/status")
def img_status(): return images.status()
@app.post("/api/imaging/{task}")
async def imaging(task: str, file: UploadFile = File(...)):
    if task not in images.IMAGE_TASKS: raise HTTPException(404, "Unknown imaging task")
    return images.predict(task, await read_image(file))
@app.post("/api/chat")
def chat_ep(b: ChatIn): return chat.answer(b.question[:500], b.context)

app.mount("/artifacts", StaticFiles(directory=ARTIFACTS), name="artifacts")
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
