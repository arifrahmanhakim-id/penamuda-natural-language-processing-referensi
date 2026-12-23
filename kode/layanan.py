"""Layanan sentimen. Jalankan: uvicorn layanan:app --port 8000"""
import json, time, joblib
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

M = {}
@asynccontextmanager
async def hidup(app):                      # model dimuat sekali saat mulai
    M["model"] = joblib.load("model_sentimen.joblib")
    M["kartu"] = json.load(open("model_sentimen.json"))
    yield
    M.clear()

app = FastAPI(title="Layanan Sentimen", lifespan=hidup)

class Masukan(BaseModel):
    teks: str = Field(min_length=1, max_length=2000)

class Keluaran(BaseModel):
    label: str
    peluang: float
    versi: str
    waktu_ms: float

@app.get("/sehat")
def sehat():
    if "model" not in M: raise HTTPException(503, "model belum siap")
    return {"status": "siap", "versi": M["kartu"]["versi"]}

@app.post("/sentimen", response_model=Keluaran)
def sentimen(x: Masukan):
    if not x.teks.strip(): raise HTTPException(422, "teks kosong")
    t0 = time.perf_counter()
    p = M["model"].predict_proba([x.teks])[0]; i = p.argmax()
    return Keluaran(label=M["model"].classes_[i], peluang=round(float(p[i]), 3),
                    versi=M["kartu"]["versi"],
                    waktu_ms=round((time.perf_counter() - t0) * 1e3, 2))
