"""API de inferencia (FastAPI) del modelo de alerta temprana de deserción (v1.0-tf1).

Ejecutar desde la raíz del repo:
    uvicorn api.main:app --reload --port 8000
Documentación interactiva: http://localhost:8000/docs
"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.inference import InputError, get_predictor

app = FastAPI(title="Alerta temprana de deserción — CC209 TF1",
              description="Predice el riesgo de deserción al cierre del 1.er semestre. "
                          "Herramienta de apoyo: no reemplaza el juicio del tutor ni prueba causalidad.",
              version="1.0-tf1")

EJEMPLO = {
    "Marital status": 1, "Application mode": 1, "Application order": 1, "Course": 9500,
    "Daytime/evening attendance": 1, "Previous qualification": 1, "Previous qualification (grade)": 130,
    "Nacionality": 1, "Mother's qualification": 19, "Father's qualification": 19,
    "Mother's occupation": 5, "Father's occupation": 9, "Admission grade": 128, "Displaced": 1,
    "Educational special needs": 0, "Debtor": 0, "Tuition fees up to date": 1, "Gender": 0,
    "Scholarship holder": 0, "Age at enrollment": 19, "International": 0,
    "Curricular units 1st sem (credited)": 0, "Curricular units 1st sem (enrolled)": 6,
    "Curricular units 1st sem (evaluations)": 7, "Curricular units 1st sem (approved)": 6,
    "Curricular units 1st sem (grade)": 13.5, "Curricular units 1st sem (without evaluations)": 0,
    "Unemployment rate": 10.8, "Inflation rate": 1.4, "GDP": 1.74,
}


class Lote(BaseModel):
    estudiantes: list[dict[str, float]] = Field(..., examples=[[EJEMPLO]],
                                                 description="Una fila por estudiante con las 30 variables de entrada")
    completar_faltantes: bool = Field(False, description="Rellenar columnas faltantes con la mediana/moda de train")


@app.get("/health")
def health():
    p = get_predictor()
    return {"status": "ok", "modelo": p.info["modelo"], "version": p.info["version"]}


@app.get("/model-info")
def model_info():
    return get_predictor().model_card()


def _predict(df: pd.DataFrame, fill: bool):
    try:
        res = get_predictor().predict(df, fill_missing=fill)
    except InputError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return res.to_dict(orient="records")


@app.post("/predict")
def predict(lote: Lote):
    if not lote.estudiantes:
        raise HTTPException(status_code=422, detail="Lista vacía")
    return {"umbral": get_predictor().threshold, "predicciones": _predict(pd.DataFrame(lote.estudiantes), lote.completar_faltantes)}


@app.post("/predict/csv")
async def predict_csv(file: UploadFile = File(...), completar_faltantes: bool = False):
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"CSV ilegible: {e}")
    return {"umbral": get_predictor().threshold, "n": len(df), "predicciones": _predict(df, completar_faltantes)}


@app.post("/explain")
def explain(estudiante: dict[str, float], top: int = 8):
    try:
        tab = get_predictor().explain(pd.DataFrame([estudiante]), top=top)
    except InputError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"prob_base": tab.attrs["base"], "contribuciones": tab.to_dict(orient="records")}
