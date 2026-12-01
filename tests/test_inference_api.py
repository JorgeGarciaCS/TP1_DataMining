"""Tests de la capa de despliegue: inferencia compartida y API FastAPI."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import config as C
from src.inference import DropoutPredictor, InputError

pytestmark = pytest.mark.skipif(not (C.MODELS_DIR / "MODELO_FINAL.json").exists(),
                                reason="Ejecute primero python -m src.run_tf1")


@pytest.fixture(scope="module")
def pred():
    return DropoutPredictor()


@pytest.fixture(scope="module")
def sample():
    return pd.read_csv(C.ROOT / "data" / "sample" / "estudiantes_demo.csv")


def test_predict_shape_and_range(pred, sample):
    out = pred.predict(sample)
    assert len(out) == len(sample)
    assert out["prob_dropout"].between(0, 1).all()
    assert set(out["nivel_riesgo"]) <= {"Alto", "Medio", "Bajo"}
    assert (out["alerta"] == (out["prob_dropout"] >= round(pred.threshold, 4) - 1e-4)).mean() > 0.95


def test_same_result_as_serialized_pipeline(pred, sample):
    """La app/API no reimplementan el preprocesamiento: usan el mismo pipeline serializado."""
    p = pred.pipeline.predict_proba(sample[pred.features])[:, 1]
    assert abs(pred.predict(sample)["prob_dropout"].to_numpy() - p).max() < 1e-4


def test_missing_column_raises(pred, sample):
    with pytest.raises(InputError):
        pred.predict(sample.drop(columns=["Course"]))
    assert len(pred.predict(sample.drop(columns=["Course"]), fill_missing=True)) == len(sample)


def test_threshold_comes_from_oof(pred):
    exp = json.loads((C.TF1_DIR / "experimentos.json").read_text(encoding="utf-8"))
    assert pred.threshold == pytest.approx(exp["umbral_oof"])


def test_explain_additivity(pred, sample):
    tab = pred.explain(sample.iloc[[0]], top=len(pred.features))
    p = pred.predict(sample.iloc[[0]])["prob_dropout"].iloc[0]
    assert tab["contribucion"].sum() + tab.attrs["base"] == pytest.approx(p, abs=2e-3)


def test_api(sample):
    from api.main import app
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/predict", json={"estudiantes": sample.head(3).to_dict(orient="records")})
    assert r.status_code == 200 and len(r.json()["predicciones"]) == 3
    bad = sample.head(1).drop(columns=["GDP"]).to_dict(orient="records")
    assert c.post("/predict", json={"estudiantes": bad}).status_code == 422
    r = c.post("/predict/csv", files={"file": ("x.csv", sample.to_csv(index=False), "text/csv")})
    assert r.status_code == 200 and r.json()["n"] == len(sample)
