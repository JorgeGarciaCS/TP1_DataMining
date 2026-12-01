"""Inferencia compartida por la app Streamlit, la API FastAPI y los tests.

Flujo: datos crudos (30 columnas, mismas que data.csv sin 2.º semestre) -> validación -> pipeline
serializado (preprocesamiento + modelo, v1.0-tf1) -> probabilidad -> alerta con el umbral fijado
en OOF -> perfil (clúster) -> explicación local SHAP por variable original.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config as C

POINTER = C.MODELS_DIR / "MODELO_FINAL.json"

COURSE_LABELS = {
    33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
    8014: "Social Service (evening)", 9003: "Agronomy", 9070: "Communication Design",
    9085: "Veterinary Nursing", 9119: "Informatics Engineering", 9130: "Equinculture",
    9147: "Management", 9238: "Social Service", 9254: "Tourism", 9500: "Nursing",
    9556: "Oral Hygiene", 9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication", 9853: "Basic Education", 9991: "Management (evening)",
}
MARITAL_LABELS = {1: "Soltero", 2: "Casado", 3: "Viudo", 4: "Divorciado", 5: "Unión de hecho", 6: "Separado"}


class InputError(ValueError):
    """Entrada con columnas faltantes o valores no numéricos."""


class DropoutPredictor:
    def __init__(self, pointer: Path = POINTER):
        info = json.loads(Path(pointer).read_text(encoding="utf-8"))
        self.info = info
        self.pipeline = joblib.load(C.MODELS_DIR / info["joblib"])
        self.meta = json.loads((C.MODELS_DIR / info["meta"]).read_text(encoding="utf-8"))
        self.features: list[str] = self.meta["features_entrada"]
        self.threshold: float = float(self.meta["umbral_decision"])
        self.background = pd.read_csv(C.MODELS_DIR / info["background"])[self.features]
        self.defaults = self.background.median(numeric_only=True)
        for c in C.CATEGORICAL_COLS + C.BINARY_COLS:  # moda para categóricas/binarias
            self.defaults[c] = self.background[c].mode().iloc[0]
        self.clusterer = joblib.load(C.MODELS_DIR / info["clusterer"]) if info.get("clusterer") else None
        self.cluster_names = {int(k): v for k, v in info.get("cluster_names", {}).items()}
        self._explainer = None

    # ------------------------------------------------------------------ validación
    def validate(self, df: pd.DataFrame, fill_missing: bool = False) -> pd.DataFrame:
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        missing = [c for c in self.features if c not in df.columns]
        if missing and not fill_missing:
            raise InputError(f"Faltan columnas: {missing}")
        for c in missing:
            df[c] = self.defaults[c]
        X = df[self.features].apply(pd.to_numeric, errors="coerce")
        bad = X.columns[X.isna().any()].tolist()
        if bad:
            raise InputError(f"Valores vacíos o no numéricos en: {bad}")
        return X

    # ------------------------------------------------------------------ predicción
    def risk_level(self, p: float) -> str:
        if p >= 0.5:
            return "Alto"
        if p >= self.threshold:
            return "Medio"
        return "Bajo"

    def predict(self, df: pd.DataFrame, fill_missing: bool = False) -> pd.DataFrame:
        X = self.validate(df, fill_missing)
        p = self.pipeline.predict_proba(X)[:, 1]
        out = pd.DataFrame({"prob_dropout": p.round(4),
                            "alerta": p >= self.threshold,
                            "nivel_riesgo": [self.risk_level(v) for v in p]}, index=df.index)
        if self.clusterer is not None:
            lab = self.clusterer.predict(X)
            out["perfil"] = [self.cluster_names.get(int(c), str(c)) for c in lab]
        return out

    # ------------------------------------------------------------------ explicación
    def _get_explainer(self):
        if self._explainer is None:
            import shap
            f = lambda A: self.pipeline.predict_proba(pd.DataFrame(A, columns=self.features))[:, 1]
            masker = shap.maskers.Independent(self.background.sample(min(100, len(self.background)),
                                                                     random_state=C.SEED))
            self._explainer = shap.explainers.Permutation(f, masker, seed=C.SEED)
        return self._explainer

    def explain(self, df_row: pd.DataFrame, top: int = 8) -> pd.DataFrame:
        """Contribución (en puntos de probabilidad) de cada variable original para UN estudiante.

        Suma de contribuciones = prob. del estudiante - prob. promedio del fondo (propiedad SHAP).
        Ojo: el masker independiente rompe correlaciones (p. ej. aprobadas y nota); leer como
        'qué empuja la predicción del modelo', no como causa.
        """
        X = self.validate(df_row.iloc[[0]])
        sv = self._get_explainer()(X.to_numpy(), max_evals=2 * len(self.features) + 1)
        vals = sv.values[0]
        tab = pd.DataFrame({"variable": self.features, "valor": X.iloc[0].to_numpy(), "contribucion": vals})
        tab = tab.reindex(tab["contribucion"].abs().sort_values(ascending=False).index).head(top)
        tab.attrs["base"] = float(np.atleast_1d(sv.base_values)[0])
        return tab.reset_index(drop=True)

    def model_card(self) -> dict:
        m = self.meta
        return {"modelo": m["modelo"], "version": m["version"], "umbral": self.threshold,
                "fecha_entrenamiento": m["fecha_entrenamiento"], "n_train": m["n_train"],
                "cv": m.get("cv", {}), "test": m.get("test", {}),
                "momento_prediccion": m["momento_prediccion"], "features": self.features}


@lru_cache(maxsize=1)
def get_predictor() -> DropoutPredictor:
    return DropoutPredictor()
