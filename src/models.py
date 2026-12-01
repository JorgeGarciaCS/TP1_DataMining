"""Baselines y modelos (TP1) + modelos ajustados con Optuna (TF1).

Los modelos `*_tuned` leen sus hiperparámetros de `models/best_params_tf1.json`, que escribe
`src.experiments` tras la búsqueda con CV interna. `make_model(name, params=...)` permite a Optuna
construir el mismo pipeline con parámetros candidatos.
"""
import json

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV

from src import config as C
from src.pipelines.preprocessor import build_pipeline, n_categorical

APPROVED = "Curricular units 1st sem (approved)"


class ApprovedZeroRule(BaseEstimator, ClassifierMixin):
    """Regla de dominio: 'unidades aprobadas en el 1.er semestre = 0' -> Dropout.

    No aprende nada del entrenamiento. Su 'probabilidad' es binaria (0/1), por eso su PR-AUC
    equivale a un único punto de operación (precisión y recall de la regla).
    """

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        s = (X[APPROVED].to_numpy() == 0).astype(float)
        return np.column_stack([1 - s, s])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def load_best_params() -> dict:
    if not C.BEST_PARAMS.exists():
        raise FileNotFoundError(f"{C.BEST_PARAMS} no existe: ejecute primero `python -m src.experiments --tune`")
    return json.loads(C.BEST_PARAMS.read_text(encoding="utf-8"))


def _logreg_tuned(p, drop, add_flags):
    m = LogisticRegression(solver="saga", penalty="elasticnet", C=p["C"], l1_ratio=p["l1_ratio"],
                           class_weight=p.get("class_weight"), max_iter=20000, tol=1e-4,
                           random_state=C.SEED)
    return build_pipeline(m, "linear", drop, add_flags)


def _hgb_tuned(p, drop, add_flags):
    m = HistGradientBoostingClassifier(
        learning_rate=p["learning_rate"], max_iter=p["max_iter"], max_leaf_nodes=p["max_leaf_nodes"],
        min_samples_leaf=p["min_samples_leaf"], l2_regularization=p["l2_regularization"],
        max_features=p.get("max_features", 1.0), class_weight=p.get("class_weight"),
        early_stopping=False, categorical_features=list(range(n_categorical(drop))), random_state=C.SEED)
    return build_pipeline(m, "tree", drop, add_flags)


def make_model(name: str, drop=(), add_flags=True, params: dict | None = None):
    """Fábrica de estimadores. Mismos objetos para CV, ablación, modelo final y app.

    ADR-07 (TP1): sin class_weight por defecto; en TF1 Optuna puede activarlo y se reporta el Brier.
    """
    s = C.SEED
    if name == "dummy_prior":
        return DummyClassifier(strategy="prior")
    if name == "dummy_todos_dropout":
        return DummyClassifier(strategy="constant", constant=1)
    if name == "regla_aprobadas0":
        return ApprovedZeroRule()
    if name == "logreg":  # modelo del TP1 (v0.1)
        m = LogisticRegressionCV(Cs=[0.01, 0.1, 1.0, 10.0], cv=5, scoring="average_precision",
                                 max_iter=5000, n_jobs=1)
        return build_pipeline(m, "linear", drop, add_flags)
    if name == "random_forest":
        m = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features="sqrt",
                                   n_jobs=1, random_state=s)
        return build_pipeline(m, "tree", drop, add_flags)
    if name == "hist_gb":
        m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
                                           l2_regularization=1.0, early_stopping=False,
                                           categorical_features=list(range(n_categorical(drop))),
                                           random_state=s)
        return build_pipeline(m, "tree", drop, add_flags)
    # ---------------------------------------------------------------- TF1
    if name == "logreg_tuned":
        return _logreg_tuned(params or load_best_params()["logreg_tuned"], drop, add_flags)
    if name == "hgb_tuned":
        return _hgb_tuned(params or load_best_params()["hgb_tuned"], drop, add_flags)
    if name == "ensemble_lr_hgb":
        # Promedio de probabilidades (soft voting) de los dos modelos ajustados: familias distintas
        # (lineal vs árboles) => errores parcialmente no correlacionados.
        return VotingClassifier([("lr", make_model("logreg_tuned", drop, add_flags)),
                                 ("hgb", make_model("hgb_tuned", drop, add_flags))], voting="soft")
    raise ValueError(name)


BASELINES = ["dummy_prior", "dummy_todos_dropout", "regla_aprobadas0"]
MODELS = ["logreg", "random_forest", "hist_gb"]
TF1_MODELS = ["logreg_tuned", "hgb_tuned", "ensemble_lr_hgb"]
# Orden de preferencia por simplicidad/interpretabilidad si no hay diferencia real (ADR-08)
SIMPLICITY_ORDER = ["logreg", "logreg_tuned", "random_forest", "hist_gb", "hgb_tuned", "ensemble_lr_hgb"]
