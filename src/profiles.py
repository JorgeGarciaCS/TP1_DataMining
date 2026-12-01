"""Perfiles de estudiante (K-Means sobre variables del 1.er semestre). Módulo liviano: lo importan
la app/API para describir al alumno, sin dependencias de graficación."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config as C
from src.features import FirstSemesterFeatures

# Variables de perfil (numéricas/binarias con significado ordinal). Las nominales de alta
# cardinalidad (Course, ocupaciones) NO entran: se usan después para describir los clústeres.
PROFILE_COLS = [
    "Admission grade", "Previous qualification (grade)", "Age at enrollment",
    "Curricular units 1st sem (enrolled)", "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
    "Debtor", "Tuition fees up to date", "Scholarship holder", "Displaced",
    "Daytime/evening attendance",
]
RATIO = "tasa_aprobacion_1s"


def profile_matrix(X: pd.DataFrame) -> pd.DataFrame:
    """Perfil sin estado: nota indefinida -> NaN (ADR-03), tasa de aprobación aprobadas/inscritas."""
    Z = FirstSemesterFeatures(add_flags=False).fit(X).transform(X)[PROFILE_COLS].copy()
    enr = Z["Curricular units 1st sem (enrolled)"]
    Z[RATIO] = np.where(enr > 0, Z["Curricular units 1st sem (approved)"] / enr.replace(0, np.nan), 0.0)
    return Z


class ProfileClusterer(BaseEstimator, TransformerMixin):
    """Imputa (mediana de train) + escala + K-Means sobre el perfil. transform -> one-hot del clúster."""

    def __init__(self, k: int = 4, seed: int = C.SEED):
        self.k = k
        self.seed = seed

    def fit(self, X, y=None):
        Z = profile_matrix(X)
        self.columns_ = list(Z.columns)
        self.prep_ = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]).fit(Z)
        self.km_ = KMeans(n_clusters=self.k, n_init=20, random_state=self.seed).fit(self.prep_.transform(Z))
        return self

    def embed(self, X):
        return self.prep_.transform(profile_matrix(X))

    def predict(self, X):
        return self.km_.predict(self.embed(X))

    def transform(self, X):
        lab = self.predict(X)
        return np.eye(self.k)[lab]

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"cluster_{i}" for i in range(self.k)], dtype=object)


