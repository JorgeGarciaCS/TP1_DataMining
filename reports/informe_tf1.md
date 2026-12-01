# Informe técnico — Trabajo Final (TF1)
**Alerta temprana de deserción al cierre del 1.er semestre** · CC209 Data Mining Tools · UPC 2026-2
Integrantes: Jorge Garcia, Jose Villanueva, Aldair Rivas

## 1. Problema, datos y diseño
- **Pregunta:** ¿qué alumnos tienen alto riesgo de abandonar, con la información disponible al cierre del 1.er semestre, para priorizar tutorías?
- **Datos:** UCI *Predict students' dropout and academic success* (CC BY 4.0): 4 424 alumnos, 10 cohortes, 30 variables utilizables (se excluyen las 6 del 2.º semestre).
- **Objetivo:** binario, Dropout = 32.1 %. **Métrica principal:** PR-AUC (azar = 0.32). **Punto de operación:** máxima precisión con recall OOF ≥ 0.85.
- **Validación:** train 80 % (3 539) con CV repetida 5x5 estratificada; test 20 % (885) congelado con hash, evaluado una vez por etapa.

## 2. Evolución respecto al TP1
Ver tabla completa en `docs/12_evolucion_tp1_tf1.md`. Cambios principales: notebooks 01-02 reparados (no eran re-ejecutables),
corrección de la interpretación del 0 en la nota, búsqueda con Optuna + tracking MLflow, logística elastic-net, clustering, SHAP, análisis de errores,
app y API, y aislamiento de scripts que podían sobrescribir el split.

## 3. Experimentación sistemática (`notebooks/04`, `src/experiments.py`)
Optuna (TPE, 40 trials por modelo) en CV interna (semilla 2026); comparación en la CV 5x5 del TP1 (semilla 42, folds idénticos).

| Modelo | PR-AUC (media ± sd, 25 folds) | ROC-AUC | Brier |
|---|---|---|---|
| Dummy (prevalencia) | 0.321 ± 0.001 | 0.500 | 0.218 |
| Regla "0 aprobadas" | 0.504 ± 0.021 | 0.673 | 0.229 |
| Random Forest (TP1) | 0.845 ± 0.020 | 0.894 | 0.113 |
| HGB (TP1) | 0.855 ± 0.018 | 0.899 | 0.108 |
| HGB + Optuna | 0.857 ± 0.017 | 0.900 | 0.112 |
| Logística L2 (TP1) | 0.861 ± 0.019 | 0.904 | 0.105 |
| **Logística elastic-net + Optuna (elegida)** | **0.862 ± 0.019** | **0.904** | **0.104** |
| Ensamble logística + HGB | 0.865 ± 0.018 | 0.907 | 0.104 |

**Selección (ADR-08/ADR-11):** el ensamble es el mejor promedio, pero su ventaja sobre la logística ajustada (+0.004 por fold, sd 0.004) no supera
la regla pre-declarada; se elige la logística elastic-net (C = 0.97, l1_ratio = 0.75, sin reponderar clases), más simple, calibrada e interpretable.
Umbral OOF: **0.241** (recall 0.851, precisión 0.676). 92 corridas registradas en `mlflow.db`.

## 4. Técnica adicional: K-Means + PCA (`notebooks/05`)
k = 3 (silhouette 0.227, ARI 0.99 entre semillas). Perfiles: **Sin avance académico** (25 %, deserción 78 %), **Avance completo — mayores/nocturno**
(14 %, 30 %) y **Avance completo** (61 %, 14 %). Como variable del modelo no aporta (Δ PR-AUC +0.0001, IC95 [−0.0006, 0.0010]); se usa para
describir alumnos en la app y para segmentar errores.

## 5. Interpretabilidad (`notebooks/06`)
SHAP (permutación, 30 variables originales) y permutación coinciden (Spearman de rankings 0.86). Top-5: unidades aprobadas 1S (dominante, 3.5x la siguiente),
pensión al día, unidades inscritas, carrera, nota 1S. Precauciones: colinealidad del bloque 1S (el signo positivo de "inscritas" es condicional a
las aprobadas), variables macro = efecto cohorte, carrera es nominal, nada es causal. Casos locales coherentes con el dominio.

## 6. Análisis de errores (`notebooks/07`)
- **FP:** 59 % son *Enrolled*; el modelo alerta al 43 % de los Enrolled y al 11 % de los Graduate → muchas "falsas alarmas" son alumnos con dificultades.
- **FN:** se parecen a los VN (mediana 6/6 aprobadas, 99 % con pensión al día); 52 % aprobó todo el 1S. Hipótesis (no verificable aquí): causas posteriores al 1S.
- **Por perfil:** FNR 50 % en "avance completo" vs 1 % en "sin avance" (FPR 82 % en este último). Patrón repetido en test (47 % / 1 %).
- **Por carrera:** el FNR es mayor en carreras de baja deserción (Nursing 30 %, Social Service 30 %).
- **Calibración:** buena en OOF y test → las probabilidades pueden comunicarse como riesgo.

## 7. Evaluación final en test (`notebooks/08`, `reports/test_evaluation_log_tf1.json`)
PR-AUC **0.875** [0.841, 0.905], ROC-AUC 0.915, Brier 0.097; con umbral 0.241: VP 245, FP 112, FN 39, VN 489 (recall 0.863, precisión 0.686,
40 alertas por 100). Consistente con la CV; mismo desempeño que el TP1 (0.873).

## 8. Aplicación y arquitectura
App Streamlit (formulario, lote CSV, explicación SHAP local, ficha del modelo) y API FastAPI (`/predict`, `/predict/csv`, `/explain`) sobre una
misma capa `src/inference.py` que carga el pipeline serializado. Dockerfile + compose. Diagrama: `docs/13_arquitectura.md`.

## 9. Decisiones de herramientas
`docs/10_matriz_herramientas.md` (necesidad, herramienta, alternativa, justificación).

## 10. Conclusiones y limitaciones
`docs/14_conclusiones_limitaciones.md`. En síntesis: el modelo es útil para priorizar tutorías por **dificultad académica/financiera temprana**,
no detecta abandonos de buenos alumnos, no es causal y no es transferible a otra universidad sin reentrenar y validar.

## Referencias
Ver `docs/08_referencias.md` (dataset, Kapoor & Narayanan 2023 sobre fuga, Gebru et al. 2021, scikit-learn) más: Akiba et al. (2019) *Optuna*, KDD;
Lundberg & Lee (2017) *A Unified Approach to Interpreting Model Predictions*, NeurIPS.
