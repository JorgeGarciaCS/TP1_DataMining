# Alerta temprana de deserción universitaria — Proyecto Integrador CC209 (TP1 + TF1)

**Curso:** CC209 Data Mining Tools (UPC, 2026-2) · **Docente:** Carlos Fernando Montoya Cubas
**Integrantes:** Jorge Garcia, Jose Villanueva, Aldair Rivas

## Problema y pregunta
La deserción en los primeros ciclos es costosa para el alumno y la institución, y se puede atender si se detecta a tiempo.
**Pregunta:** al cierre del 1.er semestre, ¿qué estudiantes tienen alto riesgo de abandonar la carrera, de modo que bienestar/tutoría pueda priorizar
la intervención, superando a la regla trivial "no aprobó ninguna unidad"?
- **Tipo:** clasificación binaria (1 = *Dropout*; 0 = *Enrolled* + *Graduate*) · **Unidad de análisis:** estudiante.
- **Criterio de utilidad:** detectar ≥ 85 % de los desertores con la mayor precisión posible y superar con significancia a la regla de dominio.

## Dataset
[Predict students' dropout and academic success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
(UCI, Realinho et al., 2021, DOI 10.24432/C5MC89) — **CC BY 4.0**. 4 424 estudiantes de un politécnico de Portugal (cohortes 2008-2019), 36 variables.
Se excluyen las 6 variables del 2.º semestre (no existen al momento de predecir). Split 80/20 estratificado y **test congelado** (hash SHA-256).

## Resultados principales (TF1)
| | PR-AUC | Recall | Precisión | Alertas/100 |
|---|---|---|---|---|
| Azar (prevalencia) | 0.32 | – | – | – |
| Regla "0 aprobadas → Dropout" | 0.50 (CV) | – | – | – |
| **Modelo final** (logística elastic-net) — CV 5x5 | **0.862 ± 0.019** | 0.85 (OOF) | 0.68 | 40 |
| **Modelo final** — test (885 alumnos) | **0.875** [0.841, 0.905] | **0.86** | **0.69** | 40 |

- Optuna (80 trials) + ensamble no mejoran materialmente a la logística → se elige el modelo más simple por regla pre-declarada (ADR-08, ADR-11).
- Factores dominantes (SHAP + permutación): unidades aprobadas en 1S, pensión al día, unidades inscritas, carrera, nota.
- Error principal: el modelo pierde ~50 % de los desertores con buen rendimiento en 1S (perfil "avance completo"); el 59 % de las falsas alarmas son alumnos *Enrolled*.
- Detalle: `reports/informe_tf1.md` · evolución: `docs/12_evolucion_tp1_tf1.md` · conclusiones: `docs/14_conclusiones_limitaciones.md`.

## Instalación
Requiere Python 3.11.
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

## Uso (demo)
```bash
streamlit run app/streamlit_app.py           # App: http://localhost:8501  (funciona sin internet)
uvicorn api.main:app --port 8000             # API: http://localhost:8000/docs
docker compose up --build                    # alternativa: app (8501) + API (8000) en contenedores
mlflow ui --backend-store-uri sqlite:///mlflow.db   # explorar los experimentos (desde la raíz del repo)
```
Ejemplo de llamada a la API:
```bash
curl -X POST http://localhost:8000/predict/csv -F "file=@data/sample/estudiantes_demo.csv"
```

## Reproducción
```bash
python -m pytest tests/                         # fuga de datos + inferencia/API + humo de app (15 tests)
python -m src.evaluate_test --verify            # el test del TP1 se reproduce bit a bit
python -m src.evaluate_test --verify --stage tf1
python -m src.run_tf1                           # rehace TODO el TF1 (~15 min): Optuna, CV 5x5, clustering,
                                                #   modelo final, SHAP, errores y notebooks ejecutados
python -m src.run_tf1 --skip-tune               # igual, reutilizando los hiperparámetros encontrados
```
El test se evalúa **una sola vez por etapa** (`src/evaluate_test.py` se niega a reevaluar; registros en `reports/test_evaluation_log*.json`).

## Estructura
```text
.
├── api/main.py                 # API FastAPI (/health, /model-info, /predict, /predict/csv, /explain)
├── app/                        # App Streamlit offline (streamlit_app.py, labels.py, reglas.py, fuentes)
├── data/
│   ├── raw/data.csv            # original UCI (sep=';')
│   ├── interim/train.csv       # train (3 539) — única fuente para EDA, CV y entrenamiento
│   ├── processed/              # test congelado (885) + manifiesto con hashes
│   └── sample/                 # CSV de ejemplo para la demo
├── docs/                       # problema, calidad, ADRs (09), matriz de herramientas (10), defensa (11),
│                               # evolución TP1→TF1 (12), arquitectura (13), conclusiones (14), uso de IA
├── models/                     # v0.1-tp1 y v1.0-tf1 (.joblib + .json), best_params, segmentador, MODELO_FINAL.json
├── notebooks/                  # 01 EDA · 02 preparación · 03 baseline/modelos (TP1) · 04 Optuna/MLflow ·
│                               # 05 clustering/PCA · 06 SHAP · 07 errores · 08 test final y despliegue
├── reports/                    # informe_tf1.{md,pdf,docx}, informe_tp1.md, presentaciones, registros, tf1/
├── scripts/                    # generación de la presentación; legacy_tp1/ (no ejecutar)
├── src/                        # pipeline: config, data, features, pipelines, models, evaluation, experiments,
│                               # profiles, clustering, train(_final), evaluate_test, interpret, error_analysis,
│                               # inference, contexto_app, run_tf1, generate_notebooks
├── tests/                      # no-fuga + inferencia/API + humo de la app (15 tests)
├── mlflow.db, mlartifacts/     # tracking de experimentos
├── Dockerfile, docker-compose.yml, requirements.txt, requirements-app.txt
```

## Decisiones de herramientas
Resumen (completo en `docs/10_matriz_herramientas.md`): scikit-learn Pipelines (anti-fuga) · Optuna (búsqueda eficiente en 7 hiperparámetros) ·
MLflow-SQLite (trazabilidad offline en un archivo) · K-Means + PCA (perfiles estables para analizar errores) · SHAP por permutación (explicaciones en
variables originales) · Streamlit + FastAPI (demo offline + servicio) · Docker (portabilidad).

## Limitaciones
Asociaciones, no causas · una sola institución portuguesa (no transferible sin reentrenar) · variables de pago con fecha de registro no documentada ·
no detecta bien abandonos de alumnos con buen rendimiento · uso solo como apoyo a tutores, nunca para sancionar. Ver `docs/14_conclusiones_limitaciones.md`.

## Uso de IA generativa
Declarado en `docs/declaracion_uso_ia.md`.
