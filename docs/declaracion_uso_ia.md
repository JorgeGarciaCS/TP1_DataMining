# Declaración de uso de IA generativa

De acuerdo con la sección 10 del enunciado del Proyecto Integrador (CC209), declaramos el uso de herramientas de IA generativa.

## TP1 (semanas 1-7)
- **Herramientas:** asistentes de código integrados al entorno Antigravity (modelos Claude y Gemini).
- **Uso:** convertir la rúbrica en checklist, revisión crítica iterativa ("jueces"), búsqueda y verificación de referencias, refactorización a
  Pipelines de scikit-learn, código de CV/bootstrap y tests de fuga de datos.

## TF1 (semanas 8-15)
- **Herramientas:** Claude (Anthropic) y Gemini en Antigravity.
- **Uso significativo:** implementación de la experimentación con Optuna/MLflow (`src/experiments.py`), clustering (`src/clustering.py`,
  `src/profiles.py`), interpretabilidad (`src/interpret.py`), análisis de errores (`src/error_analysis.py`), capa de inferencia, app Streamlit,
  API FastAPI, Dockerfile, tests de inferencia/API, generación de notebooks, borradores de la documentación y de la presentación.
- **Qué hizo el grupo:** definió el problema, las preguntas y las reglas de decisión (ADR-08, ADR-09) antes de ver resultados; revisó y ejecutó
  el código; contrastó cada cifra de los documentos con los archivos de `reports/` y los notebooks ejecutados; decidió qué conclusiones sostener.

## Compromiso
Toda cifra reportada sale de un archivo generado por el código del repositorio (`reports/`, `notebooks/`, `mlflow.db`) y puede reproducirse con
`python -m src.run_tf1`. El grupo es responsable de poder explicar y defender cada decisión y conclusión (ver `docs/11_preguntas_defensa.md`).
