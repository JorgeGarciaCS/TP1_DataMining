# Arquitectura de la solución

![Arquitectura](../reports/tf1/figures/arquitectura.png)

```text
Usuario (tutor/bienestar) → App Streamlit | API FastAPI → src/inference.py (validación de 30 columnas)
   → pipeline serializado [FirstSemesterFeatures → ColumnTransformer → LogReg elastic-net]
   → probabilidad → umbral 0.241 (fijado en OOF) → alerta + nivel (Bajo/Medio/Alto)
   → perfil más cercano (K-Means) → explicación SHAP local → pantalla / JSON
```

| Componente | Archivo | Responsabilidad |
| :--- | :--- | :--- |
| Configuración | `src/config.py` | Rutas, semillas, grupos de columnas, política de umbral. Única fuente de verdad. |
| Datos | `src/data.py` | Carga, objetivo binario, exclusión del 2.º semestre, split congelado con hashes. |
| Features | `src/features.py`, `src/pipelines/preprocessor.py` | Transformaciones dentro del pipeline (sin fuga). |
| Modelos | `src/models.py` | Fábrica de baselines, modelos TP1 y TF1 (lee `models/best_params_tf1.json`). |
| Experimentos | `src/experiments.py` | Optuna + CV 5x5 + selección + MLflow. |
| Perfiles | `src/profiles.py`, `src/clustering.py` | K-Means/PCA (análisis) y segmentador liviano (inferencia). |
| Modelo final | `src/train_final.py` | Entrena v1.0 con todo train; guarda artefactos y `MODELO_FINAL.json`. |
| Evaluación | `src/evaluate_test.py` | Evaluación única por etapa (TP1/TF1) con registro y verificación. |
| Interpretación / errores | `src/interpret.py`, `src/error_analysis.py` | SHAP, permutación, análisis de errores. |
| Inferencia | `src/inference.py` | Capa compartida: validación, predicción, nivel de riesgo, perfil, explicación. |
| App | `app/streamlit_app.py` | Formulario individual, lote CSV, ficha del modelo. |
| API | `api/main.py` | `/health`, `/model-info`, `/predict`, `/predict/csv`, `/explain`. |
| Orquestación | `src/run_tf1.py` | Reproduce todo el TF1 en orden. |

**Garantías verificadas por tests (`pytest tests/`):** el 2.º semestre no entra; train y test no se intersectan; los hashes del split
no cambian; la app/API producen exactamente las probabilidades del pipeline evaluado; el umbral de la app es el de OOF; las explicaciones suman la predicción.
