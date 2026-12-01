# Evolución TP1 → TF1

Tabla exigida por el enunciado (5.2.1). Cada cambio indica la evidencia o retroalimentación que lo motivó.

| Elemento | TP1 (v0.1, semana 7) | TF1 (v1.0, semana 15) | Motivo del cambio (evidencia) |
| :--- | :--- | :--- | :--- |
| **Preparación** | Pipeline lineal/árboles con `FirstSemesterFeatures`; notebooks 01-02 usaban la columna `Target_Bin` (ya inexistente) y no eran re-ejecutables. | Mismo pipeline (sin cambios en las transformaciones). Notebooks 01-02 regenerados sobre `dropout`, ejecutados de punta a punta; scripts antiguos que podían **sobrescribir el split congelado** (`setup_split.py`, `eda.py`) movidos a `scripts/legacy_tp1/`. | Reproducibilidad (rúbrica: 2 pts). Detectado al re-ejecutar el repo en un entorno limpio. |
| **Interpretación del 0 en la nota** | EDA del TP1 afirmaba que había alumnos que "rinden y sacan 0" (86.6 % de deserción). | Corregido: `nota = 0` ⇔ `aprobadas = 0` en el 100 % de los casos; la nota mínima positiva es 9.8. El 0 significa "nota no definida". | Verificación directa en train (notebook 01, P3-P4). El código ya lo trataba bien (ADR-03 revisado); la narrativa no. |
| **Variables** | 30 originales + 2 banderas. | Iguales. Se probó agregar el **perfil (clúster K-Means)** como variable: Δ PR-AUC = +0.0001, IC95 [−0.0006, 0.0010] → **descartado**. | Hipótesis verificada con CV 5x5 pareada (notebook 05). No se agregan variables que no aportan. |
| **Modelo(s)** | `LogisticRegressionCV` L2 (4 valores de C), RF y HGB con hiperparámetros a mano. | Optuna (80 trials) sobre logística **elastic-net** y HGB + ensamble soft-voting. Elegido: **logística elastic-net** (C = 0.97, l1_ratio = 0.75; anula 17/102 coeficientes). | Plan TF1 (doc 07). Selección por regla pre-declarada ADR-08: el ensamble fue +0.004 PR-AUC mejor en promedio pero la diferencia no supera la variabilidad entre folds. |
| **Experimentación** | CV 5x5 + bootstrap; resultados en JSON sueltos. | CV interna (semilla 2026) para buscar, CV externa 5x5 (semilla 42) para comparar; **MLflow** registra 90+ corridas (cada trial, cada CV, la selección). | Rúbrica TF1 "experimentación trazable": cada resultado se asocia a una configuración. |
| **Métricas** | PR-AUC principal, ROC-AUC, Brier, punto de operación. | Iguales + **curva de calibración**, IC de Wilson por segmento, tasa de alerta por estado real (Enrolled/Graduate). | Las probabilidades se muestran en la app: había que verificar que fueran confiables. |
| **Umbral** | 0.242 (recall OOF ≥ 0.85). | 0.241 con la misma política sobre el OOF del nuevo modelo. | Política sin cambios; se recalcula porque cambió el modelo. |
| **Evaluación en test** | 1 evaluación (logística v0.1): PR-AUC 0.873. | 2.ª y última (v1.0): PR-AUC **0.875** [0.841, 0.905]; registro separado; el del TP1 se conserva y se sigue verificando bit a bit. | El test no se usó para elegir nada; se registra por etapa para trazabilidad. |
| **Interpretabilidad** | Coeficientes y ablación (financieras, aprobadas). | **SHAP** global y local (30 variables originales), permutación, coeficientes; precauciones (colinealidad, efecto cohorte de variables macro). | Requisito TF1 5.2.4. |
| **Análisis de errores** | FNR/FPR por atributos sensibles (preliminar). | FP por estado real, perfil de FN, errores por **perfil (clúster)**, carrera y edad; casos difíciles; confirmación en test. | Requisito TF1 5.2.5. Hallazgo principal: el modelo pierde al 50 % de los desertores con buen rendimiento en 1S. |
| **Técnica adicional** | — | **K-Means + PCA** para perfiles y diagnóstico de errores. | Requisito TF1 5.2.3, con uso concreto (no decorativo). |
| **Despliegue** | — | **Streamlit** (formulario + CSV + explicación SHAP) y **FastAPI** (`/predict`, `/predict/csv`, `/explain`), misma capa `src/inference.py`; Dockerfile + compose. | Requisito TF1 5.2.6. |
| **Documentación** | README TP1, ADR-01 a ADR-04. | README final, ADR-10 a ADR-16, matriz de herramientas, arquitectura, conclusiones/limitaciones, informe TF1, tests de inferencia/API. | Requisito TF1 5.2.8. |

**Lectura honesta:** el desempeño predictivo **no mejoró de forma material** (0.861 → 0.862 en CV; 0.873 → 0.875 en test). La evolución está en
la solidez de la evidencia (búsqueda sistemática que confirma que no hay mejoras fáciles), en entender **dónde y por qué falla** el modelo y en convertirlo en una herramienta usable.
