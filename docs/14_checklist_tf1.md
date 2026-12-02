# Checklist TF1 — rúbrica → evidencia en el repositorio

| Criterio (pts) | Qué pide | Evidencia |
| :--- | :--- | :--- |
| Evolución respecto al TP1 (2) | Tabla explícita de cambios con motivo | `docs/12_evolucion_tp1_tf1.md`, diapositiva 3 |
| Flujo completo y calidad técnica (3) | Solución integrada, reproducible, sin errores conceptuales | `src/run_tf1.py`, `tests/` (15 tests), notebooks 01-08 ejecutados sin errores, `docs/13_arquitectura.md` |
| Experimentación y comparación (3) | CV, tuning, tracking; configuración ↔ resultado | `notebooks/04`, `src/experiments.py`, `mlflow.db`, `reports/tf1/cv5x5_*.csv`, `models/best_params_tf1.json` |
| Evaluación y análisis de errores (3) | Métricas apropiadas, FP/FN, segmentos, hipótesis vs evidencia | `notebooks/07`, `notebooks/08`, `reports/tf1/errores*.{json,csv}`, `reports/test_evaluation_log_tf1.json` |
| Interpretabilidad (2) | Técnica pertinente + lectura crítica + precauciones | `notebooks/06`, `reports/tf1/interpretabilidad*.{json,csv}` |
| Decisiones de herramientas (2) | Matriz con alternativas y justificación | `docs/10_matriz_herramientas.md`, ADR-10 a ADR-16 en `docs/09_registro_decisiones.md` |
| Aplicación / despliegue (3) | App o API funcional conectada al pipeline | `app/streamlit_app.py`, `api/main.py`, `src/inference.py`, `Dockerfile`, `tests/test_inference_api.py`, `tests/test_app.py` |
| Reproducibilidad y documentación (2) | README completo, dependencias, artefactos | `README.md`, `requirements.txt`, `models/`, `reports/informe_tf1.{md,pdf,docx}` |

| Requisito adicional del enunciado | Evidencia |
| :--- | :--- |
| Técnica de la 2.ª mitad, justificada | K-Means + PCA (`notebooks/05`, ADR-12/13) |
| Diagrama de arquitectura | `reports/tf1/figures/arquitectura.png` |
| Conclusiones: qué sí / qué no / limitaciones / riesgos / trabajo futuro | `docs/14_conclusiones_limitaciones.md`, diapositiva 13 |
| Presentación PDF/PPTX (12 min con demo) | `reports/presentacion_tf1.pptx` y `.pdf` (14 diapositivas, notas con expositor y tiempos) |
| Plan de contingencia de la demo | App 100 % offline; capturas en diapositiva 11; notebook 08 |
| Declaración de uso de IA | `docs/declaracion_uso_ia.md` |

## Pendiente del grupo (no automatizable)
- [ ] Leer `docs/11_preguntas_defensa.md` (TP1 + TF1) y repartir las preguntas.
- [ ] Ensayar la demo en la laptop que se usará (instalar `requirements.txt`, abrir la app una vez antes de exponer).
- [ ] Revisar y ajustar la asignación de expositores en las notas de la presentación.
- [ ] Hacer commit y push del repositorio y verificar que el docente tenga acceso.
