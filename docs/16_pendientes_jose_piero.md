# TF1 — Lo que falta: guía para Jose y Piero

> Este archivo está en `docs/16_pendientes_jose_piero.md`. Explica en qué estado está el proyecto, cómo correrlo y qué le toca a cada uno.
> **Jose:** frontend (la app de Streamlit). **Piero:** informe, documentación y entrega. **Ambos:** presentación y ensayo.
> Fecha de entrega: semana 15. El enunciado completo está en `MATERIAL_CURSO/Proyecto_Integrador_Data_Mining_Tools_TP_TF.pdf`.

---

## 0. Estado actual (qué ya está hecho, no rehacerlo)

| Pieza | Dónde | Estado |
|---|---|---|
| Experimentación (Optuna + CV 5x5 + MLflow) | `src/experiments.py`, `notebooks/04`, `mlflow.db` | ✅ terminado |
| Modelo final v1.0 (logística elastic-net) + umbral 0.241 | `models/`, `reports/tf1/experimentos.json` | ✅ terminado, **no reentrenar** |
| Evaluación final del test (una sola vez) | `reports/test_evaluation_log_tf1.json` | ✅ terminado, **no volver a evaluar** |
| Clustering + PCA, SHAP, análisis de errores | `notebooks/05-07`, `reports/tf1/` | ✅ terminado |
| App Streamlit + API FastAPI + Docker | `app/`, `api/`, `src/inference.py` | ✅ funcionan, **se pueden mejorar (Jose)** |
| Docs: evolución, herramientas, ADRs, conclusiones, defensa | `docs/09-15` | ✅ borrador completo, **revisar (Piero)** |
| Informe técnico | `reports/informe_tf1.md` | 🟡 borrador en Markdown, **falta pulirlo y darle formato (Piero)** |
| Presentación | Slides interactivo (link de Jorge) + `reports/presentacion_tf1.pptx/.pdf` | 🟡 lista, falta ensayar y ajustar expositores |

**Cifras oficiales.** Si una cifra no está en esta tabla, se saca del archivo indicado; no se escribe de memoria:

| Cifra | Valor | Fuente |
|---|---|---|
| PR-AUC CV 5x5 (modelo final) | 0.862 ± 0.019 | `reports/tf1/cv5x5_resumen.csv` (fila `logreg_tuned`) |
| PR-AUC test | 0.875 [0.841, 0.905] | `reports/test_evaluation_log_tf1.json` |
| Recall / precisión test | 86.3 % / 68.6 % | ídem, `punto_operacion` |
| VP / FP / FN / VN test | 245 / 112 / 39 / 489 | ídem |
| Umbral | 0.241 | `reports/tf1/experimentos.json` |
| Regla "0 aprobadas" (baseline) | 0.504 | `reports/tf1/cv5x5_resumen.csv` |
| Perfiles (clúster) | 78 % / 30 % / 14 % de deserción | `reports/tf1/clustering_perfiles.csv` |
| FNR en perfil "Avance completo" | 50 % (OOF), 47 % (test) | `reports/tf1/errores.json` |

---

## 1. Puesta en marcha (los dos, 10 minutos)

```bash
git pull
python -m venv .venv
.venv\Scripts\activate                 # Windows
pip install -r requirements.txt        # hay paquetes nuevos: optuna, mlflow, shap, streamlit, fastapi...
pytest tests/                          # deben pasar 10 tests
python -m src.evaluate_test --verify --stage tf1   # debe decir "IDÉNTICO al registro"
streamlit run app/streamlit_app.py     # http://localhost:8501
```

Si algo de esto falla, avisen a Jorge **antes** de tocar código.

**Reglas de oro**
1. No reentrenar ni cambiar el modelo, el umbral ni `src/inference.py::predict` (la app debe dar exactamente las probabilidades evaluadas; lo verifica `tests/test_inference_api.py`).
2. No correr `src/evaluate_test.py` sin `--verify` ni nada de `scripts/legacy_tp1/` (puede sobrescribir el test congelado).
3. Trabajen en una rama (`git checkout -b jose-frontend` / `piero-informe`), hagan commits chicos y corran `pytest tests/` antes de cada push.
4. Si usan IA (Antigravity, Claude, etc.), anótenlo en `docs/declaracion_uso_ia.md`.

---

## 2. Jose — Frontend (app Streamlit)

Archivo principal: `app/streamlit_app.py`. Toda la lógica de predicción y explicación vive en `src/inference.py` (`DropoutPredictor.predict`, `.explain`, `.model_card`). La app solo debe **presentar**.

### Prioridad alta (hacer sí o sí)

| # | Tarea | Detalle | Cómo saber que está listo |
|---|---|---|---|
| J1 | **Nombres de variables en español** en el gráfico SHAP y en las tablas | Crear un diccionario `LABELS_ES` (p. ej. en `src/inference.py` o `app/labels.py`): `"Curricular units 1st sem (approved)" → "Unidades aprobadas (1.er sem.)"`, `"Tuition fees up to date" → "Pensión al día"`, etc. Usarlo **solo para mostrar**, nunca para renombrar columnas de entrada. | En la app ya no aparece ningún nombre de columna en inglés. |
| J2 | **Valores legibles en la explicación** | En vez de `Tuition fees up to date = 1`, mostrar `Pensión al día: Sí`; carrera con su nombre (`COURSE_LABELS`), sexo, turno, etc. | Un tutor entiende el gráfico sin leer el diccionario de datos. |
| J3 | **Tema visual** con la paleta de la presentación | Crear `.streamlit/config.toml`: `primaryColor="#D9622B"`, `backgroundColor="#F7F6F1"`, `secondaryBackgroundColor="#E8EDF4"`, `textColor="#13233F"`, `font="sans serif"`. | La app y las diapositivas se ven como un solo producto. |
| J4 | **Validaciones del formulario** | Además de "aprobadas ≤ inscritas": evaluaciones ≥ aprobadas; si aprobadas > 0, el promedio debe estar entre 10 y 20; si aprobadas = 0, el promedio se fuerza a 0 (ya se hace, pero mostrarlo). Mensajes claros en español. | No se puede enviar un alumno imposible. |
| J5 | **Contexto del riesgo** junto a la probabilidad | Mostrar la tasa de aprobación del alumno (aprobadas/inscritas) y una frase: "La deserción promedio de su perfil es X %" (los números están en `reports/tf1/clustering_perfiles.csv`; cópienlos a `models/MODELO_FINAL.json` o léanlos de ahí). Aclarar que el perfil es el "más cercano". | Un alumno con 3 de 6 aprobadas no queda etiquetado solo como "Avance completo" sin explicación. |
| J6 | **Lote CSV más útil** | Filtros por nivel de riesgo y perfil; histograma de probabilidades con la línea del umbral; botón de descarga **solo de las alertas**; resaltar filas con riesgo alto. | Se puede responder "¿a quién llamo primero?" en 10 segundos. |
| J7 | **Pestaña "Sobre el modelo" sin cifras escritas a mano** | Leer métricas de `models/<meta>.json` (ya tiene `cv` y `test`) y mostrar 2-3 figuras de `reports/tf1/figures/` (calibración, errores por perfil, SHAP global) con una frase de interpretación cada una. Incluir la sección de limitaciones. | Si cambiara el modelo, la pestaña se actualiza sola. |

### Prioridad media (si hay tiempo)

| # | Tarea | Detalle |
|---|---|---|
| J8 | Etiquetas para otras categóricas | `Application mode`, `Previous qualification`, ocupaciones y nivel educativo de los padres, nacionalidad: tomar los nombres del diccionario de UCI (página del dataset, sección *Variables*) y guardarlos en un `app/labels.py`. Mostrar solo los códigos que existen en `models/shap_background.csv`. |
| J9 | Modo "usar API" | Un `st.toggle` y la variable `API_URL` para que la app llame a `uvicorn api.main:app` en vez de cargar el modelo. Sirve para mostrar la arquitectura en la demo. El modo local sigue siendo el predeterminado (plan B sin red). |
| J10 | Test de humo de la app | `tests/test_app.py` con `streamlit.testing.v1.AppTest`: abre la app, envía el formulario y verifica que aparece la probabilidad; carga el CSV de ejemplo y verifica 25 filas. |
| J11 | Capturas nuevas | Cuando la app quede lista, reemplazar `reports/tf1/figures/app_individual.png`, `app_explicacion.png` y `app_lote.png` (1400×900 aprox.) y pedirle a Jorge que actualice la diapositiva de la demo. |

### No hacer
- No calcular la probabilidad ni el SHAP en la app: siempre `pred.predict(...)` y `pred.explain(...)`.
- No mostrar "causas" ni frases como "deserta porque…": son asociaciones del modelo.
- No agregar login, base de datos ni despliegue en la nube: fuera de alcance.

---

## 3. Piero — Informe, documentación y entrega

### Prioridad alta

| # | Tarea | Detalle | Cómo saber que está listo |
|---|---|---|---|
| P1 | **Informe técnico final** a partir de `reports/informe_tf1.md` | Agregar portada (curso, docente, integrantes, fecha), índice, introducción, metodología, resultados con figuras de `reports/tf1/figures/` (cada figura numerada y con una frase de interpretación debajo), conclusiones (`docs/14`), referencias en APA (`docs/08`). Si el docente pide Word o PDF, exportarlo y guardarlo en `reports/`. | Cumple las secciones 5.2.1 a 5.2.9 del enunciado; nada se queda en "ver archivo X" sin resumirlo. |
| P2 | **Verificar cada cifra** del informe, el README y la presentación contra la tabla de la sección 0 | Hacer una pasada con la tabla al lado; corregir cualquier número distinto. | Cero cifras sin fuente. |
| P3 | **Integrantes** | Si Piero es parte del grupo, agregarlo en `README.md`, el informe, `docs/declaracion_uso_ia.md` y la portada de la presentación (avisar a Jorge). | Mismos nombres en todos los entregables. |
| P4 | **Revisión de redacción** de `docs/10`, `docs/12`, `docs/14` y `docs/11` | Ortografía, tono académico, sin repetir. No cambiar decisiones ni cifras. | Se leen como escritos por el grupo. |
| P5 | **Documento de decisiones de herramientas** (entregable 8) | Ya existe en `docs/10_matriz_herramientas.md`; verificar que el informe lo incluya o lo enlace en un párrafo. | El docente lo encuentra sin buscar. |

### Prioridad media

| # | Tarea | Detalle |
|---|---|---|
| P6 | Diccionario de variables en el informe | Tabla con las 30 variables de entrada (nombre, tipo, significado) a partir de `docs/03_problema_y_dataset.md` y la página de UCI. |
| P7 | Limpieza del repo | Revisar que `README.md` describa la estructura real; que no queden archivos sueltos sin explicar; que `.gitignore` excluya `.venv/`. |
| P8 | Checklist de entrega | Recorrer `docs/15_checklist_tf1.md` y marcar cada ítem con su evidencia. Dar acceso al repo al docente y crear la etiqueta `git tag tf1` en el commit entregado. |

---

## 4. Los dos — Presentación y ensayo

- La presentación interactiva está en Slides (Jorge comparte el enlace). Tiene animaciones, apariciones por clic y una diapositiva con un barrido de umbral que corre sola. Desde *Share › Export* se descarga en **PPTX o PDF** para entregarla. También está la versión estática en `reports/presentacion_tf1.pptx/.pdf`.
- Las notas de cada diapositiva dicen quién expone y cuánto dura: **Jorge** (problema, diseño, evolución, herramientas, conclusiones), **Jose** (experimentos, umbral, clustering, SHAP, casos), **Aldair** (errores, test, arquitectura, demo). Si Piero expone, redistribuir y avisar.
- Tiempo total: **12 minutos con la demo incluida**. Ensayen con cronómetro al menos dos veces.
- **Plan B de la demo:** la app corre sin internet. Si falla, usar la diapositiva de capturas y el `notebooks/08`.
- Cada integrante debe poder responder las preguntas de `docs/11_preguntas_defensa.md` (TP1 y TF1), no solo las de su parte.

---

## 5. Orden sugerido

1. Hoy: puesta en marcha (sección 1) y lectura de este archivo y de `docs/12` y `docs/14`.
2. Jose: J1 → J3 → J2 → J4 → J5 → J6 → J7 (luego J8-J11). Piero: P3 → P1 → P2 → P4 → P5 (luego P6-P8).
3. Dos días antes: congelar código, capturas nuevas, ensayo completo.
4. Día de entrega: `pytest tests/`, `--verify` de TP1 y TF1, push, `git tag tf1`, enlace al docente.

¿Dudas sobre el modelo, los datos o una cifra? Preguntarle a Jorge antes de cambiar algo.
