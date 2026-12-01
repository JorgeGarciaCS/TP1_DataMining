# Informe Técnico Final (TF1) — Sistema de Alerta Temprana de Deserción Universitaria al Cierre del Primer Semestre

**Universidad Peruana de Ciencias Aplicadas (UPC)**
**Curso:** CC209 — Data Mining Tools · **Ciclo:** 2026-2
**Docente:** Carlos Fernando Montoya Cubas
**Integrantes:** Jorge Garcia, Jose Villanueva, Aldair Rivas
**Fecha:** 1 de diciembre de 2026 · **Versión del modelo:** `logreg_tuned v1.0-tf1`

---

## Índice

1. [Resumen ejecutivo e introducción](#1-resumen-ejecutivo-e-introducción)
2. [Definición del problema, datos y prevención de fuga](#2-definición-del-problema-datos-y-prevención-de-fuga)
    - [2.1 Pregunta principal, formulación y criterios de utilidad](#21-pregunta-principal-formulación-y-criterios-de-utilidad)
    - [2.2 Procedencia del dataset y diccionario de variables](#22-procedencia-del-dataset-y-diccionario-de-variables)
    - [2.3 Hallazgos del EDA y decisiones de calidad de datos](#23-hallazgos-del-eda-y-decisiones-de-calidad-de-datos)
    - [2.4 Partición, flujo anti-fuga y verificación por ablación](#24-partición-flujo-anti-fuga-y-verificación-por-ablación)
3. [Evolución respecto al Trabajo Parcial (TP1 → TF1)](#3-evolución-respecto-al-trabajo-parcial-tp1--tf1)
4. [Experimentación sistemática, selección y calibración](#4-experimentación-sistemática-selección-y-calibración)
    - [4.1 Diseño experimental y seguimiento con MLflow](#41-diseño-experimental-y-seguimiento-con-mlflow)
    - [4.2 Comparación de modelos en validación cruzada 5×5](#42-comparación-de-modelos-en-validación-cruzada-55)
    - [4.3 Selección de modelo y calibración del umbral](#43-selección-de-modelo-y-calibración-del-umbral)
5. [Técnica adicional: segmentación con K-Means y PCA](#5-técnica-adicional-segmentación-con-k-means-y-pca)
6. [Interpretabilidad del modelo](#6-interpretabilidad-del-modelo)
    - [6.1 Importancia global: SHAP, permutación y coeficientes](#61-importancia-global-shap-permutación-y-coeficientes)
    - [6.2 Lectura crítica y precauciones de interpretación](#62-lectura-crítica-y-precauciones-de-interpretación)
    - [6.3 Explicaciones locales sobre casos reales](#63-explicaciones-locales-sobre-casos-reales)
7. [Evaluación final en test congelado y análisis de errores](#7-evaluación-final-en-test-congelado-y-análisis-de-errores)
    - [7.1 Desempeño en el conjunto de prueba congelado](#71-desempeño-en-el-conjunto-de-prueba-congelado)
    - [7.2 Análisis de falsos positivos, falsos negativos y segmentos](#72-análisis-de-falsos-positivos-falsos-negativos-y-segmentos)
8. [Arquitectura, aplicación, despliegue y reproducibilidad](#8-arquitectura-aplicación-despliegue-y-reproducibilidad)
9. [Matriz de decisiones de herramientas](#9-matriz-de-decisiones-de-herramientas)
10. [Conclusiones, limitaciones, riesgos y trabajo futuro](#10-conclusiones-limitaciones-riesgos-y-trabajo-futuro)
11. [Declaración de uso de IA generativa](#11-declaración-de-uso-de-ia-generativa)
12. [Referencias](#12-referencias)

---

## 1. Resumen ejecutivo e introducción

La deserción universitaria en los primeros ciclos genera costos académicos, emocionales y financieros tanto para el estudiante como para la institución. Intervenir a tiempo —mediante tutorías académicas, acompañamiento psicológico o apoyo socioeconómico— requiere identificar a los estudiantes en riesgo **antes** de que abandonen formalmente la carrera.

Este proyecto desarrolla una solución completa y reproducible de ciencia de datos orientada a responder una pregunta operativa concreta: **al cierre del primer semestre académico, ¿qué estudiantes presentan alto riesgo de abandonar la carrera (`Dropout`), de manera que la oficina de bienestar estudiantil pueda priorizar tutorías superando a una regla trivial del dominio?**

Partiendo de los 4 424 registros del repositorio UCI *Predict students' dropout and academic success* (Realinho et al., 2021) y excluyendo estrictamente las 6 variables del segundo semestre para evitar fuga temporal, se construyó un flujo modular en `scikit-learn` evaluado mediante validación cruzada estratificada repetida 5×5 (`3 539` estudiantes de entrenamiento) y validado una única vez por etapa sobre un conjunto de prueba congelado (`885` estudiantes, verificado por hash SHA-256).

Los resultados principales del Trabajo Final (TF1) son:

- **Desempeño frente a referencias:** el modelo final seleccionado (regresión logística con regularización *elastic-net* ajustada con Optuna, `logreg_tuned v1.0-tf1`) obtiene un **PR-AUC de 0.862 ± 0.019** en validación cruzada 5×5 (25 folds) y **0.875** (IC 95 % `[0.841, 0.905]`) en el conjunto de prueba congelado, superando ampliamente al azar (`0.321`) y a la regla de dominio «0 unidades aprobadas → deserción» (`0.504 ± 0.021`).
- **Capacidad operativa:** con el umbral calibrado exclusivamente en validación fuera de muestra (`0.241`), el sistema detecta al **86.3 %** de los desertores reales en test (`VP = 245`, `FN = 39`) con una precisión de **68.6 %** (`FP = 112`, `VN = 489`), generando aproximadamente **40 alertas por cada 100 estudiantes** evaluados. Las probabilidades están calibradas (puntaje de Brier `0.097` en test).
- **Parsimonia basada en evidencia:** ni *HistGradientBoosting* ajustado con Optuna (`0.857 ± 0.017`) ni un ensamble *soft-voting* logística + HGB (`0.865 ± 0.018`) superaron a la logística por encima de la variabilidad entre folds (regla pre-declarada ADR-08).
- **Diagnóstico de fallas y perfiles:** el clustering K-Means (`k = 3`, ARI `0.99`) reveló que el principal punto ciego del modelo ocurre en el perfil *Avance completo* (60.6 % del alumnado), donde pierde al **49.7 %** de los desertores en OOF (**47.0 %** en test) porque más de la mitad aprobó todas sus asignaturas del primer semestre y el 99.4 % tenía su pensión al día. Por el contrario, el **58.8 %** de los falsos positivos en OOF (**61.6 %** en test) corresponde a alumnos *Enrolled* que aún no logran graduarse a tiempo.
- **Despliegue funcional:** el mismo pipeline serializado alimenta una aplicación web interactiva en Streamlit (100 % *offline*, en español, con formulario individual, carga por lotes y explicación SHAP local) y una API REST en FastAPI (`/predict`, `/predict/csv`, `/explain`), empaquetables con Docker y protegidas por 15 pruebas automatizadas en `pytest`.

---

## 2. Definición del problema, datos y prevención de fuga

### 2.1 Pregunta principal, formulación y criterios de utilidad

| Dimensión | Definición del proyecto |
| :--- | :--- |
| **Contexto y necesidad** | Priorizar los recursos limitados de tutoría y bienestar estudiantil al cierre del 1.er semestre para reducir el abandono universitario temprano. |
| **Unidad de análisis** | Estudiante de pregrado matriculado al término de su primer semestre académico. |
| **Pregunta principal** | Con la información sociodemográfica, financiera, de admisión y académica disponible al cierre del 1.er semestre, ¿qué estudiantes tienen mayor probabilidad de desertar, superando la heurística «no aprobó ninguna unidad»? |
| **Tipo de problema** | Clasificación supervisada binaria: `dropout = 1` (*Dropout*, 32.1 %) frente a `dropout = 0` (*Enrolled* + *Graduate*, 67.9 %, ADR-04). |
| **Métrica principal** | **PR-AUC** (*Average Precision*), por enfocarse en la clase positiva minoritaria y penalizar las falsas alarmas mejor que ROC-AUC (Saito & Rehmsmeier, 2015). Complementada con ROC-AUC y puntaje de Brier. |
| **Criterio de utilidad** | Alcanzar **recall OOF ≥ 85 %** maximizando la precisión (ADR-09) y superar significativamente a la regla trivial de dominio (ADR-08). |

### 2.2 Procedencia del dataset y diccionario de variables

El conjunto de datos proviene del UCI Machine Learning Repository (*Predict students' dropout and academic success*, ID 697; Realinho et al., 2021, DOI `10.24432/C5MC89`; artículo asociado Realinho et al., 2022), bajo licencia **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Reúne **4 424 estudiantes** de diez cohortes (2008–2019) de múltiples carreras de pregrado del Instituto Politécnico de Portalegre (Portugal), con **36 variables predictoras originales** y la variable objetivo `Target` (`Dropout`, `Enrolled`, `Graduate`).

Siguiendo la recomendación de Gebru et al. (2021) y el marco de prevención de fugas de Kapoor & Narayanan (2023), se definió explícitamente el instante de predicción al **final del 1.er semestre**. En ese momento no existen las 6 variables correspondientes al 2.º semestre, por lo que fueron excluidas desde la carga inicial (`src/config.py`), dejando **30 variables utilizables de entrada**.

#### Diccionario completo de las 30 variables de entrada

**A. Dimensión demográfica y familiar (10 variables)**

| Variable original | Tipo | Descripción y dominio / codificación |
| :--- | :--- | :--- |
| `Marital status` | Categórica nominal | Estado civil (1: Soltero/a, 2: Casado/a, 3: Viudo/a, 4: Divorciado/a, 5: Unión de hecho, 6: Separado/a legalmente). |
| `Nacionality` | Categórica nominal | País de nacionalidad codificado (1: Portuguesa, 2: Alemana, 6: Española, 41: Brasileña, etc.). |
| `Displaced` | Binaria (0/1) | Estudiante desplazado fuera de su localidad de origen (1: Sí, 0: No). |
| `Gender` | Binaria (0/1) | Sexo del estudiante (1: Hombre, 0: Mujer). |
| `Age at enrollment` | Numérica discreta | Edad al matricularse en años (rango observado: 17 a 70 años). |
| `International` | Binaria (0/1) | Estudiante de movilidad internacional (1: Sí, 0: No). |
| `Mother's qualification` | Categórica nominal | Nivel educativo máximo alcanzado por la madre (códigos 1–44, p. ej., secundaria, técnico, superior, 34: desconocido). |
| `Father's qualification` | Categórica nominal | Nivel educativo máximo alcanzado por el padre (códigos 1–44). |
| `Mother's occupation` | Categórica nominal | Ocupación de la madre según clasificación ISCO (códigos 0–195). |
| `Father's occupation` | Categórica nominal | Ocupación del padre según clasificación ISCO (códigos 0–195). |

**B. Dimensión socioeconómica y soporte institucional (4 variables)**

| Variable original | Tipo | Descripción y dominio / codificación |
| :--- | :--- | :--- |
| `Educational special needs` | Binaria (0/1) | Necesidades educativas especiales registradas (1: Sí, 0: No). |
| `Debtor` | Binaria (0/1) | Mantiene deuda financiera con la institución (1: Sí, 0: No). |
| `Tuition fees up to date` | Binaria (0/1) | Cuotas de pensión/matrícula al día (1: Sí, 0: No). |
| `Scholarship holder` | Binaria (0/1) | Beneficiario de beca de estudios (1: Sí, 0: No). |

**C. Dimensión académica de ingreso (7 variables)**

| Variable original | Tipo | Descripción y dominio / codificación |
| :--- | :--- | :--- |
| `Application mode` | Categórica nominal | Vía o fase de postulación (1: 1.ª fase general, 17: 2.ª fase, 39: mayores de 23 años, 43: cambio de carrera, etc.). |
| `Application order` | Numérica discreta | Orden de preferencia de la carrera al postular (0: 1.ª opción a 9: última opción). |
| `Course` | Categórica nominal | Carrera matriculada (17 programas codificados: 9500 Enfermería, 9147 Administración, 9238 Servicio Social, etc.). |
| `Daytime/evening attendance` | Binaria (0/1) | Modalidad horaria (1: Diurno, 0: Nocturno). |
| `Previous qualification` | Categórica nominal | Tipo de estudios previos (1: Secundaria, 3: Licenciatura, 39: Especialización tecnológica, etc.). |
| `Previous qualification (grade)` | Numérica continua | Calificación de estudios previos (escala portuguesa 0–200). |
| `Admission grade` | Numérica continua | Calificación de admisión (escala portuguesa 0–200). |

**D. Desempeño académico del 1.er semestre (6 variables)**

| Variable original | Tipo | Descripción y dominio / codificación |
| :--- | :--- | :--- |
| `Curricular units 1st sem (credited)` | Numérica discreta | Unidades curriculares convalidadas en el 1.er semestre. |
| `Curricular units 1st sem (enrolled)` | Numérica discreta | Unidades curriculares inscritas en el 1.er semestre. |
| `Curricular units 1st sem (evaluations)` | Numérica discreta | Evaluaciones rendidas en el 1.er semestre. |
| `Curricular units 1st sem (approved)` | Numérica discreta | Unidades curriculares aprobadas en el 1.er semestre. |
| `Curricular units 1st sem (grade)` | Numérica continua | Promedio de notas en unidades aprobadas (escala 0–20; `0` equivale a `approved = 0`, nota no definida). |
| `Curricular units 1st sem (without evaluations)` | Numérica discreta | Unidades inscritas sin registro de evaluaciones en el 1.er semestre. |

**E. Indicadores macroeconómicos regionales (3 variables)**

| Variable original | Tipo | Descripción y dominio / codificación |
| :--- | :--- | :--- |
| `Unemployment rate` | Numérica continua | Tasa de desempleo regional en el periodo de matrícula (%). |
| `Inflation rate` | Numérica continua | Tasa de inflación anual (%). |
| `GDP` | Numérica continua | Variación anual del Producto Interno Bruto (%). |

**F. Variables excluidas por prevención de *data leakage* y variable objetivo**

- **Excluidas (6 variables del 2.º semestre):** `Curricular units 2nd sem (credited)`, `(enrolled)`, `(evaluations)`, `(approved)`, `(grade)` y `(without evaluations)` — no están disponibles al cierre del 1.er semestre (ADR-01).
- **Variable objetivo:** `Target` original (`Dropout`, `Enrolled`, `Graduate`) recodificada como `dropout` (`1` = `Dropout`, `0` = `Enrolled` o `Graduate`).

### 2.3 Hallazgos del EDA y decisiones de calidad de datos

El análisis exploratorio se ejecutó exclusivamente sobre el conjunto de entrenamiento (`train.csv`, `n = 3 539`) guiado por siete preguntas analíticas previas (`docs/04_preguntas_eda.md`). El dataset no presenta valores faltantes técnicos (`0` nulos) ni filas duplicadas (ADR-02). Las principales señales visuales se resumen en las Figuras 1 a 4.

![Figura 1: Distribución de la variable objetivo original en el conjunto de entrenamiento](figures/01_target_distribution.png)

*Figura 1. Distribución de las clases originales (`Target`) en el conjunto de entrenamiento (`n = 3 539`).* **Interpretación:** Los abandonos (`Dropout`) representan el 32.1 % de la muestra (`n = 1 137`), frente a 17.9 % de alumnos aún matriculados (`Enrolled`, `n = 632`) y 50.0 % de graduados (`Graduate`, `n = 1 770`). Este desbalance moderado descarta la exactitud (*accuracy*) como métrica principal y fundamenta el uso de PR-AUC sobre la clase positiva.

![Figura 2: Relación entre condición de deudor y estado final del estudiante](figures/02_debtor_target.png)

*Figura 2. Conteo de estudiantes por condición de deuda (`Debtor`) y estado final (`Target`) en entrenamiento.* **Interpretación:** Entre los estudiantes con deuda (`Debtor = 1`, `n = 413`), el 63.0 % pertenece a la clase `Dropout`, frente al 28.1 % entre quienes no registran deuda (`n = 3 126`). Se decide conservar los indicadores financieros y medir su impacto mediante ablación controlada (ADR-05).

![Figura 3: Distribución de calificaciones del 1.er semestre según estado final](figures/03_1stsem_grade.png)

*Figura 3. Diagramas de caja del promedio de notas del 1.er semestre (`Curricular units 1st sem (grade)`) por clase en entrenamiento.* **Interpretación:** En `Dropout` la mediana y la dispersión inferior caen abruptamente hasta 0. Al auditar los datos en el TF1 se corrigió la narrativa del TP1: en el 100 % de los registros del dataset, `grade == 0` equivale exactamente a `approved == 0`, siendo `9.8` la nota mínima positiva. Es decir, el `0` no significa «rindió y obtuvo nota cero», sino **nota no definida por ausencia de asignaturas aprobadas** (`ADR-03` revisado). Por ello, dentro del transformador `FirstSemesterFeatures` del pipeline se crean las banderas `sin_evaluaciones_1s` y `sin_aprobadas_1s`, y el `0` de `grade` se convierte a `NaN` para imputarlo con la mediana de entrenamiento en modelos lineales sin distorsionar la pendiente numérica.

![Figura 4: Distribución de la edad al ingreso según estado final](figures/04_age_target.png)

*Figura 4. Histograma apilado de `Age at enrollment` por clase en entrenamiento.* **Interpretación:** La mayoría de estudiantes ingresa entre los 17 y 21 años con predominio de graduación; sin embargo, a partir de los 25 años la proporción de abandono supera ampliamente el 50 % (57.2 % entre 25–34 años y 52.1 % en 35+ años), lo que motiva investigar la interacción entre edad, turno y rendimiento mediante clustering en el TF1.

### 2.4 Partición, flujo anti-fuga y verificación por ablación

1. **Partición estratificada y congelamiento:** se dividió el dataset 80/20 estratificado por `Target` con semilla fija `42`, obteniendo `train.csv` (`3 539` filas, 32.13 % `Dropout`) y `test_frozen.csv` (`885` filas, 32.09 % `Dropout`). La integridad del conjunto de prueba se resguarda mediante el manifiesto `data/processed/split_manifest.json` (hash SHA-256 `11c2e35b8d62671d1ca666dfa4655db7cfb9ae300f8e5ee51a909d2cfac1e0dc`) y el script `src/evaluate_test.py`, que impide re-evaluaciones no autorizadas.
2. **Preprocesamiento por familia en `Pipeline`:** implementado en `src/pipelines/preprocessor.py`, todo ajuste ocurre exclusivamente dentro de cada fold de entrenamiento:

    - *Rama lineal:* `FirstSemesterFeatures` → `SimpleImputer(median)` + `StandardScaler` para numéricas; `SimpleImputer(most_frequent)` + `OneHotEncoder(min_frequency=0.01, handle_unknown='infrequent_if_exist')` para las 9 nominales (`102` columnas finales); imputación por moda para binarias y banderas.
    - *Rama de árboles:* reemplaza el OHE por `OrdinalEncoder(min_frequency=0.01)` sin escalado; `HistGradientBoosting` recibe explícitamente las 9 columnas categóricas como nativas (ADR-06).
3. **Pruebas automatizadas anti-fuga (`tests/test_no_leakage.py`):** verifican la ausencia de columnas del 2.º semestre, intersección nula entre `train` y `test`, inalterabilidad del hash de `test_frozen.csv` y ajuste exclusivo de estadísticas de imputación sobre `train`.
4. **Ablación de riesgo prospectivo (ADR-05):** dado que las variables financieras (`Debtor`, `Tuition fees up to date`, `Scholarship holder`) no explicitan fecha de corte en la fuente original, se midió su contribución mediante ablación en CV. Al excluirlas, la PR-AUC de la logística cae `0.038` puntos (IC 95 % `[0.029, 0.048]`), mientras que al excluir las señales de aprobación del 1.er semestre (`approved`, `grade`) cae `0.117` puntos (IC 95 % `[0.101, 0.133]`). Esto confirma que el modelo captura señales reales de avance académico incluso sin variables financieras, aunque se mantiene la advertencia de posible fuga prospectiva como limitación.

---

## 3. Evolución respecto al Trabajo Parcial (TP1 → TF1)

En cumplimiento del apartado 5.2.1 del enunciado, la Tabla 1 documenta explícitamente la evolución técnica y metodológica entre el Trabajo Parcial (v0.1, semana 7) y el Trabajo Final (v1.0, semana 15), especificando la evidencia que motivó cada cambio.

| Elemento | TP1 (v0.1, semana 7) | TF1 (v1.0, semana 15) | Motivo del cambio y evidencia |
| :--- | :--- | :--- | :--- |
| **Preparación y reproducibilidad** | Pipeline funcional en `src/`, pero los notebooks 01–02 referenciaban `Target_Bin` (columna eliminada) y no eran re-ejecutables. | Mismo pipeline sin alterar transformaciones. Notebooks 01–02 regenerados sobre `dropout` y ejecutados de punta a punta; scripts heredados que podían sobrescribir el split movidos a `scripts/legacy_tp1/`. | Reproducibilidad integral exigida por la rúbrica; detectado al auditar el repo en un entorno limpio. |
| **Semántica del `0` en la nota** | La narrativa del TP1 afirmaba que había alumnos que «rinden y sacan 0» (86.6 % de deserción). | Corregido: `grade == 0` ⇔ `approved == 0` en el 100 % de los registros (nota positiva mínima = `9.8`). El `0` denota «nota no definida». | Auditoría directa sobre `train` (`src/features.py`, `notebooks/01_eda.ipynb`). El código ya imputaba `NaN`; se corrigió la interpretación. |
| **Variables** | 30 originales + 2 banderas (`sin_evaluaciones_1s`, `sin_aprobadas_1s`). | Mismas variables. Se evaluó incorporar el clúster K-Means como predictor: Δ PR-AUC = `+0.0001`, IC 95 % `[−0.0006, 0.0010]` → descartado (ADR-13). | Hipótesis verificada mediante CV 5×5 pareada (`notebooks/05_clustering_pca.ipynb`); no se incorporan variables sin aporte. |
| **Modelos e hiperparámetros** | `LogisticRegressionCV` L2 (4 valores de `C`), Random Forest y HGB con hiperparámetros por defecto. | Búsqueda bayesiana con Optuna (40 trials por familia) en logística *elastic-net* y HGB + ensamble *soft-voting*. Elegido: `logreg_tuned` (`C = 0.973`, `l1_ratio = 0.748`; anula 17 de 102 coeficientes). | Plan TF1 y regla pre-declarada ADR-08/ADR-11: el ensamble (+0.0039 por fold, sd `0.0041`) no supera la variabilidad entre folds. |
| **Experimentación** | CV 5×5 + bootstrap; resultados en archivos JSON dispersos. | CV interna (`semilla 2026`) para buscar hiperparámetros y CV externa 5×5 (`semilla 42`) para comparar; **MLflow** registra 92 corridas exitosas en `mlflow.db`. | Trazabilidad sistemática entre configuración y resultado (sección 5.2.2). |
| **Métricas y umbral** | PR-AUC principal, ROC-AUC, Brier, punto de operación (`umbral = 0.242`). | Mismas métricas más **curva de calibración**, IC de Wilson por segmento y tasa de alerta por clase real (*Enrolled*/*Graduate*). Umbral recalibrado en OOF a `0.241`. | La app muestra probabilidades directas al tutor; era indispensable verificar su calibración. |
| **Evaluación en test** | 1.ª evaluación (TP1, v0.1): PR-AUC `0.873`. | 2.ª y última evaluación (TF1, v1.0): PR-AUC `0.875` `[0.841, 0.905]`, en registro separado verificable bit a bit (`--verify --stage tf1`). | Responder al desempeño del modelo final manteniendo trazabilidad sin usar test para decisiones (ADR-14). |
| **Interpretabilidad** | Coeficientes lineales y ablación por bloques. | **SHAP** global y local (Permutation explainer sobre las 30 variables originales), importancia por permutación y coeficientes, con precauciones de colinealidad y cohorte. | Requisito TF1 5.2.4 y necesidad de explicar alertas individuales al tutor. |
| **Análisis de errores** | FNR/FPR preliminar por atributos sensibles. | Desglose de FP por estado real (*Enrolled*/*Graduate*), perfil de FN, errores por clúster, carrera y edad, y verificación de consistencia en test. | Requisito TF1 5.2.5; reveló que el modelo pierde al 50 % de desertores con buen avance académico. |
| **Técnica adicional** | — | **K-Means (`k = 3`) + PCA** sobre variables de perfil. | Requisito TF1 5.2.3 con utilidad real en diagnóstico de errores y contexto de la app. |
| **Despliegue y docs** | — | App **Streamlit** offline + API **FastAPI** sobre `src/inference.py`, `Dockerfile` + `docker-compose.yml`, 15 tests, matriz de herramientas y ADR-10 a ADR-16. | Requisitos TF1 5.2.6–5.2.8 y entregables finales. |

**Lectura honesta de la evolución:** en términos puramente métricos, el PR-AUC casi no varió entre TP1 y TF1 (`0.861 → 0.862` en CV; `0.873 → 0.875` en test). El avance sustantivo del TF1 consiste en haber demostrado con búsqueda sistemática que el techo de desempeño lo impone la información disponible al cierre del 1.er semestre (y no la complejidad del algoritmo), en haber caracterizado con precisión **dónde y por qué falla el modelo**, y en haber materializado la solución en una herramienta usable, explicable y verificada por pruebas.

---

## 4. Experimentación sistemática, selección y calibración

### 4.1 Diseño experimental y seguimiento con MLflow

Para evitar el sesgo de selección de hiperparámetros sin incurrir en una validación anidada completa de `25 × 80 = 2 000` ajustes, se adoptó un esquema de dos niveles (ADR-10):

1. **Búsqueda interna (`INNER_CV_SEED = 2026`):** Optuna (muestreador TPE, `40` trials por familia, CV estratificada de 5 folds) optimizó la regresión logística *elastic-net* y `HistGradientBoosting`.
2. **Evaluación comparativa (`SEED = 42`):** todas las configuraciones candidatas (incluidos los baselines y los modelos del TP1) se evaluaron en los **mismos 25 folds** de la CV repetida 5×5 del TP1, habilitando comparaciones pareadas fold a fold.

Todas las corridas quedaron registradas en el backend local SQLite de MLflow (`mlflow.db`, experimento `TF1_dropout_1er_semestre`), totalizando **92 corridas finalizadas** (`80` trials de Optuna más `8` evaluaciones de CV 5×5, ablaciones y registro de selección/modelo final).

**Hiperparámetros óptimos encontrados en CV interna (`models/best_params_tf1.json`):**

- **`logreg_tuned` (PR-AUC interna `0.860`):** `C = 0.9728`, `l1_ratio = 0.7484`, `class_weight = None` (importancia de `C`: 98.1 %). La penalización L1 dominante anula `17` de las `102` columnas transformadas.
- **`hgb_tuned` (PR-AUC interna `0.858`):** `learning_rate = 0.0375`, `max_iter = 600`, `max_leaf_nodes = 9`, `min_samples_leaf = 19`, `l2_regularization = 0.1645`, `max_features = 0.4644`, `class_weight = "balanced"` (importancia de `learning_rate`: 53.1 %, `max_iter`: 20.8 %).

### 4.2 Comparación de modelos en validación cruzada 5×5

La Tabla 2 resume el desempeño de los ocho modelos evaluados sobre los 25 folds idénticos en entrenamiento (`reports/tf1/cv5x5_resumen.csv`).

| Modelo | PR-AUC (media ± sd) | ROC-AUC (media ± sd) | Brier (media ± sd) | F1@0.5 (media ± sd) |
| :--- | :---: | :---: | :---: | :---: |
| `dummy_prior` (azar por prevalencia) | 0.321 ± 0.001 | 0.500 ± 0.000 | 0.218 ± 0.000 | 0.000 ± 0.000 |
| `regla_aprobadas0` (0 aprobadas → Dropout) | 0.504 ± 0.021 | 0.673 ± 0.015 | 0.229 ± 0.011 | 0.528 ± 0.027 |
| `random_forest` (TP1) | 0.845 ± 0.020 | 0.894 ± 0.014 | 0.113 ± 0.006 | 0.736 ± 0.018 |
| `hist_gb` (TP1) | 0.855 ± 0.018 | 0.899 ± 0.014 | 0.108 ± 0.008 | 0.753 ± 0.023 |
| `hgb_tuned` (HGB + Optuna) | 0.857 ± 0.017 | 0.900 ± 0.014 | 0.112 ± 0.008 | 0.764 ± 0.021 |
| `logreg` (L2, TP1) | 0.861 ± 0.019 | 0.904 ± 0.016 | 0.105 ± 0.008 | 0.762 ± 0.025 |
| **`logreg_tuned` (Elastic-Net + Optuna, elegido)** | **0.862 ± 0.019** | **0.904 ± 0.016** | **0.104 ± 0.008** | **0.763 ± 0.025** |
| `ensemble_lr_hgb` (Soft-Voting LR + HGB) | 0.865 ± 0.018 | 0.907 ± 0.015 | 0.104 ± 0.008 | 0.772 ± 0.020 |

![Figura 5: Distribución de PR-AUC por fold de los modelos candidatos en CV 5×5 pareada](tf1/figures/cv5x5_boxplot_zoom.png)

*Figura 5. Comparación de PR-AUC en los 25 folds (CV 5×5 pareada) entre los modelos de Machine Learning.* **Interpretación:** Todos los modelos superan por más de +0.34 puntos de PR-AUC a la regla trivial `regla_aprobadas0` (`0.504`, fuera de la escala ampliada). Entre `hist_gb`, `hgb_tuned`, `logreg`, `logreg_tuned` y el ensamble, las cajas se solapan ampliamente dentro de la dispersión natural entre folds (~0.018–0.019 de desviación estándar), evidenciando que el rendimiento alcanza una meseta alrededor de `0.86`.

### 4.3 Selección de modelo y calibración del umbral

Como señala Varoquaux (2018), el error estándar simple entre folds subestima la incertidumbre al ignorar el solapamiento de las particiones. Por ello se aplicó la regla de decisión pre-declarada en **ADR-08**: un modelo más complejo solo reemplaza a uno más simple si el intervalo bootstrap pareado al 95 % sobre predicciones OOF excluye el cero **y** la diferencia media por fold supera al menos 1 desviación estándar de las diferencias (`|media| ≥ 1 sd`).

| Comparación (`ensemble_lr_hgb` vs.) | Dif. OOF (IC 95 %) | Dif. por fold (media ± sd) | ¿Supera regla ADR-08? |
| :--- | :---: | :---: | :---: |
| `random_forest` | +0.0223 `[0.0149, 0.0292]` | +0.0207 ± 0.0113 | Sí |
| `hist_gb` | +0.0063 `[0.0026, 0.0100]` | +0.0100 ± 0.0049 | Sí |
| `hgb_tuned` | +0.0051 `[0.0018, 0.0083]` | +0.0084 ± 0.0037 | Sí |
| `logreg` (TP1) | +0.0055 `[0.0022, 0.0090]` | +0.0046 ± 0.0043 | Sí |
| **`logreg_tuned` (TF1)** | **+0.0050 `[0.0018, 0.0085]`** | **+0.0039 ± 0.0041** | **No** (`|media| < sd`) |

Al no cumplirse ADR-08 frente a `logreg_tuned`, y considerando que la logística *elastic-net* mantiene una calibración ligeramente superior frente a `hgb_tuned` (Brier `0.104` vs `0.112`), es más parsimoniosa e interpretable y ofrece latencia mínima en la explicación SHAP, se seleccionó **`logreg_tuned` como modelo final** (ADR-11).

Aplicando la política de umbral pre-declarada (ADR-09: máxima precisión sujeta a recall OOF ≥ `0.85`) sobre las predicciones OOF de `logreg_tuned`, se fijó el umbral operativo en **`0.2407` (`0.241`)**. En OOF (`n = 3 539`) este punto obtiene **recall = 85.1 %**, **precisión = 67.6 %**, **F1 = 0.754** (`VP = 968`, `FP = 464`, `FN = 169`, `VN = 1 938`), lo que equivale a **40.5 alertas por cada 100 estudiantes**.

---

## 5. Técnica adicional: segmentación con K-Means y PCA

Como técnica de la segunda mitad del curso (sección 5.2.3), se aplicó **K-Means** sobre 13 variables representativas del perfil académico, demográfico y financiero en entrenamiento (previa estandarización), junto con **PCA** para su proyección bidimensional (`notebooks/05_clustering_pca.ipynb`, `src/clustering.py`). Su propósito no fue forzar una técnica decorativa, sino responder dos necesidades concretas: (1) probar si los perfiles latentes mejoraban la predicción supervisada y (2) segmentar los errores del modelo y contextualizar al estudiante en la aplicación.

![Figura 6: Selección del número de clústeres k mediante Silhouette e Inercia](tf1/figures/clustering_eleccion_k.png)

*Figura 6. Coeficiente de Silhouette (izquierda) e inercia por método del codo (derecha) para `k = 2..8` en entrenamiento.* **Interpretación:** Aunque la inercia decrece suavemente, **`k = 3`** alcanza el máximo coeficiente de *Silhouette* (`0.227`), con tamaño mínimo de clúster equilibrado (`512` estudiantes) y excelente estabilidad entre semillas aleatorias (**ARI = 0.989**).

| Clúster | Nombre del perfil | `n` (% train) | Tasa de deserción (IC 95 %) | Características medianas / predominantes |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **Sin avance académico — con problemas de pago** | 883 (25.0 %) | **78.5 %** `[0.76, 0.81]` | `0.0` aprobadas de `5` inscritas (tasa aprobación `0 %`), 64.2 % pensión al día, 25.4 % deudores, 8.7 % becados, mediana edad `22` años. |
| **0** | **Avance completo — mayores/nocturno** | 512 (14.5 %) | **30.1 %** `[0.26, 0.34]` | `6.0` aprobadas (tasa `85.7 %`), mediana edad `33` años, solo `42.4 %` turno diurno, 90.6 % pensión al día, 16.6 % deudores. |
| **2** | **Avance completo** | 2 144 (60.6 %) | **13.5 %** `[0.12, 0.15]` | `6.0` aprobadas de `6` inscritas (tasa `100 %`, nota `12.9`), mediana edad `19` años, `99.8 %` diurno, `97.7 %` pensión al día, `34.1 %` becados. |

![Figura 7: Proyección PCA 2D de los perfiles K-Means y deserción real](tf1/figures/clustering_pca.png)

*Figura 7. Plano PCA (39 % de varianza explicada: PC1 = 22 %, PC2 = 17 %) coloreado por perfil K-Means (izquierda) y por deserción real (derecha).* **Interpretación:** Según las cargas (`reports/tf1/pca_cargas.csv`), **PC1** representa el avance académico en el 1.er semestre (`approved` `+0.56`, `tasa_aprobacion_1s` `+0.48`, `enrolled` `+0.46`) y **PC2** separa por edad, turno y trayectoria previa (`Age at enrollment` `+0.44`, `Daytime/evening attendance` `-0.33`, `Previous qualification (grade)` `-0.31`). Los perfiles son descriptivos y presentan solapamiento en la frontera (consistente con silhouette `0.227`), concentrándose la deserción a la izquierda de PC1.

![Figura 8: Tasa de deserción observada por perfil de estudiante](tf1/figures/clustering_dropout_por_cluster.png)

*Figura 8. Prevalencia de deserción por clúster comparada contra la prevalencia global de entrenamiento (32.1 %).* **Interpretación:** Los tres perfiles separan con claridad estratos de riesgo muy distintos: casi cuatro de cada cinco estudiantes del perfil 1 abandonan, frente a menos de uno de cada siete en el perfil 2.

**Prueba de utilidad como predictor (ADR-13):** al incorporar la pertenencia al clúster como variable adicional de `logreg_tuned` en la CV 5×5 pareada (`reports/tf1/clustering_como_variable.json`), la PR-AUC pasó de `0.8615` a `0.8614` (Δ OOF `+0.0001`, IC 95 % `[−0.0006, 0.0010]`, diferencia por fold `−0.0001 ± 0.0010`, gana en `15/25` folds). Al no aportar señal nueva sobre las variables originales, **se descartó como feature predictora** y se conservó mediante un segmentador liviano (`src/profiles.py`, `models/perfil_clusterer_v1.0-tf1.joblib`) para el diagnóstico de errores y la orientación contextual en la interfaz de usuario.

---

## 6. Interpretabilidad del modelo

### 6.1 Importancia global: SHAP, permutación y coeficientes

Siguiendo la sección 5.2.4, se combinaron tres vistas complementarias (`src/interpret.py`, `notebooks/06_interpretabilidad.ipynb`): (1) **SHAP** (*Permutation explainer* en escala de probabilidad sobre las **30 variables originales** en una muestra de `400` estudiantes de entrenamiento, garantizando explicaciones comprensibles para tutores en lugar de 102 columnas OHE); (2) **importancia por permutación** en una partición interna 80/20 de train (`20` repeticiones, métrica PR-AUC); y (3) **coeficientes estandarizados** de la logística *elastic-net*.

La concordancia entre los rankings globales de SHAP y de permutación es alta (**correlación de Spearman `ρ = 0.859`**), validando la estabilidad de las variables dominantes.

| Rango SHAP | Variable (30 originales) | Media \|SHAP\| (pts. prob.) | Signo corr. (valor vs SHAP) | Rango Permutación | Caída PR-AUC (media ± sd) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | `Curricular units 1st sem (approved)` | **0.1851** | −0.932 (más aprobadas → menor riesgo) | **1** | 0.306 ± 0.019 |
| **2** | `Tuition fees up to date` | **0.0535** | −0.952 (al día → menor riesgo) | **3** | 0.061 ± 0.010 |
| **3** | `Curricular units 1st sem (enrolled)` | **0.0520** | +0.880 (más inscritas a igual aprob. → mayor riesgo) | **2** | 0.071 ± 0.012 |
| **4** | `Course` | **0.0471** | nominal | **4** | 0.038 ± 0.005 |
| **5** | `Curricular units 1st sem (grade)` | **0.0397** | −0.953 (mayor nota → menor riesgo) | **5** | 0.035 ± 0.007 |
| **6** | `Unemployment rate` | **0.0342** | +0.949 (efecto cohorte) | **10** | 0.012 ± 0.003 |
| **7** | `Curricular units 1st sem (evaluations)` | **0.0279** | −0.713 | **7** | 0.022 ± 0.007 |
| **8** | `Age at enrollment` | **0.0256** | +0.945 (mayor edad → mayor riesgo) | **11** | 0.011 ± 0.003 |

![Figura 9: Importancia global SHAP sobre las 30 variables originales](tf1/figures/shap_global_bar.png)

*Figura 9. Top-15 variables según `media |SHAP|` en puntos de probabilidad (`n = 400` de entrenamiento).* **Interpretación:** Las unidades aprobadas en el 1.er semestre dominan el modelo con un impacto promedio de `0.185` puntos de probabilidad, casi **3.5 veces** superior al de la segunda variable (`Tuition fees up to date`, `0.054`).

![Figura 10: Gráfico beeswarm de valores SHAP y dirección de efecto](tf1/figures/shap_beeswarm.png)

*Figura 10. Distribución de contribuciones SHAP por individuo y valor de variable (`beeswarm`).* **Interpretación:** Valores bajos de `1S approved` (puntos azules) empujan fuertemente la probabilidad de deserción hacia la derecha (`+0.3` a `+0.5`), al igual que no tener la pensión al día (`0`, azul) o ser hombre (`Gender = 1`, rojo) y tener mayor edad al ingreso.

![Figura 11: Gráficos de dependencia SHAP para unidades aprobadas, pensión y edad](tf1/figures/shap_dependencia.png)

*Figura 11. Relación entre el valor observado y la contribución SHAP en tres predictores clave.* **Interpretación:** Aprobar entre 0 y 4 unidades eleva el riesgo de forma casi monótona, cruzando el umbral neutro alrededor de 5 unidades; no estar al día en la pensión agrega entre `+0.1` y `+0.4` puntos de probabilidad; y la edad incrementa el riesgo progresivamente a partir de los 23–25 años.

### 6.2 Lectura crítica y precauciones de interpretación

1. **Colinealidad del bloque del 1.er semestre:** `approved`, `enrolled`, `evaluations` y `grade` están fuertemente correlacionadas. El signo positivo de `Curricular units 1st sem (enrolled)` (coeficiente estandarizado `+0.970`) refleja una relación **condicional**: manteniendo fijas las asignaturas aprobadas, inscribir más materias implica menor proporción de aprobación, lo que eleva el riesgo. No debe interpretarse como que «matricular menos cursos reduce el abandono».
2. **Efecto cohorte en variables macroeconómicas:** `Unemployment rate` aparece en el puesto 6 de SHAP (`0.034`), pero solo toma 10 valores distintos (uno por cada cohorte anual 2008–2019). Opera como identificador temporal implícito de cohorte y no prueba que el desempleo regional cause deserción estudiantil.
3. **Codificación nominal:** `Course` y `Father's occupation` son variables nominales cuyos códigos enteros carecen de orden; en la logística actúan mediante dummies OHE (por ejemplo, `Course_171` tiene coeficiente `−1.93`, mientras `Course_9853` tiene `+1.38`).
4. **Limitación del *masker* independiente:** el *Permutation explainer* de SHAP sustituye variables de forma independiente, pudiendo evaluar combinaciones académicamente imposibles (p. ej. 12 aprobadas con 2 inscritas). Contrastar con permutación (`ρ = 0.859`) mitiga este riesgo.
5. **Ausencia de causalidad:** todas las contribuciones reflejan asociaciones estadísticas aprendidas en datos observacionales.

### 6.3 Explicaciones locales sobre casos reales

![Figura 12: Explicaciones SHAP locales para tres casos representativos del conjunto de prueba](tf1/figures/shap_casos_locales.png)

*Figura 12. Descomposición SHAP local (`prob_base = 0.278`) para tres estudiantes del conjunto de prueba ya evaluado.* **Interpretación:**

- **Verdadero positivo más seguro (`row_id 3533`, `p = 1.00`, real `Dropout`):** la falta de pago de pensión (`+0.180`), `0` unidades aprobadas (`+0.145`), la condición de deudor (`+0.052`) y la nota no definida (`+0.075`) acumulan evidencia coherente con el dominio.
- **Falso negativo más lejano (`row_id 4244`, `p = 0.002`, real `Dropout`):** aprobó `12` de `12` unidades inscritas (`−0.320` por aprobadas, `+0.194` por inscritas), estudiaba Animación y diseño multimedia (`Course 171`, `−0.161`) y tenía 19 años. Sus registros del 1.er semestre no contenían señal de alarma alguna.
- **Falso positivo más seguro (`row_id 2447`, `p = 0.994`, real `Graduate`):** estudiante de `53` años (`+0.127`) que aprobó solo `2` de `11` unidades inscritas (`+0.327` y `+0.180`) con `7` convalidaciones (`+0.109`); pese al alto riesgo académico inicial, logró graduarse posteriormente.

---

## 7. Evaluación final en test congelado y análisis de errores

### 7.1 Desempeño en el conjunto de prueba congelado

Con el modelo `logreg_tuned v1.0-tf1` y el umbral `0.2407` fijados exclusivamente sobre entrenamiento, se ejecutó una única evaluación final del TF1 sobre el conjunto de prueba congelado (`n = 885`, prevalencia `32.09 %`, `284` desertores), registrada en `reports/test_evaluation_log_tf1.json` (ADR-14).

| Métrica en test (`n = 885`) | Valor puntual (IC 95 % bootstrap) | Comparación con CV 5×5 (train) | Interpretación operativa |
| :--- | :---: | :---: | :--- |
| **PR-AUC** | **0.875** `[0.841, 0.905]` | `0.862 ± 0.019` | Consistente con CV (sin sobreajuste); supera 2.7× al azar (`0.321`). |
| **ROC-AUC** | **0.915** `[0.892, 0.936]` | `0.904 ± 0.016` | Excelente capacidad de ordenamiento global. |
| **Puntaje de Brier** | **0.097** `[0.084, 0.111]` | `0.104 ± 0.008` | Error cuadrático bajo; probabilidades bien calibradas. |
| **Recall (`umbral = 0.241`)** | **86.3 %** (`245 / 284`) | `85.1 %` (OOF) | Detecta a ~86 de cada 100 desertores reales (`FN = 39`). |
| **Precisión (`umbral = 0.241`)** | **68.6 %** (`245 / 357`) | `67.6 %` (OOF) | ~7 de cada 10 alertas corresponden a abandonos reales (`FP = 112`). |
| **F1 / Especificidad** | **0.764** / **81.4 %** (`489 / 601`) | `0.754` / `80.7 %` | Genera **40.3 alertas por cada 100 estudiantes** evaluados. |

![Figura 13: Curva de confiabilidad (calibración) en OOF y conjunto de prueba](tf1/figures/calibracion.png)

*Figura 13. Curva de calibración de probabilidades predichas frente a la frecuencia real de deserción en OOF (azul) y test (naranja), con el umbral operativo (`0.24`).* **Interpretación:** Ambas curvas siguen de cerca la diagonal ideal en todo el rango `[0, 1]`, lo que justifica comunicar la probabilidad predicha al tutor como una medida real de riesgo y no solo como un puntaje de ordenamiento.

### 7.2 Análisis de falsos positivos, falsos negativos y segmentos

El análisis sistemático de fallas (`notebooks/07_analisis_errores.ipynb`, `reports/tf1/errores.json`) distingue rigurosamente entre **evidencia verificada en datos** e **hipótesis explicativas**:

1. **Naturaleza de los Falsos Positivos (FP):** en OOF (`464` FP), el **58.8 %** (`273`) corresponde a estudiantes *Enrolled* y solo el `41.2 %` (`191`) a *Graduate*. El modelo alerta al **43.2 %** de todos los *Enrolled* frente a apenas el **10.8 %** de los *Graduate* (patrón replicado en test: **61.6 %** de los FP son *Enrolled*, con tasa de alerta de `42.6 %` en *Enrolled* vs `9.8 %` en *Graduate*). *Evidencia:* las «falsas alarmas» se concentran en estudiantes con rezago que aún no logran graduarse, por lo que una tutoría preventiva resulta útil incluso cuando no abandonan.

![Figura 14: Distribución de probabilidades predichas según estado real del estudiante](tf1/figures/prob_por_estado_real.png)

*Figura 14. Densidad de probabilidad de deserción predicha en OOF desagregada por las tres clases reales (`Graduate`, `Enrolled`, `Dropout`).* **Interpretación:** Los graduados se concentran claramente por debajo del umbral `0.24` y los desertores cerca de `1.0`, mientras la clase `Enrolled` se distribuye en la zona intermedia de incertidumbre cruzando el umbral operativo.

2. **Perfil de los Falsos Negativos (FN):** en OOF (`169` FN), la mediana académica es de `6` aprobadas de `6` inscritas, nota media `12.8`, edad `19` años y probabilidad media asignada `0.113`; el **52.7 %** aprobó todas sus unidades del 1.er semestre y el **99.4 %** tenía la pensión al día (en test, `39` FN: **51.3 %** aprobó todo y **100 %** tenía pensión al día, frente al `60.0 %` entre los VP). *Hipótesis (no verificable en el dataset):* estos abandonos obedecen a factores ocurridos después del 1.er semestre o no registrados en el expediente administrativo (problemas familiares, inserción laboral, cambio vocacional, salud o traslado).

3. **Desempeño desigual por perfil K-Means y segmentos:**

![Figura 15: Tasa de falsos negativos (FNR) y falsos positivos (FPR) por perfil de estudiante](tf1/figures/errores_por_perfil.png)

*Figura 15. Comparación de FNR y FPR (OOF, umbral `0.241`) entre los tres perfiles obtenidos por K-Means.* **Interpretación:** Existe una asimetría estructural marcada y consistente entre OOF y test:

| Perfil K-Means | `n` (OOF / Test) | Prevalencia | FNR OOF [IC 95 %] | FNR Test [IC 95 %] | FPR OOF [IC 95 %] | FPR Test [IC 95 %] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Avance completo** | 2 144 / 540 | 13.5 % / 12.2 % | **49.7 %** `[0.44, 0.55]` | **47.0 %** `[0.35, 0.59]` | 10.8 % `[0.09, 0.12]` | 10.8 % `[0.08, 0.14]` |
| **Avance completo — mayores/nocturno** | 512 / 137 | 30.1 % / 34.3 % | 11.7 % `[0.08, 0.18]` | 12.8 % `[0.06, 0.25]` | 30.4 % `[0.26, 0.35]` | 35.6 % `[0.26, 0.46]` |
| **Sin avance — con problemas de pago** | 883 / 208 | 78.5 % / 82.2 % | **1.0 %** `[0.00, 0.02]` | **1.2 %** `[0.00, 0.04]` | **81.6 %** `[0.75, 0.86]` | **78.4 %** `[0.63, 0.89]` |

- **Por carrera y atributos sensibles:** con un umbral único (`0.241`), las carreras con baja tasa de deserción concentran mayor FNR —por ejemplo Enfermería (`9500`, prevalencia `14.8 %`, FNR OOF `30.0 %` `[0.22, 0.40]` y `35.7 %` en test) y Servicio Social (`9238`, prevalencia `18.9 %`, FNR OOF `29.6 %` `[0.19, 0.43]` y `36.4 %` en test)—. De forma análoga, los estudiantes becados (prevalencia `12.1 %`) muestran mayor FNR OOF (`44.8 %` vs `11.8 %` en no becados), mientras los mayores de 35 años (`prevalencia 52.1 %`) o varones (`44.9 %`) presentan mayor FPR (`31.3 %` y `32.8 %` respectivamente). Estas disparidades reflejan en parte prevalencias base distintas y subrayan la necesidad de supervisión humana y evaluación formal de equidad antes de un despliegue real.

---

## 8. Arquitectura, aplicación, despliegue y reproducibilidad

Para demostrar que el modelo es utilizable fuera de los notebooks de experimentación (secciones 5.2.6–5.2.8), se diseñó una arquitectura desacoplada donde la aplicación interactiva y el servicio REST comparten una única capa de inferencia (`src/inference.py`).

![Figura 16: Diagrama de arquitectura de entrenamiento e inferencia del sistema](tf1/figures/arquitectura.png)

*Figura 16. Arquitectura del flujo completo: entrenamiento offline reproducible (`python -m src.run_tf1`), persistencia de artefactos en `models/`, e inferencia unificada hacia Streamlit y FastAPI.* **Interpretación:** El mismo artefacto serializado (`dropout_logreg_tuned_v1.0-tf1.joblib`, SHA-256 `51d826bd...c6081`) que se evaluó en `test_frozen.csv` es consumido por ambos puntos de entrada, eliminando divergencias entre experimentación y despliegue.

| Capa / Módulo | Archivo principal | Responsabilidad |
| :--- | :--- | :--- |
| Configuración y datos | `src/config.py`, `src/data.py` | Rutas, semillas, exclusión del 2.º semestre, split congelado y verificación de hashes. |
| Pipeline y modelos | `src/features.py`, `src/pipelines/preprocessor.py`, `src/models.py` | Transformaciones anti-fuga y fábrica de modelos (`best_params_tf1.json`). |
| Experimentación y análisis | `src/experiments.py`, `src/clustering.py`, `src/interpret.py`, `src/error_analysis.py` | Optuna + CV 5×5 + MLflow, K-Means/PCA, SHAP/permutación y análisis de errores. |
| Inferencia compartida | `src/inference.py`, `src/profiles.py`, `src/contexto_app.py` | Validación de 30 columnas, predicción, nivel de riesgo (Bajo/Medio/Alto), perfil cercano y SHAP local. |
| Interfaz Streamlit | `app/streamlit_app.py`, `app/labels.py`, `app/reglas.py` | App web **100 % offline**, interfaz y variables en español, validaciones de consistencia académica, lote CSV y ficha del modelo. |
| Servicio API REST | `api/main.py` | Endpoints `/health`, `/model-info`, `/predict`, `/predict/csv` y `/explain` con validación Pydantic/HTTP 422. |
| Empaquetado y pruebas | `Dockerfile`, `docker-compose.yml`, `tests/` | Contenedores reproducibles y **15 pruebas automatizadas** (anti-fuga, inferencia/API y humo de la app). |

![Figura 17: Pantalla de evaluación individual de la aplicación Streamlit](tf1/figures/app_individual.png)

*Figura 17. Pestaña «Evaluar un estudiante» de la aplicación Streamlit (`app/streamlit_app.py`).* **Interpretación:** El tutor ingresa datos de admisión, situación financiera y rendimiento del 1.er semestre (con validaciones automáticas como `aprobadas ≤ inscritas` y rango de notas `10–20` cuando `aprobadas > 0`) y obtiene de inmediato la probabilidad de deserción (`63 %`), nivel de riesgo (`Alto`), perfil más cercano y desglose SHAP local de factores que suben o bajan el riesgo.

![Figura 18: Pantalla de evaluación por lote CSV en la aplicación Streamlit](tf1/figures/app_lote.png)

*Figura 18. Pestaña «Evaluar un lote (CSV)» con el conjunto de demostración (`25` estudiantes).* **Interpretación:** Permite procesar listas completas al cierre del semestre, identificar rápidamente las alertas prioritarias (`12` alertas, `48 %`), filtrar por riesgo o perfil y descargar los resultados priorizados sin requerir conexión a internet.

### Guía rápida de reproducción y pruebas

```bash
# 1. Instalar dependencias (Python 3.11/3.12)
pip install -r requirements.txt

# 2. Verificar suite completa (15 tests: fuga de datos, inferencia/API y humo de app)
python -m pytest tests/

# 3. Verificar integridad bit a bit de los conjuntos de test congelados (TP1 y TF1)
python -m src.evaluate_test --verify
python -m src.evaluate_test --verify --stage tf1

# 4. Reproducir todo el flujo TF1 (Optuna, CV 5x5, clustering, modelo final, SHAP, errores y notebooks)
python -m src.run_tf1              # ~15 min (o --skip-tune para reutilizar hiperparámetros)

# 5. Ejecutar aplicación web offline, API o contenedores
streamlit run app/streamlit_app.py                  # http://localhost:8501
uvicorn api.main:app --port 8000                    # http://localhost:8000/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db   # explorador de 92 corridas
docker compose up --build                           # app + API en contenedores
```

---

## 9. Matriz de decisiones de herramientas

En cumplimiento de la sección 6 y el entregable 8 del enunciado, la Tabla 3 resume las decisiones técnicas de herramientas adoptadas en el proyecto, contrastadas con sus alternativas (`docs/10_matriz_herramientas.md`).

| Necesidad | Herramienta elegida | Alternativa considerada | Justificación técnica |
| :--- | :--- | :--- | :--- |
| **EDA** | `pandas` + `seaborn`/`matplotlib` guiado por 7 preguntas | `ydata-profiling`, `plotly` | El curso penaliza el auto-EDA sin preguntas; con 3 539 filas y 30 variables, los gráficos estáticos con interpretación tripartita son más claros y auditables. |
| **Preparación** | `Pipeline` + `ColumnTransformer` + `FirstSemesterFeatures` | `pandas` manual pre-split; `feature-engine` | Ajusta imputación, escalado y codificación estrictamente dentro de cada fold (anti-fuga) y asegura paridad exacta en inferencia. |
| **Codificación nominal** | OHE (`min_frequency=0.01`) en lineal / `OrdinalEncoder` + soporte nativo en HGB | Target encoding | Target encoding exige anidamiento para evitar fuga y dificulta interpretar; con ≤ 17 categorías frecuentes por variable, OHE es manejable. |
| **Modelamiento** | Regresión logística *elastic-net* (final); HGB y ensamble como candidatos | XGBoost/LightGBM, Random Forest | HGB comparte el paradigma de histogramas de LightGBM sin dependencias extra; la logística empata con el ensamble dentro de la variabilidad y aporta parsimonia y calibración. |
| **Experimentación** | `optuna` (TPE) + CV 5×5 pareada + bootstrap | `GridSearchCV` / `RandomizedSearchCV` | El espacio de HGB tiene 7 hiperparámetros (grilla inviable); TPE converge en ~25 trials y la CV pareada evalúa significancia real. |
| **Tracking** | `mlflow` con SQLite (`mlflow.db`) | JSON/CSV sueltos (TP1), Weights & Biases | Almacén local en un archivo versionable, 100 % offline y navegable con `mlflow ui`. |
| **Técnica adicional** | K-Means (`k = 3`) + PCA | UMAP, DBSCAN, Gaussian Mixture | Entrega pocos perfiles estables (ARI `0.99`) e interpretables para segmentar errores; PCA basta para proyectar en 2D sin distorsionar distancias globales. |
| **Interpretabilidad** | `shap` (Permutation explainer sobre 30 variables) + permutación + coeficientes | LIME; SHAP lineal en 102 columnas OHE | Explica en variables originales comprensibles para un tutor y funciona sobre cualquier pipeline; se contrasta con permutación por colinealidad. |
| **Despliegue (UI / API)** | `streamlit` + `fastapi` (`uvicorn`) | Gradio, Dash, Flask | Streamlit permite prototipar la demo offline en Python puro; FastAPI aporta validación Pydantic y documentación OpenAPI automática. |
| **Portabilidad y QA** | `Dockerfile` / `docker-compose` + `pip` (`requirements.txt`) + `pytest` | Despliegue en nube, `conda`/`poetry` | Garantiza ejecución idéntica sin depender de internet en la sustentación y protege las garantías anti-fuga y de paridad de inferencia. |

---

## 10. Conclusiones, limitaciones, riesgos y trabajo futuro

Respondiendo explícitamente a las cinco preguntas obligatorias de la sección 5.2.9 del enunciado (`docs/14_conclusiones_limitaciones.md`):

### ¿Qué puede concluirse a partir del proyecto?
1. **Es viable priorizar tutorías al cierre del 1.er semestre con información disponible en ese momento:** la logística *elastic-net* alcanza PR-AUC `0.862 ± 0.019` en CV 5×5 y **`0.875`** `[0.841, 0.905]` en test, superando ampliamente al azar (`0.321`) y a la regla «0 aprobadas» (`0.504`). Con el umbral `0.241` detecta al **86.3 %** de los desertores alertando a 40 de cada 100 estudiantes, con ~7 de cada 10 alertas acertadas.
2. **El avance académico del 1.er semestre domina la predicción**, seguido por el estado de pagos, unidades inscritas, carrera y promedio de notas, con plena coincidencia entre SHAP, permutación (`ρ = 0.859`) y coeficientes.
3. **Mayor complejidad algorítmica no mejora materialmente el desempeño:** HGB ajustado y el ensamble no superan a la logística por encima de la variabilidad entre folds; el límite lo impone la información disponible, no el algoritmo.
4. **Gran parte de los falsos positivos reflejan vulnerabilidad real:** el **58.8 %** de los FP en OOF (`61.6 %` en test) son alumnos *Enrolled* con rezago académico.
5. **Las probabilidades están calibradas** (`Brier = 0.097` en test), permitiendo comunicar el riesgo de forma cuantitativa.

### ¿Qué NO puede concluirse?
- **Causalidad:** que un estudiante becado o con pensión al día deserte menos no prueba que otorgar una beca o regularizar pagos evite mecánicamente la deserción; las variables macroeconómicas actúan como identificadores de cohorte.
- **Cobertura universal de la deserción:** en el perfil *Avance completo* (60.6 % de los alumnos), el modelo no detecta a cerca de la mitad de los desertores (FNR `49.7 %` OOF / `47.0 %` test).
- **Transferibilidad directa a otra institución (como UPC):** el modelo aprendió escalas portuguesas (`0–20` y `0–200`), códigos de carrera y cohortes 2008–2019 de una sola institución.
- **Equidad estadística garantizada entre grupos:** las tasas de error (FNR/FPR) varían por sexo, edad, beca y carrera, y no se aplicó optimización formal de equidad.

### Principales limitaciones de los datos y del modelo
- **De los datos:** muestra de una sola institución (`4 424` filas, `10` cohortes); ausencia de registros de asistencia, actividad en aula virtual (LMS), situación laboral o motivación; fecha de corte no documentada en `Debtor`, `Tuition fees up to date` y `Scholarship holder` (ablación: `−0.038` PR-AUC sin ellas); y agrupación de *Enrolled* con *Graduate* en la clase negativa.
- **Del modelo:** estructura lineal sin interacciones explícitas de orden superior (aunque HGB tampoco logró superar el empate estadístico); umbral único (`0.241`) para perfiles con prevalencias muy dispares (`13.5 %` vs `78.5 %`); supuesto de independencia en el *masker* de SHAP frente a variables colineales; y reutilización del test congelado en dos evaluaciones (TP1 y TF1, aunque sin tomar decisiones de modelado con él).

### Riesgos de utilizar la solución fuera del contexto analizado
- **Deriva de distribución (*data/concept drift*):** cambios curriculares, nuevas carreras o condiciones económicas distintas invalidarían los coeficientes aprendidos.
- **Estigmatización y profecía autocumplida:** etiquetar a un alumno como «alto riesgo» puede sesgar la expectativa docente; el sistema debe emplearse **exclusivamente para ofrecer apoyo**, nunca para sanciones, admisión o retiro de beneficios.
- **Sesgo demográfico y automatización excesiva:** las diferencias en FPR/FNR por edad, sexo o beca requieren que la decisión final recaiga siempre en un tutor humano que interprete el contexto.
- **Privacidad y protección de datos:** aunque la demostración local no almacena registros, un despliegue institucional en Perú exigiría autenticación, control de acceso y cumplimiento de la Ley N.º 29733 de Protección de Datos Personales.

### Trabajo futuro razonable
1. Incorporar variables dinámicas tempranas para reducir los falsos negativos del perfil *Avance completo*: asistencia a clases, interacción en el LMS y encuestas cortas de bienestar a mitad de ciclo.
2. Evaluar umbrales diferenciados por perfil o un enfoque multiclase / análisis de supervivencia (estimar *cuándo* ocurre el abandono).
3. Implementar validación temporal estricta (entrenar en cohortes antiguas y validar en recientes) junto con monitoreo continuo de deriva y auditoría formal de equidad (*equalized odds* / calibración por subgrupo).
4. Ejecutar un piloto con datos históricos de una universidad peruana utilizando este mismo pipeline modular para reentrenar y calibrar desde cero.

---

## 11. Declaración de uso de IA generativa

De acuerdo con la sección 10 del enunciado del Proyecto Integrador (`docs/declaracion_uso_ia.md`), declaramos el uso significativo de herramientas de IA generativa (modelos **Claude** de Anthropic y **Gemini** integrados en Antigravity, y Claude Code para el refinamiento del frontend) como apoyo técnico durante ambas etapas del proyecto:

- **Apoyo técnico en código y documentación:** conversión de rúbricas en checklists, revisión crítica automatizada, refactorización modular de pipelines en `scikit-learn`, implementación de los scripts de experimentación (`src/experiments.py`), clustering (`src/clustering.py`, `src/profiles.py`), interpretabilidad (`src/interpret.py`), análisis de errores (`src/error_analysis.py`), capa de inferencia, interfaz Streamlit en español (`app/labels.py`, `app/reglas.py`), API FastAPI, `Dockerfile`, pruebas automatizadas y redacción/maquetación de documentación técnica.
- **Responsabilidad del grupo:** los integrantes definieron el problema, las preguntas analíticas del EDA y las reglas de decisión (ADR-01 a ADR-16) antes de observar resultados; ejecutaron y validaron los experimentos; auditaron cada cifra reportada contra los archivos generados en `reports/`, `models/` y `mlflow.db`; y asumen íntegramente la autoría intelectual, interpretación, limitaciones y sustentación oral del trabajo.

---

## 12. Referencias

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2623–2631. https://doi.org/10.1145/3292500.3330701
- Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé, H., III, & Crawford, K. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12), 86–92. https://doi.org/10.1145/3458723
- Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804. https://doi.org/10.1016/j.patter.2023.100804
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30, 4765–4774. https://arxiv.org/abs/1705.07874
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. http://jmlr.org/papers/v12/pedregosa11a.html
- Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict students' dropout and academic success* [Conjunto de datos]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89
- Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). Predicting student dropout and academic success. *Data*, 7(11), 146. https://doi.org/10.3390/data7110146
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
- Varoquaux, G. (2018). Cross-validation failure: Small sample sizes lead to large error bars. *NeuroImage*, 180, 68–77. https://doi.org/10.1016/j.neuroimage.2017.06.061
