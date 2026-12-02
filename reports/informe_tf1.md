# Alerta Temprana de Deserción Universitaria al Cierre del Primer Semestre — Informe Técnico Final (TP1 + TF1)

**Universidad Peruana de Ciencias Aplicadas (UPC)**
**Curso:** Data Mining Tools – CC209 · **Ciclo:** 2026-2
**Docente:** Carlos Fernando Montoya Cubas
**Integrantes:** Jorge Garcia, Jose Villanueva, Aldair Rivas
**Fecha:** 1 de diciembre de 2026 · **Versión final:** `logreg_tuned v1.0-tf1`

> **Propósito del documento.** Este informe integra de manera autónoma y verificable el desarrollo completo del Proyecto Integrador, desde el planteamiento inicial y el Trabajo Parcial (TP1, secciones 1–10) hasta la experimentación sistemática, técnica adicional, interpretabilidad, análisis de errores, despliegue y conclusiones del Trabajo Final (TF1, secciones 11–19), junto con la matriz de herramientas, la declaración de uso de IA generativa y las referencias bibliográficas.

---

## Índice

- **Parte I — Trabajo Parcial (TP1)**
    - [1. Definición del problema](#1-definición-del-problema)
    - [2. Dataset y procedencia](#2-dataset-y-procedencia)
    - [3. Análisis exploratorio de datos (EDA)](#3-análisis-exploratorio-de-datos-eda)
    - [4. Calidad y preparación de datos](#4-calidad-y-preparación-de-datos)
    - [5. Separación de los datos](#5-separación-de-los-datos)
    - [6. Flujo reproducible de preprocesamiento](#6-flujo-reproducible-de-preprocesamiento)
    - [7. Baseline](#7-baseline)
    - [8. Modelos preliminares](#8-modelos-preliminares)
    - [9. Evaluación preliminar](#9-evaluación-preliminar)
    - [10. Estado del proyecto y plan hacia el TF1](#10-estado-del-proyecto-y-plan-hacia-el-tf1)
- **Parte II — Trabajo Final (TF1)**
    - [11. Evolución respecto al TP1](#11-evolución-respecto-al-tp1)
    - [12. Experimentación sistemática](#12-experimentación-sistemática)
    - [13. Técnica o herramienta adicional (K-Means + PCA)](#13-técnica-o-herramienta-adicional-k-means--pca)
    - [14. Interpretabilidad](#14-interpretabilidad)
    - [15. Análisis de errores y evaluación final](#15-análisis-de-errores-y-evaluación-final)
    - [16. Aplicación o despliegue](#16-aplicación-o-despliegue)
    - [17. Arquitectura de la solución](#17-arquitectura-de-la-solución)
    - [18. Reproducibilidad, documentación y matriz de herramientas](#18-reproducibilidad-documentación-y-matriz-de-herramientas)
    - [19. Conclusiones y limitaciones](#19-conclusiones-y-limitaciones)
- **Cierre y anexos**
    - [20. Declaración de uso de IA generativa](#20-declaración-de-uso-de-ia-generativa)
    - [21. Referencias](#21-referencias)

---

## Parte I — Trabajo Parcial (TP1)

## 1. Definición del problema

El abandono universitario temprano constituye un problema operativo, académico y financiero relevante para las instituciones de educación superior y para los propios estudiantes. Cuando una universidad detecta tarde a quienes atraviesan dificultades académicas o económicas durante sus primeros ciclos, las medidas de retención pierden efectividad. Contar con una alerta temprana al finalizar el primer semestre permite a la oficina de bienestar estudiantil y tutoría asignar recursos limitados —tutorías académicas, seguimiento psicosocial y orientación sobre becas o pagos— antes de que el estudiante formalice su retiro.

| Elemento | Formulación del proyecto |
| :--- | :--- |
| **Contexto** | Deserción estudiantil universitaria en los primeros ciclos académicos, donde se concentra el mayor riesgo de abandono y la intervención oportuna aún es viable. |
| **Necesidad** | Priorizar de manera objetiva qué estudiantes requieren acompañamiento de bienestar estudiantil o tutoría al cierre del 1.er semestre, optimizando un presupuesto institucional finito. |
| **Unidad de análisis** | Un estudiante universitario de pregrado matriculado al término de su primer semestre académico. |
| **Pregunta principal** | Con la información demográfica, socioeconómica, de admisión y de rendimiento disponible al cierre del 1.er semestre, ¿qué estudiantes presentan alto riesgo de abandonar la carrera (`Dropout`), de modo que pueda priorizarse su intervención superando la regla trivial «no aprobó ninguna unidad»? |
| **Tipo de problema** | Clasificación supervisada binaria: `dropout = 1` (*Dropout*, 32.1 %) frente a `dropout = 0` (*Enrolled* + *Graduate*, 67.9 %, ADR-04). |
| **Utilidad esperada** | Un sistema de alerta temprana que genere un listado priorizado por probabilidad de abandono y explicaciones locales comprensibles para tutores, reduciendo falsas alarmas operativas. |
| **Criterio de utilidad** | Capturar al menos **85 % de los desertores reales** (`recall OOF ≥ 0.85`) con la mayor precisión posible (ADR-09), y superar con significancia estadística tanto al azar como a la regla de dominio «0 aprobadas» (ADR-08). |

---

## 2. Dataset y procedencia

### 2.1 Ficha de procedencia, licencia y limitaciones conocidas

- **Fuente y procedencia:** UCI Machine Learning Repository, conjunto *Predict students' dropout and academic success* (ID 697), donado por el Instituto Politécnico de Portalegre, Portugal (Realinho et al., 2021; DOI `10.24432/C5MC89`; estudio asociado en Realinho et al., 2022).
- **Número de observaciones y variables:** **4 424 estudiantes** y **36 variables predictoras originales** más la variable objetivo `Target`. Tras excluir las **6 variables del 2.º semestre** por indisponibilidad temporal al momento de predicción (ADR-01), quedan **30 variables utilizables**.
- **Período temporal:** diez cohortes académicas consecutivas entre **2008 y 2019**.
- **Variable objetivo:** `Target` original con tres categorías (`Dropout` = 32.1 %, `Enrolled` = 17.9 %, `Graduate` = 50.0 %), binarizada como `dropout` (`1 = Dropout`, `0 = Enrolled` o `Graduate`) por foco operativo en retención (ADR-04).
- **Licencia:** *Creative Commons Attribution 4.0 International* (**CC BY 4.0**), que permite su uso, reproducción y adaptación con atribución a los autores originales.
- **Limitaciones conocidas del dataset:** (1) proviene de una única institución portuguesa con escalas de notas propias (`0–20` y `0–200`) y códigos curriculares locales; (2) incluye atributos sensibles (`Gender`, `Nacionality`, `Marital status`, `Age at enrollment`, `Scholarship holder`), lo que exige vigilar disparidades entre grupos; (3) las variables financieras (`Debtor`, `Tuition fees up to date`, `Scholarship holder`) carecen de fecha de corte explícita; y (4) no recoge asistencia, uso del aula virtual, situación laboral ni factores motivacionales.
- **Justificación de idoneidad:** a pesar de sus límites de transferibilidad directa, el dataset resulta altamente idóneo para diseñar y validar el flujo completo de Data Science del curso: ofrece un volumen robusto de observaciones reales multicohorte, combina dimensiones heterogéneas (demográfica, financiera, admisión, rendimiento temprano y entorno macro), permite definir un punto de corte temporal realista al cierre del 1.er semestre y plantea un desbalance moderado no trivial.

### 2.2 Diccionario de variables

**A. Dimensión demográfica y familiar (10 variables)**

| Variable original | Tipo | Descripción y dominio / codificación |
| :--- | :--- | :--- |
| `Marital status` | Categórica nominal | Estado civil (1: Soltero/a, 2: Casado/a, 3: Viudo/a, 4: Divorciado/a, 5: Unión de hecho, 6: Separado/a legalmente). |
| `Nacionality` | Categórica nominal | País de nacionalidad codificado (1: Portuguesa, 2: Alemana, 6: Española, 41: Brasileña, etc.). |
| `Displaced` | Binaria (0/1) | Estudiante desplazado fuera de su ciudad de origen (1: Sí, 0: No). |
| `Gender` | Binaria (0/1) | Sexo del estudiante (1: Hombre, 0: Mujer). |
| `Age at enrollment` | Numérica discreta | Edad al matricularse en años (rango observado: 17 a 70 años). |
| `International` | Binaria (0/1) | Estudiante de movilidad internacional (1: Sí, 0: No). |
| `Mother's qualification` | Categórica nominal | Nivel educativo máximo de la madre (códigos 1–44, p. ej. 1: secundaria, 3: licenciatura, 34: desconocido). |
| `Father's qualification` | Categórica nominal | Nivel educativo máximo del padre (códigos 1–44). |
| `Mother's occupation` | Categórica nominal | Ocupación laboral materna según clasificación ISCO (códigos 0–195). |
| `Father's occupation` | Categórica nominal | Ocupación laboral paterna según clasificación ISCO (códigos 0–195). |

**B. Dimensión socioeconómica y soporte institucional (4 variables)**

| Variable original | Tipo | Descripción y dominio / codificación |
| :--- | :--- | :--- |
| `Educational special needs` | Binaria (0/1) | Presenta necesidades educativas especiales registradas (1: Sí, 0: No). |
| `Debtor` | Binaria (0/1) | Mantiene deuda financiera con la institución (1: Sí, 0: No). |
| `Tuition fees up to date` | Binaria (0/1) | Cuotas de matrícula/pensión al día (1: Sí, 0: No). |
| `Scholarship holder` | Binaria (0/1) | Beneficiario de beca de estudios (1: Sí, 0: No). |

**C. Dimensión académica de ingreso (7 variables)**

| Variable original | Tipo | Descripción y dominio / codificación |
| :--- | :--- | :--- |
| `Application mode` | Categórica nominal | Vía o fase de admisión (1: 1.ª fase general, 17: 2.ª fase, 39: mayores de 23 años, 43: cambio de carrera, etc.). |
| `Application order` | Numérica discreta | Orden de preferencia de la carrera al postular (0: 1.ª opción a 9: última opción). |
| `Course` | Categórica nominal | Carrera profesional matriculada (17 programas: 9500 Enfermería, 9147 Administración, 9238 Servicio Social, etc.). |
| `Daytime/evening attendance` | Binaria (0/1) | Turno horario de cursado (1: Diurno, 0: Nocturno). |
| `Previous qualification` | Categórica nominal | Nivel formativo previo (1: Secundaria, 3: Licenciatura, 39: Especialización tecnológica, etc.). |
| `Previous qualification (grade)` | Numérica continua | Calificación de estudios previos (escala portuguesa 0–200). |
| `Admission grade` | Numérica continua | Nota obtenida en la postulación/admisión (escala portuguesa 0–200). |

**D. Desempeño académico del 1.er semestre (6 variables)**

| Variable original | Tipo | Descripción y dominio / codificación |
| :--- | :--- | :--- |
| `Curricular units 1st sem (credited)` | Numérica discreta | Unidades curriculares convalidadas en el 1.er semestre. |
| `Curricular units 1st sem (enrolled)` | Numérica discreta | Unidades curriculares inscritas en el 1.er semestre. |
| `Curricular units 1st sem (evaluations)` | Numérica discreta | Evaluaciones rendidas en el 1.er semestre. |
| `Curricular units 1st sem (approved)` | Numérica discreta | Unidades curriculares aprobadas en el 1.er semestre. |
| `Curricular units 1st sem (grade)` | Numérica continua | Promedio de notas en unidades aprobadas (escala 0–20; `0` ⇔ `approved = 0`, nota no definida). |
| `Curricular units 1st sem (without evaluations)` | Numérica discreta | Unidades inscritas sin evaluaciones rendidas en el 1.er semestre. |

**E. Indicadores macroeconómicos regionales (3 variables)**

| Variable original | Tipo | Descripción y dominio / codificación |
| :--- | :--- | :--- |
| `Unemployment rate` | Numérica continua | Tasa de desempleo regional en el periodo de matrícula (%). |
| `Inflation rate` | Numérica continua | Tasa de inflación anual (%). |
| `GDP` | Numérica continua | Variación anual del Producto Interno Bruto (%). |

**F. Variables excluidas por prevención de *data leakage* y variable objetivo**

- **Excluidas (6 variables del 2.º semestre):** `Curricular units 2nd sem (credited)`, `(enrolled)`, `(evaluations)`, `(approved)`, `(grade)` y `(without evaluations)` — no existen al momento de predecir (fin del 1.er semestre, ADR-01).
- **Variable objetivo:** `Target` original (`Dropout`, `Enrolled`, `Graduate`) → `dropout` (`1` = `Dropout`, `0` = `Enrolled` o `Graduate`).

---

## 3. Análisis exploratorio de datos (EDA)

Para evitar un análisis exploratorio automático sin propósito, el EDA se ejecutó **exclusivamente sobre el conjunto de entrenamiento** (`train.csv`, `n = 3 539`) a partir de siete preguntas analíticas formuladas antes de graficar (`docs/04_preguntas_eda.md`):

1. **Desbalance de la variable objetivo:** ¿Cuál es la proporción de `Dropout` frente a `Enrolled` y `Graduate` y cómo condiciona la métrica?
2. **Impacto económico:** ¿Cómo se asocian `Tuition fees up to date`, `Debtor` y `Scholarship holder` con el abandono?
3. **Rendimiento académico temprano:** ¿Cómo difiere `Curricular units 1st sem (grade)` entre desertores y no desertores, y qué significa el valor `0`?
4. **Carga académica:** ¿Qué ocurre con quienes aprueban una baja proporción (o cero) de las unidades inscritas en el 1.er semestre?
5. **Edad y perfil demográfico:** ¿Influye `Age at enrollment` en la tasa de deserción?
6. **Factores macroeconómicos:** ¿Las variables macro muestran un efecto continuo o solo variación entre cohortes?
7. **Colinealidad:** ¿Existe alta correlación entre las variables curriculares del 1.er semestre que afecte a modelos lineales?

![Figura 1: Distribución de la variable objetivo original en entrenamiento](figures/01_target_distribution.png)

*Figura 1. Distribución de clases originales (`Target`) en el conjunto de entrenamiento (`n = 3 539`).* **Lo que muestran los datos:** `Dropout` suma `1 137` alumnos (`32.1 %`), `Enrolled` `632` (`17.9 %`) y `Graduate` `1 770` (`50.0 %`). **Interpretación y decisión:** el desbalance moderado (32 % positivos) hace engañosa la exactitud (*accuracy*, que daría 67.9 % prediciendo todo negativo); se adopta **PR-AUC** sobre la clase `Dropout` como métrica principal sin reponderar clases por defecto (ADR-04, ADR-07).

![Figura 2: Condición de deudor frente al estado final del estudiante](figures/02_debtor_target.png)

*Figura 2. Conteo de estudiantes por condición de deuda (`Debtor`) y `Target` en entrenamiento.* **Lo que muestran los datos:** entre los deudores (`Debtor = 1`, `n = 413`), el **63.0 %** abandona (`260/413`), frente al **28.1 %** entre los no deudores (`877/3 126`). Asimismo, quienes no tienen la pensión al día concentran una tasa de abandono muy superior a la media. **Interpretación y decisión:** el estrés financiero aparece fuertemente asociado al abandono; como el diccionario original no documenta la fecha exacta de corte de las variables financieras, se mantienen con verificación obligatoria mediante ablación (ADR-05).

![Figura 3: Calificaciones del primer semestre por estado final](figures/03_1stsem_grade.png)

*Figura 3. Distribución de `Curricular units 1st sem (grade)` por estado final en entrenamiento.* **Lo que muestran los datos:** mientras `Graduate` y `Enrolled` se concentran entre `11` y `14` puntos (sobre 20) con mediana alrededor de `13` y `12`, `Dropout` presenta una cola masiva en `0`. Una auditoría directa en `train` verificó que `grade == 0` equivale a `approved == 0` en el **100 %** de los registros (la nota positiva mínima es `9.8`), y que la deserción alcanza `68.5 %` cuando no se rinden evaluaciones (`sin_evaluaciones_1s = 1`). **Interpretación y decisión:** el `0` en la nota no representa «sacó cero en el examen», sino **nota no definida por ausencia de asignaturas aprobadas** (corrección documentada del TP1 al TF1); por tanto, se crean banderas binarias de ausencia y se reemplaza `grade = 0` por `NaN` para imputación por mediana dentro del pipeline (ADR-03 revisado).

![Figura 4: Distribución de edad al ingreso según estado final](figures/04_age_target.png)

*Figura 4. Histograma apilado de `Age at enrollment` por clase en entrenamiento.* **Lo que muestran los datos:** el ingreso se concentra entre los 17 y 21 años (`2 038` alumnos con ≤ 20 años, tasa de abandono `21.6 %`), pero a partir de los 25 años la deserción supera la mitad de los casos (`57.2 %` en 25–34 años y `52.1 %` en 35+ años). **Interpretación y decisión:** los estudiantes adultos o mayores enfrentan barreras distintas (laborales, familiares, turno nocturno); esto justifica incluir la edad como variable continua sin truncar y explorar perfiles heterogéneos mediante clustering en el TF1.

Respecto a las preguntas 4, 6 y 7 del EDA: (a) los estudiantes con `0` unidades aprobadas concentran el grueso del abandono temprano, aunque persisten desertores que sí aprueban asignaturas; (b) `Unemployment rate`, `Inflation rate` y `GDP` toman únicamente **10 valores distintos** (uno por cohorte anual), por lo que funcionan como marcadores de cohorte más que como choques individuales; y (c) existe fuerte colinealidad entre `enrolled`, `evaluations`, `approved` y `grade`, lo que se maneja mediante regularización en el modelo lineal en lugar de PCA previo para no perder interpretabilidad directa.

---

## 4. Calidad y preparación de datos

En línea con el principio de no inventar problemas donde el dataset original ya está curado (ADR-02), la Tabla 1 documenta el diagnóstico real sobre `train.csv` (`0` valores nulos técnicos y `0` filas duplicadas) y todas las decisiones de calidad implementadas en código (`src/data.py`, `src/features.py`, `src/pipelines/preprocessor.py`).

| Aspecto analizado | Detección y evidencia | Decisión implementada | Justificación | Alternativa descartada / riesgo |
| :--- | :--- | :--- | :--- | :--- |
| **1. Valores faltantes y duplicados** | `train.isna().sum() = 0` y `duplicated() = 0` (categorías desconocidas ya codificadas como enteros, p. ej. `34` o `99`). | Mantener los registros íntegros e incorporar `SimpleImputer` (`median` / `most_frequent`) dentro del `Pipeline`. | Respeta la curaduría original y blinda la inferencia futura si llegan registros incompletos. | Inyectar NAs artificiales (falsificaría los datos) o no incluir imputador (fallaría en producción). |
| **2. Tipos de datos y categorías raras** | 9 variables nominales (`Course`, `Nacionality`, `Application mode`, ocupaciones/estudios de padres, etc.) vienen codificadas como enteros sin orden. | Tratarlas como categóricas nominales: `OneHotEncoder(min_frequency=0.01, handle_unknown='infrequent_if_exist')` en lineal; `OrdinalEncoder(min_frequency=0.01)` en árboles. | Evita falsa relación ordinal en modelos lineales y agrupa categorías con `< 1 %` de frecuencia para prevenir sobreajuste y errores ante categorías nuevas en test. | OHE sin `min_frequency` (explosión dimensional) o *target encoding* (riesgo de fuga si no se anida). |
| **3. Valores extremos / regla lógica (`grade = 0`)** | En 100 % de filas, `grade == 0` ⇔ `approved == 0`; nota positiva mínima = `9.8`. Edad hasta `70` años es válida (cupo >23 años). | Conservar todos los registros; crear `sin_evaluaciones_1s` y `sin_aprobadas_1s`; convertir `grade` en `NaN` cuando `approved == 0` para imputar la mediana de train. | Separa la señal estructural («no aprobó ninguna») de la escala continua de notas (`9.8–20`), evitando distorsionar la pendiente lineal. | Eliminar `grade = 0` (destruiría la señal más fuerte) o dejar `0` numérico (sesgaría la regresión lineal). |
| **4. Colinealidad del 1.er semestre** | Alta correlación entre `enrolled`, `evaluations`, `approved` y `grade`. | Conservar las columnas y aplicar `StandardScaler` + regularización L2/*elastic-net* en la familia lineal. | Preserva la trazabilidad directa por variable para SHAP e inferencia. | Aplicar PCA antes de modelar (ocultaría los factores accionables para bienestar estudiantil). |
| **5. Desbalance y binarización** | `Dropout` = `32.1 %` frente a `Enrolled` (`17.9 %`) + `Graduate` (`50.0 %`). | Binarizar `dropout` (`1 = Dropout`, `0 = otro`); evaluar con **PR-AUC** y operar mediante calibración de umbral OOF (`recall ≥ 0.85`). | Alinea el objetivo con la prioridad operativa de detectar deserción y mantiene probabilidades calibradas (Brier). | Usar *accuracy* (optimismo engañoso) o SMOTE por defecto (distorsiona la calibración probabilística). |

---

## 5. Separación de los datos

- **Estrategia y proporciones:** partición *Holdout* estratificada por `Target` (`80 %` entrenamiento / `20 %` prueba congelada, `SEED = 42`), generando `data/interim/train.csv` (**3 539 estudiantes**, `1 137` desertores = `32.13 %`) y `data/processed/test_frozen.csv` (**885 estudiantes**, `284` desertores = `32.09 %`).
- **Razón de la elección:** dado el tamaño tabular moderado (`4 424` filas), reservar 20 % para prueba ciega mantiene suficiente potencia estadística en test (`IC 95 %` acotado) y permite usar **validación cruzada estratificada repetida 5×5** (25 folds) sobre el 80 % de entrenamiento para reducir la varianza de estimación durante la selección de modelos.
- **Medidas contra *data leakage* (Kapoor & Narayanan, 2023):**
    1. Exclusión temporal de las 6 variables del 2.º semestre (`src/config.py`).
    2. Congelamiento de `test_frozen.csv` con registro de hash SHA-256 (`11c2e35b8d62671d1ca666dfa4655db7cfb9ae300f8e5ee51a909d2cfac1e0dc`) en `split_manifest.json` y bloqueo de re-evaluación automática (`src/evaluate_test.py`).
    3. Ajuste estricto de estadísticos (imputación, escalado, frecuencias OHE y selección de umbral OOF) dentro de los folds de `train`.
    4. Verificación automática mediante `tests/test_no_leakage.py` (4 pruebas) y ablación de variables financieras (`ADR-05`: sin financieras la PR-AUC cae `0.038`, IC 95 % `[0.029, 0.048]`; sin `approved`/`grade` cae `0.117`, IC 95 % `[0.101, 0.133]`).

---

## 6. Flujo reproducible de preprocesamiento

Todo el preprocesamiento está encapsulado en `src/pipelines/preprocessor.py` y `src/features.py` mediante `Pipeline` y `ColumnTransformer` de `scikit-learn`, garantizando que las transformaciones se ajusten únicamente con los datos de entrenamiento de cada fold y que el artefacto serializado replique exactamente los mismos pasos en inferencia:

- **Paso 1 (`ColumnDropper`):** permite ejecutar ablaciones reproducibles dentro del pipeline sin alterar archivos base.
- **Paso 2 (`FirstSemesterFeatures`, sin estado):** crea las banderas `sin_evaluaciones_1s` y `sin_aprobadas_1s` y convierte `Curricular units 1st sem (grade)` en `NaN` cuando `approved == 0`.
- **Paso 3 (`ColumnTransformer`, diferenciado por familia):**
    - **Rama `linear` (Regresión Logística):** numéricas → `SimpleImputer(median)` + `StandardScaler`; 9 nominales → `SimpleImputer(most_frequent)` + `OneHotEncoder(min_frequency=0.01, handle_unknown='infrequent_if_exist')` (`102` columnas totales); binarias y banderas → `SimpleImputer(most_frequent)`.
    - **Rama `tree` (Random Forest / HistGradientBoosting):** nominales → `SimpleImputer(most_frequent)` + `OrdinalEncoder(min_frequency=0.01, handle_unknown='use_encoded_value', unknown_value=-1)` sin escalado; numéricas y binarias → `SimpleImputer`. En `HistGradientBoosting` las 9 columnas ordinales se declaran como categóricas nativas (`categorical_features`, ADR-06).

---

## 7. Baseline

Para responder si el modelado predictivo aporta valor real frente a referencias triviales o reglas de negocio existentes, se definieron dos baselines en `src/models.py`:

1. **`dummy_prior` (`DummyClassifier` estratificado / por prevalencia):** representa el desempeño al azar respetando la prevalencia de entrenamiento (`32.1 %`), fijando el piso teórico de PR-AUC en **0.321 ± 0.001** y ROC-AUC en **0.500**.
2. **`regla_aprobadas0` (heurística de dominio):** regla determinista «si el estudiante aprobó `0` unidades curriculares en el 1.er semestre → `Dropout`; en caso contrario → retención». En CV 5×5 obtiene **PR-AUC = 0.504 ± 0.021**, ROC-AUC = `0.673 ± 0.015`, Brier = `0.229 ± 0.011` y F1@0.5 = `0.528 ± 0.027`.

Esta regla captura de manera trivial a quienes abandonan sin aprobar ningún curso, pero es ciega frente a estudiantes que aprueban parcialmente o mantienen deudas y factores de riesgo combinados.

---

## 8. Modelos preliminares

En el TP1 se compararon tres familias de aprendizaje supervisado sobre la misma CV repetida 5×5 estratificada (`SEED = 42`, `25` folds sobre `train.csv`), coherentes con la naturaleza tabular mixta del problema:

- **Regresión Logística L2 (`LogisticRegressionCV`):** modelo lineal regularizado con búsqueda interna de `C` sobre 4 valores (`Cs=4`), acoplado a la rama `linear` (OHE + estandarización). Adecuada para espacios dispersos tras One-Hot Encoding y altamente interpretable y calibrada.
- **Random Forest (`RandomForestClassifier`):** ensamble *bagging* de árboles de decisión (`300` árboles) acoplado a la rama `tree` (sin soporte categórico nativo en scikit-learn 1.4).
- **HistGradientBoosting (`HistGradientBoostingClassifier`):** *boosting* basado en histogramas (misma familia algorítmica que LightGBM), con soporte nativo para las 9 variables categóricas nominales y captura automática de interacciones no lineales.

---

## 9. Evaluación preliminar

Para el desbalance del 32.1 % se priorizó **PR-AUC** (complementada con ROC-AUC, puntaje de Brier y matriz de confusión operativa), dado que PR-AUC evalúa directamente el compromiso entre exhaustividad (*recall*) y precisión de las alertas emitidas (Saito & Rehmsmeier, 2015). Asimismo, siguiendo a Varoquaux (2018), la comparación entre modelos se realizó mediante **diferencias pareadas e intervalos bootstrap al 95 % sobre predicciones OOF**, y no comparando desviaciones estándar independientes entre folds.

| Modelo preliminar (TP1) | PR-AUC CV 5×5 | ROC-AUC CV 5×5 | Comparación bootstrap pareada (OOF) |
| :--- | :---: | :---: | :--- |
| `dummy_prior` | 0.321 ± 0.001 | 0.500 ± 0.000 | Referencia mínima (azar). |
| `regla_aprobadas0` | 0.504 ± 0.021 | 0.673 ± 0.015 | Referencia de dominio. |
| `random_forest` | 0.845 ± 0.020 | 0.894 ± 0.014 | Supera al baseline, pero por debajo de LogReg/HGB. |
| `hist_gb` | 0.855 ± 0.018 | 0.899 ± 0.014 | Empate estadístico vs `logreg` (`−0.0008`, IC 95 % `[−0.0070, 0.0054]`). |
| **`logreg` (L2, elegida en TP1)** | **0.861 ± 0.019** | **0.904 ± 0.016** | **+0.358** sobre `regla_aprobadas0` (`[0.335, 0.379]`) y **+0.546** sobre `dummy` (`[0.525, 0.566]`). |

Por parsimonia ante el empate estadístico con `hist_gb` (ADR-08), se eligió **`logreg` v0.1-tp1**, calibrando el umbral OOF en **0.242** (`recall ≥ 0.85`). En la primera evaluación única del conjunto de prueba congelado (`n = 885`, `reports/test_evaluation_log.json`), el modelo preliminar alcanzó **PR-AUC = 0.873** (IC 95 % `[0.838, 0.904]`), **ROC-AUC = 0.914** `[0.890, 0.935]`, **Brier = 0.097**, **recall = 86.3 %** (`VP = 245`, `FN = 39`), **precisión = 68.6 %** (`FP = 112`, `VN = 489`) y `40.3` alertas por cada 100 estudiantes.

---

## 10. Estado del proyecto y plan hacia el TF1

Al cierre del TP1 se validó que el flujo anti-fuga superaba de forma contundente al baseline de negocio, pero persistían **cuatro brechas claras** documentadas en `docs/07_estado_y_plan_tf1.md`:
1. **Hiperparámetros no explorados sistemáticamente:** `hist_gb` y `logreg` usaban parámetros por defecto o una grilla mínima, y los resultados se guardaban en archivos JSON sueltos sin tracking formal.
2. **Falta de técnica no supervisada e interpretabilidad individual:** el modelo no ofrecía explicaciones locales para tutores ni segmentación de perfiles estudiantiles.
3. **Ausencia de análisis profundo de errores:** no se conocía en qué perfiles o carreras fallaba más el modelo ni la composición real de FP y FN.
4. **Reproducibilidad y despliegue:** los notebooks 01–02 presentaban problemas de re-ejecución sobre columnas renombradas y el modelo aún no estaba expuesto en una app o API usable.

El **plan hacia el TF1** contempló incorporar **Optuna** y **MLflow** para experimentación trazable, aplicar **K-Means + PCA** como técnica de la segunda mitad del curso, implementar **SHAP** global/local y análisis exhaustivo de errores, reparar los notebooks, y desplegar una interfaz **Streamlit** y servicio **FastAPI** sobre una capa de inferencia unificada.

---

## Parte II — Trabajo Final (TF1)

## 11. Evolución respecto al TP1

En cumplimiento de la sección 5.2.1 del enunciado, la Tabla 2 resume cada cambio introducido entre el TP1 (`v0.1`, semana 7) y el TF1 (`v1.0`, semana 15) junto con la evidencia que lo motivó.

| Elemento | TP1 (v0.1, semana 7) | TF1 (v1.0, semana 15) | Motivo del cambio y evidencia |
| :--- | :--- | :--- | :--- |
| **Preparación y reproducibilidad** | Pipeline funcional en `src/`, pero notebooks 01–02 referenciaban `Target_Bin` (inexistente) y no eran re-ejecutables. | Mismo pipeline sin alterar transformaciones. Notebooks 01–02 regenerados sobre `dropout` y ejecutados de punta a punta; scripts heredados que podían sobrescribir el split movidos a `scripts/legacy_tp1/`. | Reproducibilidad integral exigida por la rúbrica; detectado al auditar el repo en un entorno limpio. |
| **Semántica del `0` en la nota** | La narrativa del TP1 afirmaba que había alumnos que «rinden y sacan 0» (86.6 % de deserción). | Corregido: `grade == 0` ⇔ `approved == 0` en el 100 % de los registros (nota positiva mínima = `9.8`). El `0` denota «nota no definida». | Auditoría directa sobre `train` (`src/features.py`, `notebooks/01_eda.ipynb`). El código ya imputaba `NaN`; se corrigió la narrativa. |
| **Variables** | 30 originales + 2 banderas (`sin_evaluaciones_1s`, `sin_aprobadas_1s`). | Mismas variables. Se probó agregar el clúster K-Means como variable predictora: Δ PR-AUC = `+0.0001`, IC 95 % `[−0.0006, 0.0010]` → descartado (ADR-13). | Hipótesis verificada con CV 5×5 pareada (`notebooks/05_clustering_pca.ipynb`); no se agregan variables sin aporte. |
| **Modelo(s)** | `LogisticRegressionCV` L2 (4 valores de `C`), RF y HGB con hiperparámetros por defecto. | Optuna (40 trials por familia) sobre logística *elastic-net* y HGB + ensamble *soft-voting*. Elegido: **`logreg_tuned`** (`C = 0.973`, `l1_ratio = 0.748`; anula 17/102 coeficientes). | Plan TF1 y regla pre-declarada ADR-08/ADR-11: el ensamble (+0.0039 por fold, sd `0.0041`) no supera la variabilidad entre folds. |
| **Experimentación** | CV 5×5 + bootstrap; resultados en JSON sueltos. | CV interna (`semilla 2026`) para buscar hiperparámetros, CV externa 5×5 (`semilla 42`) para comparar; **MLflow** registra 92 corridas finalizadas en `mlflow.db`. | Trazabilidad sistemática entre configuración y resultado (sección 5.2.2). |
| **Métricas y umbral** | PR-AUC principal, ROC-AUC, Brier, punto de operación (`0.242`). | Mismas métricas más **curva de calibración**, IC de Wilson por segmento y tasa de alerta por clase real (*Enrolled*/*Graduate*). Umbral recalibrado en OOF a `0.241`. | La app muestra probabilidades directas al tutor; era necesario verificar calibración. |
| **Evaluación en test** | 1.ª evaluación (TP1, v0.1): PR-AUC `0.873`. | 2.ª y última evaluación (TF1, v1.0): PR-AUC **`0.875`** `[0.841, 0.905]`, en registro separado verificable bit a bit (`--verify --stage tf1`). | Reportar desempeño del modelo final sin usar test para tomar decisiones (ADR-14). |
| **Interpretabilidad** | Coeficientes y ablación por bloques. | **SHAP** global y local (Permutation explainer en 30 variables originales), permutación y coeficientes, con precauciones de colinealidad y cohorte. | Requisito TF1 y necesidad de explicar alertas individuales al tutor. |
| **Análisis de errores** | FNR/FPR preliminar por atributos sensibles. | Desglose de FP por estado real (*Enrolled*/*Graduate*), perfil de FN, errores por clúster, carrera y edad; confirmación en test. | Requisito TF1; reveló que el modelo pierde al 50 % de desertores con buen rendimiento en 1S. |
| **Técnica adicional** | — | **K-Means (`k = 3`) + PCA** sobre variables de perfil. | Requisito TF1 con uso concreto en diagnóstico de errores y contexto en la app. |
| **Despliegue y docs** | — | App **Streamlit** offline en español + API **FastAPI** sobre `src/inference.py`, `Dockerfile` + compose, 15 tests, matriz de herramientas y ADR-10 a ADR-16. | Requisitos TF1 de aplicación reproducible y documentación. |

> **Lectura honesta de la evolución.** En términos puramente numéricos, el PR-AUC casi no cambió entre TP1 y TF1 (`0.861 → 0.862` en CV; `0.873 → 0.875` en test). El avance real del TF1 radica en haber demostrado mediante búsqueda sistemática que el techo predictivo lo impone la información disponible al cierre del 1.er semestre (no el algoritmo), en haber diagnosticado con precisión dónde falla el modelo y en haberlo convertido en una herramienta operativa, explicable y probada.

---

## 12. Experimentación sistemática

### 12.1 Diseño experimental, Optuna y trazabilidad en MLflow

Para evitar sesgo de selección de hiperparámetros sin incurrir en una validación anidada completa de `25 × 80 = 2 000` entrenamientos, se separó la búsqueda de la comparación (ADR-10):
1. **Búsqueda interna (`INNER_CV_SEED = 2026`):** Optuna (muestreador bayesiano TPE, `40` trials por familia, CV estratificada de 5 folds, Akiba et al., 2019) optimizó la regresión logística *elastic-net* y `HistGradientBoosting`.
2. **Evaluación comparativa (`SEED = 42`):** todas las configuraciones candidatas se evaluaron sobre los **mismos 25 folds** de la CV repetida 5×5 del TP1 (`src/experiments.py`), permitiendo comparaciones pareadas exactas.
3. **Registro en MLflow (`mlflow.db`):** el experimento `TF1_dropout_1er_semestre` almacena **92 corridas finalizadas** (los 80 trials individuales de Optuna, las 8 evaluaciones completas de CV 5×5, las ablaciones y el registro del modelo final y su umbral).

**Configuraciones óptimas halladas en CV interna (`models/best_params_tf1.json`):**
- **`logreg_tuned` (PR-AUC interna `0.860`):** `C = 0.9728`, `l1_ratio = 0.7484`, `class_weight = None` (importancia de `C`: 98.1 %). La regularización L1 anula `17` de las `102` columnas transformadas.
- **`hgb_tuned` (PR-AUC interna `0.858`):** `learning_rate = 0.0375`, `max_iter = 600`, `max_leaf_nodes = 9`, `min_samples_leaf = 19`, `l2_regularization = 0.1645`, `max_features = 0.4644`, `class_weight = "balanced"` (importancia de `learning_rate`: 53.1 %, `max_iter`: 20.8 %).

### 12.2 Comparación global y selección bajo regla ADR-08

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

![Figura 5: Distribución de PR-AUC en los 25 folds de CV 5×5 pareada](tf1/figures/cv5x5_boxplot_zoom.png)

*Figura 5. Comparación de PR-AUC por fold (CV 5×5 pareada) entre las familias de Machine Learning.* **Interpretación:** todos los modelos superan con holgura a la regla trivial (`0.504`, fuera de la escala ampliada). Entre `hist_gb`, `hgb_tuned`, `logreg`, `logreg_tuned` y el ensamble, las distribuciones se solapan ampliamente dentro de la variabilidad natural entre folds (`~0.018–0.019`), mostrando una meseta alrededor de `0.86`.

Aplicando la regla pre-declarada **ADR-08** (un modelo más complejo solo desplaza a uno más simple si el IC 95 % bootstrap pareado OOF excluye el cero **y** `|media por fold| ≥ 1 sd`), la Tabla siguiente muestra que el ensamble **no supera** el criterio frente a `logreg_tuned`:

| Comparación (`ensemble_lr_hgb` vs.) | Dif. OOF (IC 95 %) | Dif. por fold (media ± sd) | ¿Supera regla ADR-08? |
| :--- | :---: | :---: | :---: |
| `random_forest` | +0.0223 `[0.0149, 0.0292]` | +0.0207 ± 0.0113 | Sí |
| `hist_gb` | +0.0063 `[0.0026, 0.0100]` | +0.0100 ± 0.0049 | Sí |
| `hgb_tuned` | +0.0051 `[0.0018, 0.0083]` | +0.0084 ± 0.0037 | Sí |
| `logreg` (TP1) | +0.0055 `[0.0022, 0.0090]` | +0.0046 ± 0.0043 | Sí |
| **`logreg_tuned` (TF1)** | **+0.0050 `[0.0018, 0.0085]`** | **+0.0039 ± 0.0041** | **No** (`|media| < sd`) |

Por tanto, se elige **`logreg_tuned`** (ADR-11) por parsimonia, mejor calibración frente a `hgb_tuned` (`Brier 0.104` vs `0.112`) y rapidez de explicación en producción. Sobre sus predicciones OOF (`n = 3 539`), la política ADR-09 (`máxima precisión con recall OOF ≥ 0.85`) fija el umbral en **`0.2407` (`0.241`)**, alcanzando **recall = 85.1 %**, **precisión = 67.6 %** y **F1 = 0.754** (`VP = 968`, `FP = 464`, `FN = 169`, `VN = 1 938`; `40.5` alertas/100 alumnos).

---

## 13. Técnica o herramienta adicional (K-Means + PCA)

Como técnica de la segunda mitad del curso (`src/clustering.py`, `notebooks/05_clustering_pca.ipynb`), se aplicó **K-Means** sobre 13 variables de perfil estandarizadas en `train` junto con **PCA** para proyección bidimensional (ADR-12). Su objetivo fue doble: comprobar si la pertenencia a perfiles latentes mejoraba al clasificador supervisado y construir segmentos estables para diagnosticar errores y orientar al tutor en la interfaz.

![Figura 6: Selección del número de clústeres k por Silhouette e inercia](tf1/figures/clustering_eleccion_k.png)

*Figura 6. Coeficiente de Silhouette (izquierda) e inercia (derecha) para `k = 2..8` en entrenamiento.* **Interpretación:** **`k = 3`** alcanza el máximo coeficiente de *Silhouette* (`0.227`), mantiene tamaños de grupo equilibrados (mínimo `512` alumnos) y logra una estabilidad casi perfecta entre semillas aleatorias (**ARI = 0.989**).

| Clúster | Nombre del perfil | `n` (% train) | Deserción (IC 95 %) | Perfil mediano / predominante |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **Sin avance académico — con problemas de pago** | 883 (25.0 %) | **78.5 %** `[0.76, 0.81]` | `0.0` aprobadas de `5` inscritas (`0 %` aprobación), `64.2 %` pensión al día, `25.4 %` deudores, `8.7 %` becados, edad mediana `22` años. |
| **0** | **Avance completo — mayores/nocturno** | 512 (14.5 %) | **30.1 %** `[0.26, 0.34]` | `6.0` aprobadas (`85.7 %` aprobación), edad mediana `33` años, solo `42.4 %` turno diurno, `90.6 %` pensión al día, `16.6 %` deudores. |
| **2** | **Avance completo** | 2 144 (60.6 %) | **13.5 %** `[0.12, 0.15]` | `6.0` aprobadas de `6` inscritas (`100 %` aprobación, nota `12.9`), edad mediana `19` años, `99.8 %` diurno, `97.7 %` pensión al día, `34.1 %` becados. |

![Figura 7: Proyección PCA 2D de los perfiles K-Means y deserción real](tf1/figures/clustering_pca.png)

*Figura 7. Plano PCA (39 % de varianza explicada: PC1 = 22 %, PC2 = 17 %) coloreado por perfil K-Means (izquierda) y deserción real (derecha).* **Interpretación:** según `pca_cargas.csv`, **PC1** resume el avance académico en 1S (`approved +0.56`, `tasa_aprobacion_1s +0.48`, `enrolled +0.46`) y **PC2** separa por edad, turno y nota previa (`Age at enrollment +0.44`, `Daytime/evening attendance -0.33`, `Previous qualification (grade) -0.31`). Los clústeres son descriptivos con fronteras suaves, concentrando el abandono hacia la izquierda de PC1.

![Figura 8: Tasa de deserción observada por perfil K-Means](tf1/figures/clustering_dropout_por_cluster.png)

*Figura 8. Tasa de deserción por perfil frente a la prevalencia media de entrenamiento (`32.1 %`).* **Interpretación:** los tres segmentos diferencian nítidamente estratos de riesgo institucional (`78.5 %` vs `30.1 %` vs `13.5 %`).

**Evaluación como variable del modelo (ADR-13):** al agregar el clúster como predictor de `logreg_tuned` en la CV 5×5 (`clustering_como_variable.json`), la PR-AUC cambió de `0.8615` a `0.8614` (`Δ OOF = +0.0001`, IC 95 % `[−0.0006, 0.0010]`, diferencia por fold `−0.0001 ± 0.0010`). Al no aportar información nueva, **se descartó como feature predictora** y se conservó únicamente en un segmentador liviano (`src/profiles.py`) para el análisis de errores y contexto en la app.

---

## 14. Interpretabilidad

### 14.1 Importancia global: SHAP, permutación y coeficientes

Se contrastaron tres métodos complementarios (`src/interpret.py`, `notebooks/06_interpretabilidad.ipynb`): **SHAP** (*Permutation explainer* en escala de probabilidad sobre las **30 variables originales** para una muestra de `400` alumnos de entrenamiento; Lundberg & Lee, 2017), **importancia por permutación** en partición interna 80/20 de train (`20` repeticiones, métrica PR-AUC) y **coeficientes estandarizados** de la logística. Los rankings globales de SHAP y permutación alcanzan una **correlación de Spearman `ρ = 0.859`**.

| Rango SHAP | Variable (30 originales) | Media \|SHAP\| (pts. prob.) | Dirección (corr. valor vs SHAP) | Rango Permutación | Caída PR-AUC (media ± sd) |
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

*Figura 9. Top-15 variables según `media |SHAP|` en puntos de probabilidad (`n = 400` de entrenamiento).* **Interpretación:** `1S approved` domina el modelo (`0.185`), con un impacto promedio **3.5 veces mayor** que `Tuition fees up to date` (`0.054`).

![Figura 10: Distribución de valores SHAP y dirección de efecto](tf1/figures/shap_beeswarm.png)

*Figura 10. Gráfico `beeswarm` de contribuciones SHAP individuales.* **Interpretación:** valores bajos de unidades aprobadas y no tener la pensión al día (puntos azules) empujan fuertemente el riesgo hacia la derecha (`+0.3` a `+0.5`), mientras que ser hombre (`Gender = 1`, rojo) y tener mayor edad al ingreso también elevan la probabilidad predicha.

![Figura 11: Dependencia SHAP en unidades aprobadas, pensión al día y edad](tf1/figures/shap_dependencia.png)

*Figura 11. Relación valor observado vs contribución SHAP en tres variables clave.* **Interpretación:** aprobar de 0 a 4 cursos empuja el riesgo al alza (cruzando el cero alrededor de 5 aprobadas); no pagar la pensión al día suma `+0.1` a `+0.4` puntos de probabilidad; y la edad incrementa el riesgo progresivamente desde los 23–25 años.

### 14.2 Precauciones críticas de interpretación

1. **Colinealidad del bloque del 1.er semestre:** el signo positivo de `Curricular units 1st sem (enrolled)` (coeficiente `+0.970`) es condicional a igualdad de unidades aprobadas: inscribir más asignaturas aprobando las mismas equivale a menor tasa de aprobación.
2. **Efecto cohorte en indicadores macroeconómicos:** `Unemployment rate` solo toma 10 valores distintos (uno por cohorte anual 2008–2019); actúa como marcador temporal y no prueba causalidad macroeconómica.
3. **Nominales codificadas:** `Course` y `Father's occupation` operan vía dummies OHE sin orden numérico (`Course_171` tiene coeficiente `−1.93`, `Course_9853` `+1.38`).
4. **Limitación del *masker* independiente:** el *Permutation explainer* de SHAP puede evaluar combinaciones irreales al permutar variables correlacionadas; el contraste con permutación (`ρ = 0.859`) respalda la consistencia del ranking.
5. **Ausencia de causalidad:** todas las explicaciones describen asociaciones estadísticas aprendidas, nunca relaciones causa-efecto.

### 14.3 Casos locales en el conjunto de prueba

![Figura 12: Explicaciones SHAP locales para tres casos representativos](tf1/figures/shap_casos_locales.png)

*Figura 12. Descomposición SHAP local (`prob_base = 0.278`) sobre tres casos reales de test.* **Interpretación:**
- **VP más seguro (`row_id 3533`, `p = 1.00`, real `Dropout`):** pensión atrasada (`+0.180`), `0` aprobadas (`+0.145`), nota `0` (`+0.075`) y deudor (`+0.052`) suman una explicación plenamente coherente con el dominio.
- **FN más lejano (`row_id 4244`, `p = 0.002`, real `Dropout`):** aprobó `12` de `12` unidades (`−0.320` por aprobadas, `+0.194` por inscritas), estudiaba Diseño/Animación (`Course 171`, `−0.161`) y tenía 19 años; nada en el 1.er semestre anticipaba su retiro.
- **FP más seguro (`row_id 2447`, `p = 0.994`, real `Graduate`):** 53 años (`+0.127`), aprobó solo `2` de `11` unidades (`+0.327` y `+0.180`) con `7` convalidaciones (`+0.109`), pero logró graduarse después.

---

## 15. Análisis de errores y evaluación final

### 15.1 Evaluación final única en test congelado

Con el modelo `logreg_tuned v1.0-tf1` y el umbral `0.2407` fijados exclusivamente en `train`, se realizó la evaluación única del TF1 sobre `test_frozen.csv` (`n = 885`, `284` desertores = `32.09 %`; `reports/test_evaluation_log_tf1.json`).

| Métrica en test (`n = 885`) | Valor (IC 95 % bootstrap) | CV 5×5 / OOF (train) | Lectura operativa |
| :--- | :---: | :---: | :--- |
| **PR-AUC** | **0.875** `[0.841, 0.905]` | `0.862 ± 0.019` | Consistente con CV (sin sobreajuste); 2.7× superior al azar (`0.321`). |
| **ROC-AUC** | **0.915** `[0.892, 0.936]` | `0.904 ± 0.016` | Alta capacidad discriminativa global. |
| **Puntaje de Brier** | **0.097** `[0.084, 0.111]` | `0.104 ± 0.008` | Probabilidades bien calibradas. |
| **Recall (`umbral = 0.241`)** | **86.3 %** (`245 / 284`) | `85.1 %` | Detecta a ~86 de cada 100 desertores reales (`FN = 39`). |
| **Precisión (`umbral = 0.241`)** | **68.6 %** (`245 / 357`) | `67.6 %` | ~7 de cada 10 alertas corresponden a desertores reales (`FP = 112`). |
| **F1 / Especificidad** | **0.764** / **81.4 %** (`489 / 601`) | `0.754` / `80.7 %` | Emite **40.3 alertas por cada 100 estudiantes**. |

![Figura 13: Curva de confiabilidad en OOF y test](tf1/figures/calibracion.png)

*Figura 13. Curva de calibración de probabilidades en OOF y test junto al umbral `0.24`.* **Interpretación:** ambas curvas siguen de cerca la diagonal perfecta en todo el rango `[0, 1]`, validando que la probabilidad predicha puede comunicarse al tutor como riesgo real.

### 15.2 Análisis de falsos positivos, falsos negativos y segmentos

El análisis (`notebooks/07_analisis_errores.ipynb`, `reports/tf1/errores.json`) separa rigurosamente **evidencia observada** de **hipótesis explicativas**:

1. **Composición de los Falsos Positivos (FP):** en OOF (`464` FP), el **58.8 %** (`273`) son estudiantes *Enrolled* y el `41.2 %` (`191`) *Graduate*; el modelo alerta al **43.2 %** de todos los *Enrolled* frente al **10.8 %** de los *Graduate* (en test: **61.6 %** de FP son *Enrolled*, con tasa de alerta `42.6 %` vs `9.8 %`). *Evidencia:* más de la mitad de las «falsas alarmas» son estudiantes que siguen rezagados sin graduarse, por lo que ofrecerles tutoría sigue siendo pertinente.

![Figura 14: Probabilidad predicha OOF por estado real del estudiante](tf1/figures/prob_por_estado_real.png)

*Figura 14. Distribución de probabilidades OOF para `Graduate`, `Enrolled` y `Dropout`.* **Interpretación:** `Graduate` se agrupa debajo de `0.24` y `Dropout` cerca de `1.0`, mientras `Enrolled` ocupa la zona intermedia cruzando el umbral operativo.

2. **Perfil de los Falsos Negativos (FN):** en OOF (`169` FN), la mediana es `6/6` asignaturas aprobadas, nota `12.8`, edad `19` años y probabilidad media `0.113`; el **52.7 %** aprobó todo su 1.er semestre y el **99.4 %** tenía la pensión al día (en test, `39` FN: **51.3 %** aprobó todo y **100 %** tenía pensión al día, vs `60.0 %` entre los VP). *Hipótesis (especulación no verificable en estos datos):* su abandono se debe a eventos posteriores al 1.er semestre o externos al registro académico (empleo, salud, finanzas sobrevenidas o cambio vocacional).

3. **Desempeño desigual por perfil K-Means, carrera y atributos sensibles:**

![Figura 15: Tasa de falsos negativos y falsos positivos por perfil K-Means](tf1/figures/errores_por_perfil.png)

*Figura 15. FNR y FPR por perfil en OOF con el umbral `0.241`.* **Interpretación:** el error se distribuye de forma opuesta según el segmento y se replica con fidelidad en test:

| Perfil K-Means | `n` (OOF / Test) | Prevalencia | FNR OOF [IC 95 %] | FNR Test [IC 95 %] | FPR OOF [IC 95 %] | FPR Test [IC 95 %] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Avance completo** | 2 144 / 540 | 13.5 % / 12.2 % | **49.7 %** `[0.44, 0.55]` | **47.0 %** `[0.35, 0.59]` | 10.8 % `[0.09, 0.12]` | 10.8 % `[0.08, 0.14]` |
| **Avance completo — mayores/nocturno** | 512 / 137 | 30.1 % / 34.3 % | 11.7 % `[0.08, 0.18]` | 12.8 % `[0.06, 0.25]` | 30.4 % `[0.26, 0.35]` | 35.6 % `[0.26, 0.46]` |
| **Sin avance — con problemas de pago** | 883 / 208 | 78.5 % / 82.2 % | **1.0 %** `[0.00, 0.02]` | **1.2 %** `[0.00, 0.04]` | **81.6 %** `[0.75, 0.86]` | **78.4 %** `[0.63, 0.89]` |

En carreras con baja prevalencia de abandono como Enfermería (`9500`, prevalencia `14.8 %`) y Servicio Social (`9238`, `18.9 %`), el FNR OOF alcanza `30.0 %` y `29.6 %` (`35.7 %` y `36.4 %` en test). También se observan brechas en becados (`FNR OOF 44.8 %` vs `11.8 %` en no becados) y mayor FPR en hombres (`32.8 %` vs `14.0 %`) y mayores de 35 años (`31.3 %`).

---

## 16. Aplicación o despliegue

Para demostrar el uso operativo del modelo fuera de los notebooks (sección 5.2.6), se implementaron dos interfaces productivas ligeras conectadas exactamente al mismo pipeline serializado a través de `src/inference.py` (ADR-16):

- **Aplicación interactiva Streamlit (`app/streamlit_app.py`):** funciona **100 % offline**, íntegramente en español (`app/labels.py`), con validaciones lógicas de entrada (`app/reglas.py`, p. ej. `aprobadas ≤ inscritas` y nota `10–20` si `aprobadas > 0`), tres pestañas (*Evaluar un estudiante*, *Evaluar un lote (CSV)* y *Sobre el modelo*), asignación del perfil más cercano y gráfico SHAP local en tiempo real.
- **Servicio API REST FastAPI (`api/main.py`):** expone `/health`, `/model-info`, `/predict`, `/predict/csv` y `/explain` con validación Pydantic (`HTTP 422` ante columnas faltantes) y documentación OpenAPI automática en `/docs`.
- **Contenedorización (`Dockerfile`, `docker-compose.yml`):** permite levantar ambos servicios de manera aislada y reproducible en cualquier equipo.

![Figura 16: Pestaña de evaluación individual en la aplicación Streamlit](tf1/figures/app_individual.png)

*Figura 16. Evaluación individual en Streamlit (`app/streamlit_app.py`).* **Interpretación:** muestra la probabilidad calculada (`63 %`), nivel de riesgo (`Alto`), perfil más cercano y validación inmediata de los campos del primer semestre sin requerir internet.

![Figura 17: Pestaña de evaluación por lote CSV en la aplicación Streamlit](tf1/figures/app_lote.png)

*Figura 17. Evaluación por lotes en Streamlit sobre `estudiantes_demo.csv` (`25` alumnos).* **Interpretación:** prioriza el listado de mayor a menor riesgo (`12` alertas, `48 %`), permite filtrar por riesgo o perfil y descargar las alertas para seguimiento tutorial.

---

## 17. Arquitectura de la solución

En cumplimiento de la sección 5.2.7 del enunciado, la Figura 18 ilustra el flujo completo entre datos, entrenamiento offline, persistencia de artefactos e inferencia unificada hacia Streamlit y FastAPI:

```text
Entrenamiento offline (python -m src.run_tf1):
  data.csv (sin 2.º sem.) → Split 80/20 congelado → Optuna + CV 5×5 + MLflow
  → Selección ADR-08 + Umbral OOF (0.241) → models/ (.joblib + metadatos + clusterer)

Inferencia unificada (src/inference.py):
  Usuario (tutor) → App Streamlit | API FastAPI → Validación (30 cols.)
  → Pipeline serializado [FirstSemesterFeatures → ColumnTransformer → LogReg elastic-net]
  → Probabilidad + Alerta (≥ 0.241) + Perfil K-Means + Explicación SHAP local
```

![Figura 18: Diagrama de arquitectura del entrenamiento e inferencia](tf1/figures/arquitectura.png)

*Figura 18. Arquitectura integrada del sistema (`docs/13_arquitectura.md`).* **Interpretación:** compartir `src/inference.py` y el mismo archivo `.joblib` (SHA-256 `51d826bd...c6081`) evaluado en test elimina cualquier discrepancia entre el entrenamiento y la demostración en vivo (verificado por el test `test_same_result_as_serialized_pipeline`).

| Capa / Módulo | Archivos clave | Responsabilidad |
| :--- | :--- | :--- |
| Configuración y datos | `src/config.py`, `src/data.py` | Rutas, semillas, exclusión del 2.º semestre, split congelado y verificación SHA-256. |
| Features y preprocesamiento | `src/features.py`, `src/pipelines/preprocessor.py` | Banderas e imputación `NaN` de nota `0`, pipelines `linear` y `tree` sin fuga. |
| Experimentación y análisis | `src/models.py`, `src/experiments.py`, `src/clustering.py`, `src/interpret.py`, `src/error_analysis.py` | Optuna + CV 5×5 + MLflow, K-Means/PCA, SHAP/permutación y análisis de errores. |
| Inferencia y despliegue | `src/inference.py`, `src/profiles.py`, `src/contexto_app.py`, `app/`, `api/main.py` | Validación, predicción, perfiles, explicaciones SHAP, interfaz Streamlit y API FastAPI. |
| Calidad y orquestación | `src/run_tf1.py`, `src/evaluate_test.py`, `tests/` | Reproducción completa del TF1, bloqueo de re-evaluación de test y 15 tests `pytest`. |

---

## 18. Reproducibilidad, documentación y matriz de herramientas

### 18.1 Estructura, dependencias y comandos de reproducción

El repositorio incluye `README.md` completo, dependencias fijadas (`requirements.txt` y `requirements-app.txt`), notebooks ejecutados `01` al `08`, artefactos serializados en `models/`, base `mlflow.db` y **15 pruebas automatizadas** en `tests/` (`test_no_leakage.py`, `test_inference_api.py`, `test_app.py`):

```bash
# Instalar dependencias (Python 3.11 / 3.12)
pip install -r requirements.txt

# Ejecutar la suite completa de 15 pruebas (anti-fuga, inferencia/API y app Streamlit)
python -m pytest tests/

# Verificar integridad bit a bit de los conjuntos de test congelados (TP1 y TF1)
python -m src.evaluate_test --verify
python -m src.evaluate_test --verify --stage tf1

# Reproducir todo el flujo TF1 (~15 min; o --skip-tune para reutilizar hiperparámetros)
python -m src.run_tf1

# Levantar demo offline, API REST, MLflow UI o contenedores Docker
streamlit run app/streamlit_app.py
uvicorn api.main:app --port 8000
mlflow ui --backend-store-uri sqlite:///mlflow.db
docker compose up --build
```

### 18.2 Matriz de decisiones de herramientas

En cumplimiento de la sección 6 y entregable 8 del enunciado (`docs/10_matriz_herramientas.md`), cada herramienta elegida responde a una necesidad concreta del proyecto:

| Necesidad | Herramienta elegida | Alternativa considerada | Justificación técnica |
| :--- | :--- | :--- | :--- |
| **EDA** | `pandas` + `seaborn`/`matplotlib` guiado por 7 preguntas | `ydata-profiling`, `plotly` | Evita el auto-EDA sin preguntas; con 3 539 filas y 30 variables, gráficos estáticos con interpretación tripartita son auditables. |
| **Preparación** | `Pipeline` + `ColumnTransformer` + `FirstSemesterFeatures` | `pandas` manual pre-split; `feature-engine` | Garantiza ajuste exclusivo en cada fold (anti-fuga) y paridad exacta en la app/API. |
| **Codificación nominal** | OHE (`min_frequency=0.01`) en lineal / `OrdinalEncoder` + soporte nativo en HGB | Target encoding | Target encoding exige anidamiento complejo para evitar fuga y dificulta interpretar; con ≤ 17 categorías frecuentes, OHE es manejable. |
| **Modelamiento** | Regresión logística *elastic-net* (final); HGB y ensamble como candidatos | XGBoost/LightGBM, Random Forest | HGB equivale a LightGBM sin dependencias extra; la logística empata con el ensamble dentro de la variabilidad y es más simple y calibrada. |
| **Experimentación** | `optuna` (TPE) + CV 5×5 pareada + bootstrap | `GridSearchCV` / `RandomizedSearchCV` | HGB tiene 7 hiperparámetros (grilla inviable); TPE converge en ~25 trials y la CV pareada evalúa significancia real. |
| **Tracking** | `mlflow` con SQLite (`mlflow.db`) | JSON/CSV sueltos (TP1), Weights & Biases | Almacén local offline en un solo archivo versionable y explorable con `mlflow ui`. |
| **Técnica adicional** | K-Means (`k = 3`) + PCA | UMAP, DBSCAN, Gaussian Mixture | Produce pocos perfiles estables (ARI `0.99`) para segmentar errores; PCA basta para visualizar en 2D sin distorsionar distancias globales. |
| **Interpretabilidad** | `shap` (Permutation explainer en 30 variables) + permutación + coeficientes | LIME; SHAP lineal en 102 columnas OHE | Explica en variables originales legibles para tutores sobre cualquier pipeline; se contrasta con permutación por colinealidad. |
| **Despliegue y QA** | `streamlit` + `fastapi` (`uvicorn`) + `Docker` + `pytest` | Gradio, Dash, Flask; despliegue en nube | Permite demo 100 % offline, API validada con OpenAPI (`/docs`), portabilidad y pruebas automáticas anti-fuga y de paridad. |

---

## 19. Conclusiones y limitaciones

Respondiendo explícitamente a las cinco preguntas obligatorias de la sección 5.2.9 del enunciado (`docs/14_conclusiones_limitaciones.md`):

### ¿Qué puede concluirse a partir del proyecto?
1. **Es viable priorizar tutorías al cierre del 1.er semestre con información disponible en ese momento:** `logreg_tuned` alcanza PR-AUC `0.862 ± 0.019` en CV 5×5 y **`0.875`** `[0.841, 0.905]` en test congelado, superando al azar (`0.321`) y a la regla «0 aprobadas» (`0.504`). Con el umbral `0.241` detecta al **86.3 %** de los desertores alertando a `40.3` de cada `100` estudiantes, con `68.6 %` de acierto en las alertas.
2. **El avance académico del 1.er semestre es la señal dominante**, seguido por pensión al día, unidades inscritas, carrera y nota, coincidiendo SHAP, permutación (`ρ = 0.859`) y coeficientes.
3. **Modelos más complejos no mejoran de forma material:** ni HGB ajustado ni el ensamble superan a la logística por encima de la variabilidad entre folds; el techo de desempeño proviene de la información disponible.
4. **Gran parte de los falsos positivos reflejan dificultad real:** el **58.8 %** de los FP en OOF (`61.6 %` en test) son alumnos *Enrolled* que aún no logran graduarse a tiempo.
5. **Las probabilidades están calibradas** (`Brier = 0.097` en test), por lo que pueden comunicarse como nivel de riesgo cuantitativo.

### ¿Qué NO puede concluirse?
- **Causalidad:** ni el efecto protector de las becas ni las variaciones macroeconómicas demuestran relaciones causales.
- **Detección de todo tipo de deserción:** en el perfil *Avance completo* (60.6 % del alumnado) el modelo pierde a casi la mitad de los desertores (`FNR 49.7 %` OOF / `47.0 %` test).
- **Transferibilidad directa a otra universidad (p. ej. UPC):** los datos pertenecen a una sola institución portuguesa (2008–2019), con escala de notas y códigos propios.
- **Equidad uniforme entre grupos:** las tasas de error varían según sexo, edad, beca y carrera y no se realizó ajuste formal de equidad.

### Principales limitaciones de los datos y del modelo
- **De los datos:** una sola institución (`4 424` registros); ausencia de asistencia, actividad LMS, situación laboral o salud/motivación; fecha de corte no documentada en variables financieras (`−0.038` PR-AUC en ablación); y agrupación de *Enrolled* con *Graduate*.
- **Del modelo:** estructura lineal sin interacciones explícitas de orden superior; umbral único (`0.241`) para segmentos con prevalencias dispares (`13.5 %` vs `78.5 %`); supuesto de independencia en el *masker* de SHAP; y evaluación del conjunto de test en dos cortes (TP1 y TF1, sin retroalimentar decisiones).

### Riesgos de utilizar la solución fuera del contexto analizado
- **Deriva de distribución:** nuevas cohortes, mallas curriculares o cambios económicos degradarían las ponderaciones aprendidas.
- **Estigmatización y profecía autocumplida:** usar el puntaje para sancionar o restringir beneficios sería perjudicial; debe restringirse estrictamente a **ofrecer apoyo tutorial**.
- **Automatización excesiva y sesgo demográfico:** diferencias de FNR/FPR por edad o sexo exigen que la decisión final recaiga siempre en un tutor humano.
- **Privacidad de datos:** un despliegue institucional real en Perú exige autenticación, control de acceso y cumplimiento de la Ley N.º 29733.

### Trabajo futuro razonable
1. Incorporar señales dinámicas de mitad de ciclo (asistencia, actividad en aula virtual LMS y encuestas breves de bienestar) para reducir los FN en el perfil *Avance completo*.
2. Evaluar umbrales diferenciados por perfil o un enfoque multiclase / análisis de supervivencia.
3. Implementar validación temporal estricta (entrenar en cohortes antiguas y probar en recientes), monitoreo de deriva y auditoría formal de equidad (*equalized odds* y calibración por subgrupo).
4. Ejecutar un piloto reentrenando este mismo pipeline modular sobre datos históricos de una universidad peruana.

---

## 20. Referencias

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2623–2631. https://doi.org/10.1145/3292500.3330701
- Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé, H., III, & Crawford, K. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12), 86–92. https://doi.org/10.1145/3458723
- Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804. https://doi.org/10.1016/j.patter.2023.100804
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30, 4765–4774. https://arxiv.org/abs/1705.07874
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. http://jmlr.org/papers/v12/pedregosa11a.html
- Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict students' dropout and academic success* [Conjunto de datos]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89
- Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). Predicting student dropout and academic success. *Data*, 7(11), 146. https://doi.org/10.3390/data7110146
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
- Varoquaux, G. (2018). Cross-validation failure: Small sample sizes lead to large error bars. *NeuroImage*, 180, 68–77. https://doi.org/10.1016/j.neuroimage.2017.06.061
