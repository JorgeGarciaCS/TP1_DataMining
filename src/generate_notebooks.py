"""Genera y ejecuta los notebooks del proyecto (TP1 corregidos + TF1).

    python -m src.generate_notebooks

- 01 y 02 (TP1) se regeneran: la versión del TP1 usaba la columna `Target_Bin`, que ya no existe en
  train.csv (el objetivo se llama `dropout`), y por eso no eran re-ejecutables. Cambio documentado
  en docs/12_evolucion_tp1_tf1.md.
- 03 (TP1) se conserva tal cual (registro histórico del TP1, ejecutado).
- 04-08 (TF1) leen los artefactos de reports/tf1/ generados por `python -m src.run_tf1` y hacen
  cálculos livianos; la lógica pesada vive en src/ (una sola fuente de verdad).
"""
import subprocess
import sys

import nbformat as nbf

from src import config as C

NB = C.ROOT / "notebooks"
HEAD = ("import sys, json, warnings\nsys.path.insert(0, '..')\nwarnings.filterwarnings('ignore')\n"
        "import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns\n"
        "from IPython.display import Image, display, Markdown\n"
        "from src import config as C\npd.set_option('display.max_columns', 40); pd.set_option('display.width', 200)\n"
        "TF1 = C.TF1_DIR\nFIG = C.TF1_FIG\n")


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def nb_01():
    return [
        md("""
# 01 — Análisis exploratorio (EDA) orientado por preguntas
Solo se usa **train** (`data/interim/train.csv`, 3 539 alumnos); el test está congelado.
Objetivo binario `dropout` (1 = Dropout; 0 = Enrolled + Graduate). Momento de predicción: cierre del 1.er semestre.
Cada sección distingue **Hecho** (lo que muestran los datos), **Interpretación** (lo que creemos) y **Decisión**.
"""),
        code(HEAD + "from src.data import load_train\nX, y, df = load_train()\ndf.shape"),
        md("## P1. ¿Qué tan desbalanceado está el objetivo?"),
        code("""
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
df['Target'].value_counts().plot.bar(ax=ax[0], color=['#4f81bd', '#c0504d', '#f79646']); ax[0].set_title('Estado original (3 clases)')
df['dropout'].value_counts().sort_index().plot.bar(ax=ax[1], color=['#4f81bd', '#c0504d']); ax[1].set_title('Objetivo binario (1 = Dropout)')
plt.tight_layout(); plt.show()
df['Target'].value_counts(normalize=True).round(3)
"""),
        md("""
**Hecho:** 32.1 % Dropout, 17.9 % Enrolled (siguen matriculados sin graduarse a tiempo), 50 % Graduate.
**Interpretación:** desbalance moderado; un clasificador trivial que nunca alerta tendría 68 % de accuracy y no sirve.
*Enrolled* es una clase intermedia: son alumnos con dificultades que aún no abandonan (relevante para los falsos positivos).
**Decisión:** métricas PR-AUC (azar = 0.32) y recall/precisión en un umbral; sin `class_weight` por defecto (ADR-07, se reabre en TF1 con Optuna).
"""),
        md("## P2. ¿Cómo se relaciona la situación económica con la deserción?"),
        code("""
eco = ['Tuition fees up to date', 'Debtor', 'Scholarship holder']
tab = pd.concat({c: df.groupby(c)['dropout'].agg(tasa='mean', n='size') for c in eco})
display(tab.round(3))
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
for ax, c in zip(axes, eco):
    df.groupby(c)['dropout'].mean().plot.bar(ax=ax, color='#c0504d'); ax.axhline(y.mean(), ls='--', c='gray'); ax.set_title(c); ax.set_ylim(0, 1)
plt.tight_layout(); plt.show()
"""),
        md("""
**Hecho:** pensión atrasada → 86.7 % de deserción (vs 24.9 %); deudores 63 % (vs 28 %); becados 12 % (vs 39 %).
**Interpretación:** fuerte asociación financiera. Ojo: la fuente no documenta **cuándo** se registran estas variables;
si la pensión impaga se registra *después* de que el alumno dejó de asistir, sería consecuencia y no antecedente (riesgo de fuga temporal).
**Decisión:** se mantienen, pero se cuantifica su aporte con una ablación (TP1: −0.038 PR-AUC sin ellas) y se reporta como limitación.
"""),
        md("## P3–P4. ¿El rendimiento del 1.er semestre separa a quienes abandonan? ¿Qué significa un 0?"),
        code("""
a, e, g, en = ('Curricular units 1st sem (approved)', 'Curricular units 1st sem (evaluations)',
               'Curricular units 1st sem (grade)', 'Curricular units 1st sem (enrolled)')
print('¿nota == 0 <=> aprobadas == 0?', ((df[g] == 0) == (df[a] == 0)).all(), '| nota mínima > 0:', df.loc[df[g] > 0, g].min())
display(pd.crosstab([df[e] == 0, df[a] == 0], df['dropout'], margins=True).rename_axis(['sin_evaluaciones', 'sin_aprobadas']))
ratio = np.where(df[en] > 0, df[a] / df[en].replace(0, np.nan), np.nan)
display(df.groupby(pd.cut(ratio, [-.01, 0, .5, .99, 1]), observed=True)['dropout'].agg(tasa='mean', n='size').round(3))
"""),
        md("""
**Hecho:** `nota = 0` ocurre **si y solo si** `aprobadas = 0` y la nota mínima positiva es 9.8: la nota es el promedio de las
unidades **aprobadas**, no una calificación de 0. Con 0 aprobadas la deserción es 77.8 %; con todas aprobadas, 9.3 %.
**Interpretación (corrige al TP1):** el TP1 afirmaba que había alumnos que "rinden y sacan 0"; eso no existe en los datos.
Un 0 en la nota significa "nota no definida". El avance (aprobadas/inscritas) es la señal más fuerte, pero no determinista.
**Decisión:** `FirstSemesterFeatures` (dentro del pipeline) convierte la nota indefinida a NaN (imputada con la mediana de train)
y agrega las banderas `sin_evaluaciones_1s` y `sin_aprobadas_1s`. Baseline de dominio: regla "aprobadas = 0 → Dropout".
"""),
        md("## P5. ¿La edad al ingreso y el turno influyen?"),
        code("""
display(df.groupby(pd.cut(df['Age at enrollment'], [0, 20, 24, 34, 100]), observed=True)['dropout'].agg(tasa='mean', n='size').round(3))
display(df.groupby('Daytime/evening attendance')['dropout'].agg(tasa='mean', n='size').round(3))
sns.boxplot(data=df, x='Target', y='Age at enrollment', order=['Graduate', 'Enrolled', 'Dropout']); plt.title('Edad al ingreso por estado'); plt.show()
"""),
        md("""
**Hecho:** ≤ 20 años: 21.6 % de deserción; 25–34: 57.2 %; nocturno 42.5 % vs diurno 30.9 %.
**Interpretación (hipótesis, no verificable aquí):** alumnos mayores suelen combinar estudio y trabajo/familia.
**Decisión:** la edad se mantiene como numérica escalada; los perfiles se exploran con clustering en el TF1 (notebook 05).
"""),
        md("## P6. ¿Las variables macroeconómicas aportan información individual?"),
        code("""
macro = df.groupby(['Unemployment rate', 'Inflation rate', 'GDP'])['dropout'].agg(tasa='mean', n='size').sort_values('tasa')
print('combinaciones únicas:', len(macro)); macro.round(3)
"""),
        md("""
**Hecho:** solo hay **10 combinaciones** de desempleo/inflación/PIB: identifican la **cohorte** (año de ingreso), no al alumno.
La tasa de deserción por cohorte va de 24.9 % a 37.3 %.
**Interpretación:** su "importancia" en el modelo es un efecto cohorte; no permite concluir que el desempleo cause deserción.
**Decisión:** se mantienen (información disponible al momento de predecir), pero se advierte en interpretabilidad y en limitaciones:
para una cohorte futura con valores macro nunca vistos, el modelo extrapola.
"""),
        md("## P7. ¿Hay colinealidad entre las variables del 1.er semestre?"),
        code("""
cols = [en, e, a, g, 'Curricular units 1st sem (credited)', 'Curricular units 1st sem (without evaluations)']
sns.heatmap(df[cols].corr(), annot=True, fmt='.2f', cmap='vlag', vmin=-1, vmax=1,
            xticklabels=[c.split('(')[1][:-1] for c in cols], yticklabels=[c.split('(')[1][:-1] for c in cols]); plt.show()
"""),
        md("""
**Hecho:** inscritas–aprobadas 0.76, inscritas–convalidadas 0.76, inscritas–evaluaciones 0.67.
**Interpretación:** redundancia esperable; en un modelo lineal los coeficientes individuales no se pueden leer aisladamente
(p. ej. "más inscritas sube el riesgo" solo tiene sentido *manteniendo fijas* las aprobadas = menor tasa de aprobación).
**Decisión:** regularización (L2 en TP1, elastic-net en TF1) y SHAP/permutación agrupando la lectura del bloque "1.er semestre".
"""),
        md("## P8. Calidad: faltantes, duplicados y carreras"),
        code("""
print('nulos:', df.isna().sum().sum(), '| duplicados exactos (sin row_id):', df.drop(columns='row_id').duplicated().sum())
print('alumnos con 0 unidades inscritas en 1S:', (df[en] == 0).sum(), '-> tasa dropout', round(df.loc[df[en] == 0, 'dropout'].mean(), 3))
df.groupby('Course')['dropout'].agg(tasa='mean', n='size').sort_values('tasa').round(3).T
"""),
        md("""
**Hecho:** sin nulos ni duplicados. 146 alumnos tienen 0 unidades inscritas en el 1.er semestre (38 % de deserción): no "fallaron",
simplemente no cursaron (no se puede usar la tasa de aprobación con ellos). La deserción por carrera va de 15 % (Nursing, 9500) a 56 % (Equinculture, 9130).
**Decisión:** `Course` como categórica (OHE con agrupación de infrecuentes <1 %); los 146 sin inscripción se mantienen
(la bandera `sin_evaluaciones_1s` los distingue) y se revisan en el análisis de errores.
"""),
    ]


def nb_02():
    return [
        md("""
# 02 — Calidad y preparación de datos (pipeline reproducible)
Toda transformación con estado se ajusta **solo dentro del fold de entrenamiento** gracias a `Pipeline` + `ColumnTransformer`
(`src/pipelines/preprocessor.py`). Aquí se inspecciona ese pipeline real (no una copia).
"""),
        code(HEAD + "from src.data import load_train\nfrom src.pipelines.preprocessor import build_preprocessor\nX, y, df = load_train()"),
        md("## Tipos y grupos de columnas (definidos una sola vez en `src/config.py`)"),
        code("""
pd.DataFrame({'grupo': ['numéricas', 'categóricas nominales', 'binarias', 'excluidas (2.º semestre, ADR-01)'],
              'n': [len(C.NUMERIC_BASE_COLS), len(C.CATEGORICAL_COLS), len(C.BINARY_COLS), len(C.SECOND_SEM_COLS)],
              'ejemplos': [C.NUMERIC_BASE_COLS[:3], C.CATEGORICAL_COLS[:3], C.BINARY_COLS[:3], C.SECOND_SEM_COLS[:2]]})
"""),
        md("## Pipeline lineal (logística) y pipeline de árboles"),
        code("""
from sklearn import set_config; set_config(display='diagram')
prep = build_preprocessor('linear'); prep
"""),
        code("""
Xt = prep.fit(X, y).transform(X)
names = prep.named_steps['ct'].get_feature_names_out()
print('entrada:', X.shape, '-> salida:', Xt.shape)
print('categorías agrupadas como infrecuentes por variable:')
ohe = prep.named_steps['ct'].named_transformers_['cat'].named_steps['ohe']
{c: list(map(int, inf)) for c, inf in zip(C.CATEGORICAL_COLS, ohe.infrequent_categories_) if inf is not None}
"""),
        md("""
**Decisiones (con evidencia del notebook 01):**

| Problema | Decisión | Justificación |
|---|---|---|
| Nota 1S = 0 cuando no hay aprobadas | → NaN + imputación con mediana de **train** + banderas | 0 no es una nota (mínimo real 9.8) |
| Nominales codificadas como enteros | OHE con `min_frequency=0.01` (lineal); Ordinal + soporte categórico nativo (HGB) | el código numérico no tiene orden; categorías raras → sobreajuste |
| Escalas distintas | `StandardScaler` solo en el lineal | los árboles son invariantes a transformaciones monótonas |
| Faltantes | no hay, pero se dejan imputadores en el pipeline | robustez en la app/API ante entradas incompletas |
| Variables del 2.º semestre | se excluyen antes del split (regla fija, no depende de los datos) | no existen al momento de predecir (fuga temporal) |
| Outliers (edad 70, notas altas) | se conservan | valores plausibles; la regularización limita su influencia |
"""),
        code("""
# Verificación de no-fuga: el pipeline ajustado en un subconjunto no 've' el resto
from sklearn.model_selection import train_test_split
Xa, Xb = train_test_split(X, test_size=.5, random_state=0)
p1 = build_preprocessor('linear').fit(Xa); p2 = build_preprocessor('linear').fit(X)
med_a = p1.named_steps['ct'].named_transformers_['num'].named_steps['imp'].statistics_
med_all = p2.named_steps['ct'].named_transformers_['num'].named_steps['imp'].statistics_
print('Las medianas dependen solo de los datos de ajuste:', not np.allclose(med_a, med_all))
"""),
    ]


def nb_04():
    return [
        md("""
# 04 — Experimentación sistemática (TF1): Optuna + MLflow + CV 5x5 pareada
**Diseño para no elegir y evaluar con los mismos datos:**
1. **Búsqueda** con Optuna (TPE, semilla 42, 40 trials por modelo) maximizando PR-AUC en una CV estratificada 5-fold con semilla **2026**.
2. **Comparación** de todos los candidatos con la **misma** CV repetida 5x5 (semilla 42) del TP1 → folds idénticos → diferencias pareadas.
3. **Selección** con la regla pre-declarada ADR-08: el mejor solo desplaza a uno más simple si la diferencia es "real"
   (IC 95 % bootstrap pareado excluye 0 **y** |media| ≥ 1 sd de las diferencias por fold).
4. Todo queda en **MLflow** (`mlflow.db`): cada trial, cada CV y la selección (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

Código: `src/experiments.py`. Este notebook lee sus salidas (`reports/tf1/`).
"""),
        code(HEAD + "opt = json.load(open(TF1 / 'optuna_resumen.json'))\n{k: {'mejor_PR_AUC_cv_interna': round(v['best_inner_pr_auc'], 4), **v['best_params']} for k, v in opt.items()}"),
        code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for ax, name in zip(axes, opt):
    t = pd.read_csv(TF1 / f'optuna_{name}_trials.csv')
    ax.plot(t['number'], t['value'], 'o', alpha=.5, label='trial'); ax.plot(t['number'], t['value'].cummax(), 'r-', label='mejor hasta ahora')
    ax.set_title(f'Optuna — {name}'); ax.set_xlabel('trial'); ax.set_ylabel('PR-AUC (CV interna)'); ax.legend()
plt.tight_layout(); plt.show()
pd.DataFrame({k: v['param_importance'] for k, v in opt.items()}).round(3)
"""),
        md("""
**Interpretación:** la búsqueda converge rápido (la logística alcanza su meseta en ~10 trials; HGB en ~25): el problema es poco sensible a hiperparámetros dentro de rangos razonables.
En la logística, `C` (regularización) explica ~98 % de la variación (fANOVA); el óptimo usa elastic-net con `l1_ratio≈0.75`, que **anula ~17 de 102 coeficientes** (selección implícita de categorías).
En HGB pesan `learning_rate` (53 %) y `max_iter` (21 %); Optuna eligió árboles pequeños (9 hojas), submuestreo de variables (46 %) y `class_weight='balanced'`.
"""),
        md("## Comparación 5x5 (mismos 25 folds para todos)"),
        code("""
res = pd.read_csv(TF1 / 'cv5x5_resumen.csv', index_col=0)
res[['pr_auc_media', 'pr_auc_sd', 'roc_auc_media', 'brier_media', 'f1@0.5_media']].round(4)
"""),
        code("""
folds = pd.read_csv(TF1 / 'cv5x5_folds.csv')
order = res.sort_values('pr_auc_media').index
plt.figure(figsize=(9, 4)); sns.boxplot(data=folds[folds.modelo.isin(order[1:])], y='modelo', x='pr_auc', order=order[1:])
plt.axvline(res.loc['logreg', 'pr_auc_media'], ls='--', c='gray', label='logreg TP1'); plt.legend(); plt.title('PR-AUC por fold (25 folds)'); plt.show()
pd.read_csv(TF1 / 'cv5x5_vs_tp1.csv', index_col=0)[['dif_media', 'dif_sd', 'folds_modelo_gana', 'dif_vs_tp1', 'ic95_lo', 'ic95_hi']].round(4)
"""),
        md("## Selección (regla ADR-08) y umbral"),
        code("""
exp = json.load(open(TF1 / 'experimentos.json'))
display(pd.read_csv(TF1 / 'seleccion_modelo.csv').round(4))
print('Modelo elegido:', exp['modelo_elegido']); print('Política de umbral:', exp['politica_umbral'])
pd.Series(exp['punto_operacion_oof']).round(3)
"""),
        md("""
**Lectura crítica de los resultados:**
- Todos los modelos superan con amplitud a los baselines (regla de dominio PR-AUC 0.50; azar 0.32).
- El ajuste con Optuna **no cambió materialmente** el desempeño: `logreg_tuned` = 0.8615 vs 0.8607 del TP1 (gana 19/25 folds, pero +0.0008).
  `hgb_tuned` mejora a `hist_gb` (+0.002) sin alcanzar a la logística.
- El **ensamble** (promedio logística + HGB) es el mejor en promedio (0.8654) y su ventaja sobre el TP1 es "real" (22/25 folds),
  pero frente a `logreg_tuned` la diferencia (+0.004 por fold, sd 0.004) **no cumple** la regla pre-declarada.
- **Decisión:** `logreg_tuned`. Razones: regla fijada *antes* de ver resultados (evita escoger a posteriori), ganancia del ensamble ≈ 0.5 puntos de PR-AUC
  (menos que la sd entre folds, 1.8 puntos), y la logística es más simple, más rápida de explicar (SHAP local en la app) y calibrada (Brier 0.104).
- Umbral: máxima precisión con recall OOF ≥ 85 % → **0.241** (≈ 40 alertas por cada 100 alumnos).
"""),
        code("""
import mlflow
mlflow.set_tracking_uri(C.MLFLOW_URI)
runs = mlflow.search_runs(experiment_names=[C.MLFLOW_EXPERIMENT])
print('corridas registradas en MLflow:', len(runs))
runs.groupby('tags.fase').size()
"""),
    ]


def nb_05():
    return [
        md("""
# 05 — Técnica adicional: segmentación de perfiles con K-Means + PCA
**Por qué en este problema:** (1) describir perfiles de alumno al cierre del 1.er semestre; (2) usar esos perfiles para el
**análisis de errores** (¿a qué perfil le falla el modelo?); (3) probar una hipótesis: ¿la pertenencia a un perfil agrega información al modelo?
Variables de perfil: rendimiento 1S, tasa de aprobación, notas de ingreso, edad, situación económica y turno (sin `Course` ni el objetivo).
Escalado + K-Means ajustados solo con train. PCA se usa **solo para visualizar**. Código: `src/clustering.py`.
"""),
        code(HEAD + "tab = pd.read_csv(TF1 / 'clustering_seleccion_k.csv'); display(tab.round(3)); Image(FIG / 'clustering_eleccion_k.png')"),
        md("""
**Elección de k:** silhouette máxima en k = 3 (0.227) con estabilidad casi perfecta entre semillas (ARI 0.99). k = 4–5 tienen
silhouette similar pero son inestables (ARI 0.70–0.88). Silhouette ≈ 0.2 indica **perfiles solapados**, no grupos naturales nítidos:
se usan como descripción, no como verdad.
"""),
        code("prof = pd.read_csv(TF1 / 'clustering_perfiles.csv', index_col=0); prof.T"),
        code("display(Image(FIG / 'clustering_pca.png')); Image(FIG / 'clustering_dropout_por_cluster.png')"),
        md("""
**Hecho:**
- **Sin avance académico** (25 % de train): mediana 0 aprobadas, 36 % con pensión atrasada → **78 %** de deserción.
- **Avance completo — mayores/nocturno** (14 %): mediana 33 años, 58 % nocturno, aprueban casi todo → 30 %.
- **Avance completo** (61 %): jóvenes, diurnos, 98 % pensión al día → 14 %.

**Interpretación:** el rendimiento académico domina la estructura (PC1 ≈ avance en 1S). La "línea" vertical a la izquierda del PCA son
los 146 alumnos con 0 unidades inscritas (desertan menos que el resto de su clúster): el clúster los agrupa con quienes no aprobaron, aunque su situación es distinta.
Los mayores/nocturnos desertan **el doble** que los jóvenes con igual rendimiento: el rendimiento no lo explica todo.
"""),
        md("## Hipótesis: ¿agregar el perfil como variable mejora al modelo?"),
        code("pd.Series(json.load(open(TF1 / 'clustering_como_variable.json')))"),
        md("""
**Resultado:** no aporta (Δ PR-AUC ≈ 0, IC 95 % incluye 0, gana 15/25 folds). Es lo esperable: el clúster es una función de variables
que el modelo ya usa. **Decisión:** el perfil **no** entra al modelo; se usa para describir alumnos en la app y para el análisis de errores (notebook 07).
"""),
        code("pd.read_csv(TF1 / 'pca_cargas.csv', index_col=0).round(2).sort_values('PC1')"),
    ]


def nb_06():
    return [
        md("""
# 06 — Interpretabilidad del modelo final (logística elastic-net, v1.0-tf1)
Tres vistas: **SHAP** (Permutation explainer en puntos de probabilidad sobre las 30 variables originales), **importancia por permutación**
(caída de PR-AUC en una partición interna de train) y **coeficientes**. Código: `src/interpret.py`.
"""),
        code(HEAD + "g = pd.read_csv(TF1 / 'interpretabilidad_global.csv', index_col=0); g.head(15).round(4)"),
        code("display(Image(FIG / 'shap_global_bar.png')); Image(FIG / 'shap_beeswarm.png')"),
        code("it = json.load(open(TF1 / 'interpretabilidad.json')); print('Spearman ranking SHAP vs permutación:', round(it['spearman_rank_shap_vs_perm'], 3)); Image(FIG / 'shap_dependencia.png')"),
        md("""
**Hecho:** unidades **aprobadas** en 1S es, por lejos, el factor dominante (media |SHAP| 0.185, 3.5x el siguiente); luego pensión al día,
unidades inscritas, carrera y nota. SHAP y permutación coinciden en el top-5 (Spearman de rankings 0.86).

**Interpretación (y precauciones):**
- *Inscritas* aparece con signo **positivo** (más inscritas → más riesgo) solo porque el modelo ya conoce las aprobadas: a igualdad de aprobadas,
  inscribir más significa aprobar una fracción menor. Leer el bloque 1S en conjunto, no variable por variable.
- *Desempleo* tiene SHAP no trivial pero solo existen 10 valores (uno por cohorte): es un **efecto cohorte**, no evidencia causal macroeconómica.
- *Carrera* (`Course`) es nominal: el "signo" calculado sobre su código no tiene sentido; importa *qué* carrera, no el número.
- El masker independiente de SHAP evalúa combinaciones poco realistas (p. ej. 12 aprobadas con nota indefinida). Por eso se contrasta con permutación.
- Nada de esto es causal: ser becado se asocia a menor riesgo, pero no prueba que otorgar becas lo reduzca.

**Coherencia con el dominio:** las señales principales (avance académico, deuda/pensión, edad) coinciden con la literatura de deserción temprana.
"""),
        code("pd.read_csv(TF1 / 'coeficientes_logreg.csv', index_col=0).head(15).round(3)"),
        md("## Explicaciones locales (casos del test, ya evaluado una única vez)"),
        code("display(Image(FIG / 'shap_casos_locales.png')); {k: {kk: v[kk] for kk in ['row_id', 'prob', 'real']} for k, v in it['casos_locales'].items()}"),
        md("""
- **VP más seguro:** pensión atrasada + 0 aprobadas + deudor → p ≈ 1.0. El modelo "razona" como un tutor lo haría.
- **FN más lejano:** desertor que aprobó 12/12 unidades (p ≈ 0): nada en los datos del 1S anticipa su salida. Es un límite de la información, no del algoritmo.
- **FP más seguro:** graduado de 53 años que aprobó 2/11 en 1S: el modelo alertó con razón aparente; luego se recuperó.
"""),
    ]


def nb_07():
    return [
        md("""
# 07 — Análisis de errores
Fuente principal: predicciones **OOF** (cada alumno de train predicho por un modelo que no lo vio) con el umbral fijado (0.241).
Confirmación en el **test** (ya evaluado; aquí solo se describe). Código: `src/error_analysis.py`.
"""),
        code(HEAD + "err = json.load(open(TF1 / 'errores.json'))\npd.DataFrame({'OOF (train)': err['oof']['conteo'], 'Test': err['test']['conteo']})"),
        md("## E1. ¿Los falsos positivos son falsas alarmas?"),
        code("""
pd.DataFrame({s: {'FP Enrolled': err[s]['E1_fp_por_estado_real'].get('Enrolled'), 'FP Graduate': err[s]['E1_fp_por_estado_real'].get('Graduate'),
                  '% de Enrolled alertados': err[s]['E1_tasa_fp_enrolled'], '% de Graduate alertados': err[s]['E1_tasa_fp_graduate']} for s in ['oof', 'test']}).round(3)
"""),
        code("Image(FIG / 'prob_por_estado_real.png')"),
        md("""
**Hecho:** el modelo alerta al **43 %** de los *Enrolled* pero solo al **11 %** de los *Graduate*; el 59 % de los FP son *Enrolled*.
**Interpretación:** muchos "falsos positivos" son alumnos con dificultades reales (no se graduaron a tiempo). Para una tutoría preventiva
esas alertas **no son desperdicio**. Parte del error proviene de la definición binaria del objetivo (Enrolled = negativo).
"""),
        md("## E2. ¿Quiénes son los desertores no detectados (FN)?"),
        code("display(pd.read_csv(TF1 / 'errores_oof_perfil_por_resultado.csv', index_col=0).round(2)); {k: err['oof'][k] for k in ['E2_fn_n', 'E2_fn_pct_aprobo_todo_1s', 'E2_fn_pct_pension_al_dia', 'E2_vp_pct_pension_al_dia']}"),
        md("""
**Hecho:** los FN se parecen a los VN, no a los VP: mediana 6/6 aprobadas, nota 12.8, **99 % con pensión al día** (vs 63 % de los VP);
el 52 % aprobó **todo** el 1.er semestre.
**Hipótesis (no verificables con estos datos):** abandonos por motivos posteriores al 1S (económicos sobrevenidos, cambio de carrera, traslado,
trabajo). **Evidencia vs especulación:** que su perfil de 1S sea "bueno" es evidencia; la causa de su salida es especulación.
**Implicancia:** el modelo es un detector de **dificultad académica/financiera temprana**; no detecta abandonos "silenciosos" de buenos alumnos.
"""),
        md("## E3. ¿En qué perfiles y segmentos falla más?"),
        code("display(Image(FIG / 'errores_por_perfil.png')); pd.DataFrame(err['perfiles_oof']).round(3)"),
        md("""
**Hecho:** en el perfil *Avance completo* (61 % de los alumnos, prevalencia 14 %) el modelo **pierde a la mitad de los desertores** (FNR 50 %, IC [0.44, 0.56]);
en *Sin avance académico* casi no pierde a nadie (FNR 1 %) pero alerta al 82 % de los que no desertan (FPR).
El patrón se repite en el test (FNR 47 % y 1 %).
**Decisión/propuesta:** no bajar el umbral globalmente (dispararía FP en el perfil de alto riesgo); en trabajo futuro, umbrales o seguimiento
diferenciados por perfil y nuevas fuentes (asistencia, LMS, encuestas) para el perfil *Avance completo*.
"""),
        code("""
seg = pd.read_csv(TF1 / 'errores_oof_segmentos.csv')
crs = seg[(seg.segmento == 'Course') & (seg.desertores >= 20)].sort_values('FNR', ascending=False)
from src.inference import COURSE_LABELS
crs.insert(2, 'carrera', crs.grupo.astype(int).map(COURSE_LABELS)); display(crs.round(3))
seg[seg.segmento.isin(['edad_banda', 'Gender', 'Scholarship holder', 'Daytime/evening attendance'])].round(3)
"""),
        md("""
**Hecho:** las carreras con más desertores no detectados son las de **menor** deserción (Nursing FNR 30 %, Social Service 30 %): ahí los que abandonan
lo hacen con buen rendimiento. Por edad, el FNR es mayor en ≤ 20 años y menor en 25+ (donde el FPR sube).
**Equidad:** el desempeño difiere por sexo y beca principalmente porque difieren las prevalencias; con estos datos no se puede afirmar
ni descartar trato injusto. Si se usa para asignar recursos, revisar FNR por grupo periódicamente.
"""),
        md("## E4. Calibración"),
        code("Image(FIG / 'calibracion.png')"),
        md("""
**Hecho:** la curva sigue la diagonal en OOF y test (Brier 0.104 / 0.097). Una probabilidad de 0.6 significa ~60 % de desertores reales.
**Implicancia:** las probabilidades pueden comunicarse tal cual en la app ("riesgo de 60 %"), no solo el ranking.
"""),
        md("## E5. Casos más difíciles"),
        code("pd.read_csv(TF1 / 'errores_oof_casos_dificiles.csv', index_col=[0, 1]).round(2).head(20)"),
    ]


def nb_08():
    return [
        md("""
# 08 — Evaluación final en test y uso del modelo fuera del notebook
El test congelado (885 alumnos) se evaluó **una vez en el TP1** (logística v0.1) y **una segunda y última vez en el TF1** (v1.0), con modelo y umbral
fijados antes solo con CV en train. Registros: `reports/test_evaluation_log.json` (TP1) y `reports/test_evaluation_log_tf1.json` (TF1).
"""),
        code(HEAD + """
tp1 = json.load(open(C.TEST_LOG)); tf1 = json.load(open(C.TEST_LOG_TF1))
def row(l):
    r = l['resultados']; op = r['punto_operacion']
    return {'modelo': l['modelo'], 'PR-AUC [IC95]': f"{r['pr_auc'][0]:.3f} [{r['pr_auc'][1]:.3f}, {r['pr_auc'][2]:.3f}]",
            'ROC-AUC': round(r['roc_auc'][0], 3), 'Brier': round(r['brier'][0], 3), 'umbral': round(op['umbral'], 3),
            'recall': round(op['recall'], 3), 'precisión': round(op['precision'], 3), 'VP': op['TP'], 'FP': op['FP'], 'FN': op['FN'], 'VN': op['TN'],
            'alertas/100': round(op['alertas_por_100_alumnos'], 1)}
pd.DataFrame({'TP1 (v0.1)': row(tp1), 'TF1 (v1.0)': row(tf1)})
"""),
        md("""
**Lectura:** el TF1 reproduce el desempeño del TP1 en test (PR-AUC 0.875 vs 0.873; mismo punto de operación: recall 86 %, precisión 69 %).
El desempeño en test cae dentro de lo esperado por la CV (0.862 ± 0.019): no hay señales de sobreajuste a la validación.
En términos operativos: de cada 100 alumnos, se alerta a 40; de los desertores reales se detecta a 86 de cada 100; de cada 10 alertas, ~7 son desertores
y la mayoría de las otras 3 son alumnos *Enrolled* (con dificultades).
La mejora del TF1 **no está en la métrica** sino en: experimentación trazable, modelo más parsimonioso (elastic-net), interpretabilidad,
análisis de errores y una herramienta usable.
"""),
        code("""
import subprocess
print(subprocess.run([sys.executable, '-m', 'src.evaluate_test', '--verify', '--stage', 'tf1'], cwd='..', capture_output=True, text=True).stdout)
"""),
        md("## Uso fuera del notebook: la misma capa de inferencia que usan la app y la API"),
        code("""
from src.inference import DropoutPredictor
pred = DropoutPredictor()
demo = pd.read_csv('../data/sample/estudiantes_demo.csv')
out = pd.concat([demo[['row_id', 'Course', 'Curricular units 1st sem (approved)', 'Tuition fees up to date']], pred.predict(demo)], axis=1)
out.sort_values('prob_dropout', ascending=False).head(10)
"""),
        code("""
ex = pred.explain(demo.iloc[[out.prob_dropout.idxmax()]])
print('prob. base:', round(ex.attrs['base'], 3)); ex
"""),
        code("""
from fastapi.testclient import TestClient
from api.main import app
c = TestClient(app)
print(c.get('/health').json())
c.post('/predict', json={'estudiantes': demo.head(2).drop(columns='row_id').to_dict(orient='records')}).json()
"""),
        md("""
**Cómo ejecutar la demo (ver README):**
- App: `streamlit run app/streamlit_app.py` → http://localhost:8501 (funciona sin internet).
- API: `uvicorn api.main:app --port 8000` → http://localhost:8000/docs
- Docker: `docker compose up --build`
"""),
    ]


def write_and_run(name, cells, execute=True):
    nb = nbf.v4.new_notebook(); nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    path = NB / name
    nbf.write(nb, path)
    if execute:
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.timeout=900", str(path)], check=True, cwd=NB)
    print("ok", name)


def main():
    NB.mkdir(exist_ok=True)
    for name, fn in [("01_eda.ipynb", nb_01), ("02_calidad_preparacion.ipynb", nb_02),
                     ("04_experimentacion_optuna_mlflow.ipynb", nb_04), ("05_clustering_pca.ipynb", nb_05),
                     ("06_interpretabilidad_shap.ipynb", nb_06), ("07_analisis_errores.ipynb", nb_07),
                     ("08_evaluacion_final_y_despliegue.ipynb", nb_08)]:
        write_and_run(name, fn())


if __name__ == "__main__":
    main()
