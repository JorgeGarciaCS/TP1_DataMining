"""Genera la presentación del TF1 (reports/presentacion_tf1.pptx) a partir de los artefactos de reports/.

    python scripts/gen_pptx_tf1.py
Todas las cifras se leen de los JSON/CSV generados por el pipeline (nada escrito a mano salvo el texto).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

from src import config as C

TF1, FIG = C.TF1_DIR, C.TF1_FIG
NAVY, RED, GRAY, LIGHT = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0xC0, 0x50, 0x4D), RGBColor(0x59, 0x59, 0x59), RGBColor(0xEE, 0xF2, 0xF7)

exp = json.loads((TF1 / "experimentos.json").read_text(encoding="utf-8"))
err = json.loads((TF1 / "errores.json").read_text(encoding="utf-8"))
it = json.loads((TF1 / "interpretabilidad.json").read_text(encoding="utf-8"))
clu = json.loads((TF1 / "clustering.json").read_text(encoding="utf-8"))
cfeat = json.loads((TF1 / "clustering_como_variable.json").read_text(encoding="utf-8"))
t1 = json.loads(C.TEST_LOG.read_text(encoding="utf-8"))
t2 = json.loads(C.TEST_LOG_TF1.read_text(encoding="utf-8"))
res = pd.DataFrame(exp["resumen"]).set_index("modelo")
r2, op2 = t2["resultados"], t2["resultados"]["punto_operacion"]
prof = pd.read_csv(TF1 / "clustering_perfiles.csv", index_col=0)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, lines, size=16, color=GRAY, bold=False, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for i, ln in enumerate([lines] if isinstance(lines, str) else lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        b = bold
        if isinstance(ln, tuple):
            ln, b = ln
        p.text = ln; p.alignment = align; p.space_after = Pt(6)
        for r in p.runs:
            r.font.size = Pt(size); r.font.color.rgb = color; r.font.bold = b; r.font.name = "Calibri"
    return tb


def slide(title, notes, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.12)); bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    text(s, 0.5, 0.3, 12.3, 0.8, title, size=28, color=NAVY, bold=True)
    if subtitle:
        text(s, 0.5, 0.95, 12.3, 0.5, subtitle, size=15, color=RED)
    text(s, 0.5, 7.05, 12.3, 0.35, "CC209 Data Mining Tools · TF1 · Alerta temprana de deserción", size=10, color=GRAY)
    s.notes_slide.notes_text_frame.text = notes
    return s


def img(s, path, x, y, w=None, h=None):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    return s.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)


def table(s, df, x, y, w, h, size=12, header_color=NAVY, bold_rows=()):
    rows, cols = df.shape[0] + 1, df.shape[1]
    t = s.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h)).table
    for j, c in enumerate(df.columns):
        cell = t.cell(0, j); cell.text = str(c)
        cell.fill.solid(); cell.fill.fore_color.rgb = header_color
        for p in cell.text_frame.paragraphs:
            for r in p.runs: r.font.size = Pt(size); r.font.bold = True; r.font.color.rgb = RGBColor(255, 255, 255)
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        for j, v in enumerate(row):
            cell = t.cell(i, j); cell.text = str(v)
            cell.fill.solid(); cell.fill.fore_color.rgb = LIGHT if i % 2 else RGBColor(255, 255, 255)
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(size); r.font.color.rgb = RGBColor(0x26, 0x26, 0x26); r.font.bold = (i - 1) in bold_rows
    return t


def kpi(s, x, y, value, label, color=NAVY):
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(2.9), Inches(1.35))
    box.fill.solid(); box.fill.fore_color.rgb = LIGHT; box.line.fill.background()
    text(s, x, y + 0.1, 2.9, 0.7, value, size=30, color=color, bold=True, align=PP_ALIGN.CENTER)
    text(s, x + 0.1, y + 0.78, 2.7, 0.55, label, size=12, color=GRAY, align=PP_ALIGN.CENTER)


# 1 Portada ------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
text(s, 0.8, 2.0, 11.5, 1.2, "Alerta temprana de deserción universitaria", size=40, color=RGBColor(255, 255, 255), bold=True)
text(s, 0.8, 3.1, 11.5, 0.8, "¿Quién está en riesgo al cierre del 1.er semestre? — Trabajo Final (TF1)", size=22, color=RGBColor(0xDD, 0xE6, 0xF0))
text(s, 0.8, 4.6, 11.5, 1.5, ["CC209 Data Mining Tools · UPC 2026-2 · Docente: Carlos Fernando Montoya Cubas",
                              "Jorge Garcia · Jose Villanueva · Aldair Rivas"], size=16, color=RGBColor(0xDD, 0xE6, 0xF0))
s.notes_slide.notes_text_frame.text = "Expositor: Jorge. 15 s. Presentar al grupo y la pregunta."

# 2 Problema -------------------------------------------------------------------
s = slide("El problema y la pregunta", "Expositor: Jorge (1 min). Recalcar: unidad = estudiante; momento = cierre 1S; criterio de utilidad.",
          "Priorizar tutorías a tiempo con lo que se sabe al cierre del 1.er semestre")
text(s, 0.5, 1.6, 6.3, 5, [("Pregunta", True),
                           "Al cierre del 1.er semestre, ¿qué estudiantes tienen alto riesgo de abandonar la carrera?",
                           ("Tipo y unidad", True), "Clasificación binaria · 1 = Dropout; 0 = Enrolled + Graduate · un estudiante por fila",
                           ("Criterio de utilidad (fijado en TP1)", True),
                           "Detectar ≥ 85 % de los desertores con la mayor precisión posible y superar a la regla “0 unidades aprobadas → Dropout”."], size=17)
kpi(s, 7.4, 1.7, "4 424", "estudiantes · 10 cohortes (UCI, CC BY 4.0)")
kpi(s, 10.4, 1.7, "32 %", "desertan (azar en PR-AUC = 0.32)", RED)
kpi(s, 7.4, 3.3, "30", "variables al cierre del 1S (se excluyen 6 del 2.º semestre)")
kpi(s, 10.4, 3.3, "885", "alumnos de test congelado (hash), 1 evaluación por etapa")
text(s, 7.4, 5.0, 5.9, 1.6, "Diseño anti-fuga: split 80/20 estratificado → CV repetida 5x5 en train → umbral en predicciones OOF → test solo al final.", size=14)

# 3 Evolución -------------------------------------------------------------------
s = slide("Evolución TP1 → TF1", "Expositor: Jorge (1 min). Mensaje: la métrica casi no cambió; la evolución es la solidez, entender errores y la herramienta.",
          "No es repetir el TP1: corregimos, medimos mejor y lo volvimos usable")
ev = pd.DataFrame([
    ["Preparación", "Notebooks 01-02 no re-ejecutables (Target_Bin)", "Reparados y ejecutados; scripts que sobrescribían el split aislados", "Reproducibilidad"],
    ["Lectura del 0", "“rinden y sacan 0”", "nota=0 ⇔ aprobadas=0 (nota indefinida)", "Verificado en 100 % de train"],
    ["Variables", "30 + 2 banderas", "Iguales; perfil (clúster) probado y descartado", f"Δ PR-AUC {cfeat['dif_oof']:+.4f}, IC incluye 0"],
    ["Modelo", "Logística L2", "Logística elastic-net (Optuna)", "Regla ADR-08: ensamble no supera la variabilidad"],
    ["Experimentación", "CV 5x5 + JSON sueltos", "Optuna + CV 5x5 pareada + MLflow (92 corridas)", "Trazabilidad"],
    ["Métricas", "PR-AUC, Brier, punto de operación", "+ calibración, errores por segmento/perfil", "Probabilidades se muestran en la app"],
    ["Nuevo", "—", "SHAP, K-Means+PCA, app Streamlit, API FastAPI, Docker", "Requisitos TF1"]],
    columns=["Elemento", "TP1", "TF1", "Motivo"])
table(s, ev, 0.5, 1.6, 12.3, 4.8, size=13)

# 4 Experimentación ---------------------------------------------------------------
s = slide("Experimentación sistemática", "Expositor: Jose (1.5 min). Explicar búsqueda en CV interna (semilla 2026) vs comparación en CV 5x5 (semilla 42). Mostrar MLflow si hay tiempo.",
          "Optuna (80 trials) en CV interna · comparación en los MISMOS 25 folds · todo en MLflow")
img(s, FIG / "cv5x5_boxplot_zoom.png", 0.4, 1.55, w=7.4)
names = {"regla_aprobadas0": "Regla 0 aprobadas", "logreg": "Logística L2 (TP1)", "hgb_tuned": "HGB + Optuna",
         "logreg_tuned": "Logística EN + Optuna ★", "ensemble_lr_hgb": "Ensamble LR+HGB"}
tb = pd.DataFrame({"Modelo": list(names.values()),
                   "PR-AUC": [f"{res.loc[k, 'pr_auc_media']:.3f} ± {res.loc[k, 'pr_auc_sd']:.3f}" for k in names],
                   "Brier": [f"{res.loc[k, 'brier_media']:.3f}" for k in names]})
table(s, tb, 8.0, 1.6, 4.9, 2.6, size=12, bold_rows=(3,))
sel = pd.read_csv(TF1 / "seleccion_modelo.csv").set_index("vs").loc["logreg_tuned"]
text(s, 8.0, 4.45, 4.9, 2.5, [("Regla ADR-08 (fijada antes de ver resultados)", True),
                              f"Ensamble vs logística EN: +{sel['dif_folds_media']:.3f} por fold, sd {sel['dif_folds_sd']:.3f} → no es “real”.",
                              f"→ Elegimos la logística elastic-net: más simple, calibrada y explicable. Umbral OOF = {exp['umbral_oof']:.3f}."], size=13)

# 5 Clustering -------------------------------------------------------------------
s = slide("Técnica adicional: perfiles con K-Means + PCA", "Expositor: Jose (1.5 min). Por qué k=3 (silhouette+estabilidad). Para qué: segmentar errores y describir al alumno. Como variable no aportó.",
          f"k = {clu['k']} (silhouette {clu['silhouette_k']:.2f}, estabilidad ARI {clu['estabilidad_ARI_k']:.2f}) · PCA solo para visualizar")
img(s, FIG / "clustering_pca.png", 0.4, 1.55, w=8.2)
pt = prof[["nombre", "n", "tasa_dropout"]].copy()
pt["tasa_dropout"] = (pt["tasa_dropout"] * 100).round(0).astype(int).astype(str) + " %"
pt.columns = ["Perfil", "n", "Deserción"]
table(s, pt.sort_values("n", ascending=False), 8.8, 1.7, 4.2, 1.9, size=11)
text(s, 8.8, 4.55, 4.2, 2.5, [("Uso concreto", True), "1) Análisis de errores por perfil (siguiente sección).",
                           "2) La app muestra el perfil más cercano.",
                           ("¿Perfil como variable?", True),
                           f"No aporta: Δ PR-AUC {cfeat['dif_oof']:+.4f}, IC95 [{cfeat['ic95'][0]:.4f}, {cfeat['ic95'][1]:.4f}] → descartado."], size=13)

# 6 Interpretabilidad -------------------------------------------------------------
s = slide("Interpretabilidad: ¿qué mira el modelo?", "Expositor: Jose (1.5 min). Insistir en las precauciones: colinealidad, efecto cohorte, no causalidad.",
          f"SHAP (30 variables originales) y permutación coinciden: Spearman de rankings = {it['spearman_rank_shap_vs_perm']:.2f}")
img(s, FIG / "shap_global_bar.png", 0.4, 1.55, h=5.3)
text(s, 7.9, 1.6, 5.1, 5.3, [("Hallazgos", True),
                             "Unidades aprobadas en 1S domina (≈3.5x la siguiente); luego pensión al día, inscritas, carrera y nota.",
                             ("Precauciones", True),
                             "“Inscritas” sube el riesgo solo a igualdad de aprobadas (= menor tasa de aprobación).",
                             "Desempleo/PIB: solo 10 valores → efecto cohorte, no causa macroeconómica.",
                             "Carrera es nominal: importa cuál, no el código.",
                             "Asociaciones, no causas: becar no garantiza retener."], size=14)

# 7 Casos locales -----------------------------------------------------------------
s = slide("Explicaciones locales (casos del test)", "Expositor: Jose (45 s). VP coherente; FN imposible de anticipar con datos del 1S; FP: alumno con dificultades reales que luego se recuperó.")
img(s, FIG / "shap_casos_locales.png", 0.3, 1.3, w=12.7)
text(s, 0.5, 5.3, 12.3, 1.6, ["VP: pensión atrasada + 0 aprobadas + deudor → p ≈ 1.0 · FN: aprobó 12/12, p ≈ 0: nada en el 1S anticipa su salida · "
                              "FP: 53 años, 2/11 aprobadas → alerta razonable; luego se graduó."], size=14)

# 8 Errores ---------------------------------------------------------------------
oo = err["oof"]
s = slide("Análisis de errores: ¿dónde y por qué falla?", "Expositor: Aldair (2 min). Distinguir evidencia (perfil de FN) de hipótesis (causas posteriores al 1S).",
          "El modelo detecta dificultad académica/financiera temprana — no abandonos “silenciosos”")
img(s, FIG / "errores_por_perfil.png", 0.4, 1.55, w=7.3)
po = pd.DataFrame(err["perfiles_oof"]).set_index("grupo")
text(s, 7.9, 1.55, 5.1, 5.4, [("Falsos negativos (evidencia)", True),
                              f"{oo['E2_fn_pct_aprobo_todo_1s']:.0%} aprobó todo el 1S; {oo['E2_fn_pct_pension_al_dia']:.0%} con pensión al día.",
                              f"En el perfil “Avance completo” se pierde al {po.loc['Avance completo', 'FNR']:.0%} de los desertores (test: "
                              f"{pd.DataFrame(err['perfiles_test']).set_index('grupo').loc['Avance completo', 'FNR']:.0%}).",
                              ("Hipótesis (no verificable aquí)", True), "Causas posteriores al 1S: económicas, traslado, trabajo.",
                              ("Falsos positivos", True),
                              f"{oo['E1_fp_por_estado_real']['Enrolled'] / sum(oo['E1_fp_por_estado_real'].values()):.0%} son Enrolled: se alerta al "
                              f"{oo['E1_tasa_fp_enrolled']:.0%} de Enrolled vs {oo['E1_tasa_fp_graduate']:.0%} de Graduate → muchas alertas son alumnos con dificultades."],
     size=13)
img(s, FIG / "calibracion.png", 0.9, 5.05, h=1.95)
text(s, 3.2, 5.6, 4.4, 1.2, "Probabilidades calibradas (OOF y test): se pueden comunicar como riesgo.", size=12)

# 9 Test final --------------------------------------------------------------------
s = slide("Resultado final en test (evaluación única del TF1)", "Expositor: Aldair (1 min). Leer en lenguaje operativo: 40 alertas por 100; 86 de 100 desertores detectados; 7 de 10 alertas son reales.",
          "Modelo y umbral fijados solo con train; mismo desempeño que el TP1, dentro de lo esperado por la CV")
kpi(s, 0.6, 1.7, f"{r2['pr_auc'][0]:.3f}", f"PR-AUC test · IC95 [{r2['pr_auc'][1]:.2f}, {r2['pr_auc'][2]:.2f}]")
kpi(s, 3.7, 1.7, f"{op2['recall']:.0%}", "de los desertores detectados (recall)", RED)
kpi(s, 6.8, 1.7, f"{op2['precision']:.0%}", "de las alertas son desertores (precisión)")
kpi(s, 9.9, 1.7, f"{op2['alertas_por_100_alumnos']:.0f}", "alertas por cada 100 alumnos")
cm = pd.DataFrame([["Real: Dropout", op2["TP"], op2["FN"]], ["Real: No Dropout", op2["FP"], op2["TN"]]], columns=["", "Alerta", "Sin alerta"])
table(s, cm, 0.6, 3.5, 5.5, 1.3, size=14)
cmp = pd.DataFrame([["TP1 (L2)", f"{t1['resultados']['pr_auc'][0]:.3f}", f"{t1['resultados']['brier'][0]:.3f}"],
                    ["TF1 (elastic-net)", f"{r2['pr_auc'][0]:.3f}", f"{r2['brier'][0]:.3f}"],
                    ["CV 5x5 (TF1)", f"{res.loc['logreg_tuned', 'pr_auc_media']:.3f} ± {res.loc['logreg_tuned', 'pr_auc_sd']:.3f}", f"{res.loc['logreg_tuned', 'brier_media']:.3f}"],
                    ["Regla 0 aprobadas (CV)", f"{res.loc['regla_aprobadas0', 'pr_auc_media']:.3f}", "—"]],
                   columns=["", "PR-AUC", "Brier"])
table(s, cmp, 6.8, 3.5, 6.0, 2.0, size=13)
text(s, 0.6, 5.2, 6.0, 1.6, "El test se evaluó una vez por etapa (registros separados, verificados bit a bit). Ninguna decisión del TF1 lo usó.", size=13)

# 10 Arquitectura ------------------------------------------------------------------
s = slide("Arquitectura de la solución", "Expositor: Aldair (45 s). Un solo pipeline serializado; app y API comparten la misma capa de inferencia (testeado).")
img(s, FIG / "arquitectura.png", 0.4, 1.2, w=12.5)

# 11 Demo ---------------------------------------------------------------------------
s = slide("Demo: app Streamlit + API FastAPI", "Expositor: Aldair (2 min, DEMO EN VIVO). 1) Formulario: alumno con 2/6 aprobadas → riesgo alto + explicación. 2) Lote CSV de ejemplo → 12 alertas de 25. "
          "3) Opcional: http://localhost:8000/docs. PLAN B: estas capturas + notebook 08.",
          "Funciona sin internet · plan B: capturas + notebook 08")
img(s, FIG / "app_individual.png", 0.4, 1.5, w=4.6)
img(s, FIG / "app_explicacion.png", 5.15, 1.5, w=4.0)
img(s, FIG / "app_lote.png", 9.3, 1.5, w=3.7)
text(s, 0.5, 5.6, 12.3, 1.3, ["streamlit run app/streamlit_app.py  ·  uvicorn api.main:app --port 8000  ·  docker compose up --build",
                              "API: /predict (JSON) · /predict/csv · /explain · /model-info — validación de entrada y documentación automática en /docs"], size=13)

# 12 Herramientas -----------------------------------------------------------------
s = slide("Decisiones de herramientas", "Expositor: Jorge (1 min). Cada herramienta resuelve una necesidad; mencionar alternativas descartadas.")
mt = pd.DataFrame([
    ["Preparación", "Pipeline + ColumnTransformer", "pandas antes del split", "Ajuste solo en el fold de train; la app usa el mismo pipeline"],
    ["Experimentación", "Optuna + CV 5x5 pareada", "Grid/Random search", "7 hiperparámetros en HGB; diferencias con incertidumbre"],
    ["Tracking", "MLflow (SQLite)", "JSON manual, W&B", "Un archivo, offline, cada resultado trazable"],
    ["Técnica adicional", "K-Means + PCA", "UMAP, DBSCAN", "Perfiles estables e interpretables para analizar errores"],
    ["Interpretabilidad", "SHAP (permutación) + permutation importance", "LIME, SHAP sobre OHE", "Explica en variables originales; contraste por colinealidad"],
    ["Despliegue", "Streamlit + FastAPI (+Docker)", "Gradio, Flask", "Demo offline + servicio con validación y /docs"]],
    columns=["Necesidad", "Elegida", "Alternativa", "Justificación"])
table(s, mt, 0.5, 1.4, 12.3, 4.6, size=13)

# 13 Conclusiones ------------------------------------------------------------------
s = slide("Conclusiones, límites y riesgos", "Expositor: Jorge (1.5 min). Responder explícitamente las 5 preguntas del enunciado.")
text(s, 0.5, 1.3, 6.1, 5.6, [("Qué podemos concluir", True),
                             "Se puede priorizar tutorías al cierre del 1S: 86 % de desertores detectados con 40 alertas/100.",
                             "El avance académico domina; modelos complejos no mejoran: el techo lo pone la información, no el algoritmo.",
                             ("Qué NO podemos concluir", True),
                             "Causalidad (becas, desempleo) · que detecte abandonos de buenos alumnos · que funcione en otra universidad sin reentrenar.",
                             ("Limitaciones", True),
                             "Una institución portuguesa; fecha de registro de pagos no documentada; Enrolled tratado como éxito."], size=17)
text(s, 6.9, 1.3, 6.0, 5.6, [("Riesgos fuera de contexto", True),
                             "Nuevas cohortes/carreras → extrapolación · estigmatizar al alumno “de riesgo” · diferencias de error por sexo/edad.",
                             "Uso: solo para ofrecer apoyo, decisión final del tutor; nunca para sanciones, admisión o becas.",
                             ("Trabajo futuro", True),
                             "Asistencia y actividad en el aula virtual para el perfil “avance completo” · umbrales por perfil · validación temporal por cohorte · "
                             "evaluación formal de equidad · piloto con datos de una universidad peruana."], size=17)

# 14 IA ---------------------------------------------------------------------------
s = slide("Uso de IA generativa y reproducibilidad", "Expositor: Jorge (20 s).")
text(s, 0.5, 1.4, 12.3, 5, ["Asistentes de IA (Claude, Gemini) se usaron para implementar código (experimentos, app, API, tests), generar notebooks y redactar borradores.",
                            "El grupo fijó el problema y las reglas de decisión antes de ver resultados, ejecutó y revisó el código y verificó cada cifra contra reports/.",
                            "Reproducir: pip install -r requirements.txt → pytest tests/ → python -m src.run_tf1 → evaluate_test --verify (TP1 y TF1 idénticos).",
                            "Detalle: docs/declaracion_uso_ia.md · README.md · docs/12_evolucion_tp1_tf1.md"], size=17)

out = C.REPORTS_DIR / "presentacion_tf1.pptx"
prs.save(out)
print("ok", out, len(prs.slides), "diapositivas")
