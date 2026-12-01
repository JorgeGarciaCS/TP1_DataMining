"""App Streamlit: alerta temprana de deserción al cierre del 1.er semestre (CC209 TF1).

Ejecutar desde la raíz del repo:
    streamlit run app/streamlit_app.py
Funciona 100 % offline (carga el pipeline serializado de models/; no depende de la API ni de internet).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import config as C
from src.inference import COURSE_LABELS, MARITAL_LABELS, DropoutPredictor, InputError

st.set_page_config(page_title="Alerta temprana de deserción", page_icon="🎓", layout="wide")


@st.cache_resource
def load():
    return DropoutPredictor()


pred = load()
card = pred.model_card()
SAMPLE = ROOT / "data" / "sample" / "estudiantes_demo.csv"
COLOR = {"Alto": "#c0504d", "Medio": "#f79646", "Bajo": "#4f81bd"}

st.title("🎓 Alerta temprana de deserción universitaria")
st.caption(f"Modelo {card['modelo']} v{card['version']} · predicción al cierre del 1.er semestre · "
           f"umbral de alerta = {pred.threshold:.2f} (recall ≥ {C.MIN_RECALL:.0%} en validación). "
           "Herramienta de apoyo para priorizar tutorías: no decide por el tutor ni explica causas.")

tab1, tab2, tab3 = st.tabs(["👤 Evaluar un estudiante", "📄 Evaluar un lote (CSV)", "ℹ️ Sobre el modelo"])


def show_result(row: pd.DataFrame):
    res = pred.predict(row).iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Probabilidad de deserción", f"{res['prob_dropout']:.0%}")
    c2.markdown(f"**Nivel de riesgo**<br><span style='font-size:1.6em;color:{COLOR[res['nivel_riesgo']]}'>"
                f"{res['nivel_riesgo']}</span>", unsafe_allow_html=True)
    c3.markdown(f"**Perfil más cercano (clúster)**<br>{res.get('perfil', '—')}", unsafe_allow_html=True)
    if res["alerta"]:
        st.warning("⚠️ Supera el umbral de alerta: se sugiere contacto de tutoría / bienestar.")
    else:
        st.success("Por debajo del umbral de alerta.")
    with st.spinner("Calculando explicación (SHAP)…"):
        tab = pred.explain(row, top=8)
    st.subheader("¿Qué empuja esta predicción?")
    t = tab.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh([f"{v} = {x:g}" for v, x in zip(t["variable"], t["valor"])], t["contribucion"],
            color=["#c0504d" if c > 0 else "#4f81bd" for c in t["contribucion"]])
    ax.axvline(0, c="gray", lw=.8)
    ax.set_xlabel("contribución a la probabilidad")
    ax.set_title("rojo = sube el riesgo · azul = lo baja", fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption(f"Probabilidad promedio de referencia: {tab.attrs['base']:.0%}. Las contribuciones son "
               "asociaciones aprendidas por el modelo, no causas (ver limitaciones).")


with tab1:
    d = pred.defaults
    with st.form("form"):
        st.markdown("**Datos de ingreso**")
        a1, a2, a3, a4 = st.columns(4)
        courses = sorted(COURSE_LABELS)
        course = a1.selectbox("Carrera", courses, index=courses.index(int(d["Course"])),
                              format_func=lambda c: f"{COURSE_LABELS[c]} ({c})")
        age = a2.number_input("Edad al ingreso", 17, 70, int(d["Age at enrollment"]))
        adm = a3.number_input("Nota de admisión (0-200)", 0.0, 200.0, float(d["Admission grade"]))
        prev = a4.number_input("Nota estudios previos (0-200)", 0.0, 200.0, float(d["Previous qualification (grade)"]))
        b1, b2, b3, b4, b5, b6 = st.columns(6)
        gender = b1.selectbox("Sexo", [0, 1], format_func=lambda v: "Mujer" if v == 0 else "Hombre")
        day = b2.selectbox("Turno", [1, 0], format_func=lambda v: "Diurno" if v == 1 else "Nocturno")
        marital = b3.selectbox("Estado civil", list(MARITAL_LABELS), format_func=MARITAL_LABELS.get)
        displaced = b4.selectbox("Desplazado", [0, 1], index=int(d["Displaced"]), format_func=lambda v: "Sí" if v else "No")
        intl = b5.selectbox("Internacional", [0, 1], format_func=lambda v: "Sí" if v else "No")
        nee = b6.selectbox("NEE", [0, 1], format_func=lambda v: "Sí" if v else "No")
        st.markdown("**Situación económica**")
        e1, e2, e3 = st.columns(3)
        tuition = e1.selectbox("Pensión al día", [1, 0], format_func=lambda v: "Sí" if v else "No")
        debtor = e2.selectbox("Deudor", [0, 1], format_func=lambda v: "Sí" if v else "No")
        schol = e3.selectbox("Becado", [0, 1], format_func=lambda v: "Sí" if v else "No")
        st.markdown("**Rendimiento en el 1.er semestre**")
        s1, s2, s3, s4, s5, s6 = st.columns(6)
        enr = s1.number_input("Unidades inscritas", 0, 30, int(d["Curricular units 1st sem (enrolled)"]))
        ev = s2.number_input("Evaluaciones rendidas", 0, 50, int(d["Curricular units 1st sem (evaluations)"]))
        appr = s3.number_input("Unidades aprobadas", 0, 30, int(d["Curricular units 1st sem (approved)"]))
        grade = s4.number_input("Promedio (0-20, 0 si no aprobó)", 0.0, 20.0, float(d["Curricular units 1st sem (grade)"]))
        cred = s5.number_input("Convalidadas", 0, 30, 0)
        woe = s6.number_input("Sin evaluación", 0, 30, 0)
        with st.expander("Otras variables (por defecto: valor típico de entrenamiento)"):
            o = st.columns(4)
            other = {}
            rest = ["Application mode", "Application order", "Previous qualification", "Nacionality",
                    "Mother's qualification", "Father's qualification", "Mother's occupation",
                    "Father's occupation", "Unemployment rate", "Inflation rate", "GDP"]
            for i, c in enumerate(rest):
                other[c] = o[i % 4].number_input(c, value=float(d[c]))
        go = st.form_submit_button("Calcular riesgo", type="primary")
    if go:
        if appr > enr:
            st.error("Las unidades aprobadas no pueden superar a las inscritas.")
        else:
            row = {**other, "Course": course, "Age at enrollment": age, "Admission grade": adm,
                   "Previous qualification (grade)": prev, "Gender": gender, "Daytime/evening attendance": day,
                   "Marital status": marital, "Displaced": displaced, "International": intl,
                   "Educational special needs": nee, "Tuition fees up to date": tuition, "Debtor": debtor,
                   "Scholarship holder": schol, "Curricular units 1st sem (enrolled)": enr,
                   "Curricular units 1st sem (evaluations)": ev, "Curricular units 1st sem (approved)": appr,
                   "Curricular units 1st sem (grade)": grade if appr > 0 else 0.0,
                   "Curricular units 1st sem (credited)": cred,
                   "Curricular units 1st sem (without evaluations)": woe}
            show_result(pd.DataFrame([row])[pred.features])

with tab2:
    st.write("Suba un CSV con las 30 columnas de entrada (mismos nombres que el dataset UCI, sin variables "
             "del 2.º semestre). Separador `,` o `;`.")
    if SAMPLE.exists():
        st.download_button("Descargar CSV de ejemplo", SAMPLE.read_bytes(), "estudiantes_demo.csv", "text/csv")
    up = st.file_uploader("CSV de estudiantes", type=["csv"])
    use_demo = st.button("…o usar el CSV de ejemplo")
    df = None
    if up is not None:
        df = pd.read_csv(up, sep=None, engine="python")
    elif use_demo and SAMPLE.exists():
        df = pd.read_csv(SAMPLE)
    if df is not None:
        fill = st.checkbox("Completar columnas faltantes con valores típicos", value=False)
        try:
            res = pred.predict(df, fill_missing=fill)
        except InputError as e:
            st.error(str(e))
        else:
            out = pd.concat([df, res], axis=1).sort_values("prob_dropout", ascending=False)
            k1, k2, k3 = st.columns(3)
            k1.metric("Estudiantes", len(out))
            k2.metric("Alertas", int(out["alerta"].sum()), f"{out['alerta'].mean():.0%}")
            k3.metric("Riesgo alto (p ≥ 0.5)", int((out["nivel_riesgo"] == "Alto").sum()))
            front = ["prob_dropout", "nivel_riesgo", "alerta", "perfil"]
            front += [c for c in ["row_id", "Course", "Curricular units 1st sem (approved)",
                                  "Tuition fees up to date"] if c in out.columns]
            st.dataframe(out[front + [c for c in out.columns if c not in front]], use_container_width=True, height=420)
            st.download_button("Descargar resultados", out.to_csv(index=False).encode("utf-8"),
                               "predicciones_desercion.csv", "text/csv")
            st.bar_chart(out["perfil"].value_counts() if "perfil" in out else out["nivel_riesgo"].value_counts())

with tab3:
    test = card.get("test", {})
    cv = card.get("cv", {})
    st.markdown(f"""
**Pregunta:** ¿qué estudiantes tienen alto riesgo de abandonar la carrera, usando solo lo que se sabe al
cierre del 1.er semestre?

**Datos:** UCI *Predict students' dropout and academic success* (CC BY 4.0), 4 424 estudiantes de un
politécnico de Portugal (2008-2019). Positivo = *Dropout*; *Enrolled* y *Graduate* = negativo.

**Desempeño** (PR-AUC; azar = prevalencia ≈ 0.32):
- Validación cruzada 5x5 en train: **{cv.get('pr_auc_media', float('nan')):.3f}** ± {cv.get('pr_auc_sd', float('nan')):.3f}
- Test congelado (885 alumnos): **{test.get('pr_auc', [float('nan')])[0]:.3f}**,
  recall {test.get('recall', float('nan')):.0%}, precisión {test.get('precision', float('nan')):.0%}

**Niveles:** Alto = p ≥ 0.50 · Medio = umbral ≤ p < 0.50 · Bajo = p < umbral ({pred.threshold:.2f}).

**Limitaciones:** asociaciones, no causas; una sola institución portuguesa (requiere reentrenar y
validar antes de usarse en otra universidad, p. ej. en Perú); ~1 de cada 7 desertores no se detecta
(sobre todo quienes aprobaron todo el 1.er semestre); las variables macro solo distinguen cohortes.
""")
    st.code("Usuario → App Streamlit / API FastAPI → validación → Pipeline (FirstSemesterFeatures → "
            "ColumnTransformer) → Modelo → probabilidad + umbral → alerta, perfil y explicación SHAP", language=None)
