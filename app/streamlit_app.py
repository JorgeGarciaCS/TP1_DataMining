"""App Streamlit: alerta temprana de deserción al cierre del 1.er semestre (CC209 TF1).

Ejecutar desde la raíz del repo:
    streamlit run app/streamlit_app.py
Funciona 100 % offline (carga el pipeline serializado de models/; no depende de la API ni de internet).

La app solo PRESENTA: la probabilidad, el nivel, el perfil y la explicación vienen siempre de
`src.inference.DropoutPredictor` (predict / explain / model_card). Las cifras del modelo se leen de
`models/` (metadatos y `contexto_app.json`); ninguna está escrita a mano.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from app.labels import (BINARY_LABELS, CODE_LABELS, COURSE_ES, MARITAL_ES, P1, code_name, describe,
                        format_value, label)
from app.reglas import validar_rendimiento
from src import config as C
from src.inference import DropoutPredictor, InputError

st.set_page_config(page_title="Alerta temprana de deserción", page_icon=":material/school:", layout="wide")

# Paleta de la presentación (ver .streamlit/config.toml): papel crema, tinta azul marino y un acento naranja.
# Tinta en tres roles; el naranja de la marca marca la selección y "sube el riesgo"; su tono oscuro rellena los
# botones (blanco sobre #D9622B no llega a 4.5:1, sobre #B4501F sí).
NARANJA, NARANJA_TINTA, AZUL = "#D9622B", "#B4501F", "#3B6EA5"
TEXTO, TEXTO_2, TEXTO_3 = "#13233F", "#46526A", "#5F6B80"
FONDO, PISTA, NEUTRO = "#F7F6F1", "#E3E7EE", "#B9C2D0"
# Punto de nivel (detalle distintivo): solo las alertas llevan color; "Bajo" queda en tinta tenue.
RISK_COLOR = {"Alto": "#B23A2E", "Medio": "#8F5E14", "Bajo": TEXTO_3}


FUENTES = Path(__file__).parent / "static" / "fonts"   # IBM Plex (OFL), servida sin internet


def _fuente_graficos() -> str:
    """Registra IBM Plex en matplotlib para que los gráficos usen la misma letra que la interfaz."""
    from matplotlib import font_manager as fm
    for ttf in FUENTES.glob("*.ttf"):
        fm.fontManager.addfont(str(ttf))
    disponibles = {f.name for f in fm.fontManager.ttflist}
    return next((f for f in ("IBM Plex Sans", "Segoe UI", "Arial", "DejaVu Sans") if f in disponibles), "DejaVu Sans")


plt.rcParams.update({"figure.facecolor": FONDO, "axes.facecolor": FONDO, "savefig.facecolor": FONDO,
                     "font.family": _fuente_graficos(), "font.size": 10,
                     "font.monospace": ["IBM Plex Mono", "DejaVu Sans Mono"],
                     "axes.edgecolor": NEUTRO, "axes.linewidth": 0.8, "text.color": TEXTO,
                     "axes.labelcolor": TEXTO_2, "axes.labelsize": 9, "xtick.color": TEXTO_3,
                     "ytick.color": TEXTO, "xtick.labelsize": 9, "ytick.labelsize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
                     "axes.titleweight": "normal", "axes.titlecolor": TEXTO_2, "axes.titlelocation": "left"})

CSS = f"""
<style>
@font-face {{ font-family: "IBM Plex Sans"; font-weight: 400; src: url("app/static/fonts/IBMPlexSans-Regular.ttf"); }}
@font-face {{ font-family: "IBM Plex Sans"; font-weight: 500 700; src: url("app/static/fonts/IBMPlexSans-Medium.ttf"); }}
@font-face {{ font-family: "IBM Plex Mono"; font-weight: 400; src: url("app/static/fonts/IBMPlexMono-Regular.ttf"); }}
@font-face {{ font-family: "IBM Plex Mono"; font-weight: 500 700; src: url("app/static/fonts/IBMPlexMono-Medium.ttf"); }}
html, body, .stApp {{ font-family: "IBM Plex Sans", sans-serif; }}
.stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp h5, .stApp h6, .stApp [data-baseweb="select"] div, .stApp [data-baseweb="tab"] p, .stApp button p,
.stApp [data-testid="stMarkdownContainer"] div, .stApp [data-testid="stMetricValue"] div,
.stApp [data-testid="stFileUploaderDropzoneInstructions"] span {{ font-family: "IBM Plex Sans", sans-serif !important; }}
.stApp code, .stApp pre, .stApp .meta, .stApp .mono, .stApp .regla .marca span {{
    font-family: "IBM Plex Mono", monospace !important; }}
.block-container {{ padding-top: 40px; padding-bottom: 64px; max-width: 1440px; }}
h1 {{ font-weight: 500 !important; font-size: 2.25rem !important; letter-spacing: -0.01em; padding-bottom: 4px !important; }}
h3, h4, h5 {{ font-weight: 500 !important; color: {TEXTO}; }}
h4 {{ padding-top: 24px !important; }}
h5 {{ font-size: 15px !important; color: {TEXTO_2} !important; padding: 8px 0 0 !important; }}
[data-testid="stMetricValue"] {{ font-variant-numeric: tabular-nums; font-weight: 500; }}
[data-testid="stMetricLabel"] p {{ color: {TEXTO_2}; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: {TEXTO_3}; }}
[data-baseweb="tag"] {{ background-color: {PISTA} !important; border-radius: 6px !important; }}
[data-baseweb="tag"] span {{ color: {TEXTO} !important; }}
[data-baseweb="tag"] svg {{ fill: {TEXTO_3} !important; color: {TEXTO_3} !important; }}
button[kind="primary"], button[kind="primaryFormSubmit"] {{
    background-color: {NARANJA_TINTA} !important; border-color: {NARANJA_TINTA} !important; color: #fff !important; }}
button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {{
    background-color: #9C4519 !important; border-color: #9C4519 !important; }}
.meta {{ font-size: 12px; color: {TEXTO_3};
        font-variant-numeric: tabular-nums; margin: 0 0 8px; }}
.lead {{ font-size: 16px; color: {TEXTO_2}; margin: 0 0 4px; max-width: 48rem; }}
.ficha {{ background: #fff; border: 1px solid rgba(19,35,63,.10); border-radius: 12px; padding: 20px 24px 16px; }}
.ficha .rotulo {{ font-size: 14px; color: {TEXTO_2}; margin-bottom: 8px; }}
.ficha .fila {{ display: flex; align-items: baseline; gap: 16px; }}
.ficha .cifra {{ font-size: 48px; line-height: 1; font-weight: 500; color: {TEXTO}; font-variant-numeric: tabular-nums; }}
.nivel {{ display: inline-flex; align-items: center; gap: 8px; font-size: 16px; font-weight: 500; }}
.punto {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; flex: none; }}
.regla {{ position: relative; height: 8px; background: {PISTA}; border-radius: 4px; margin: 24px 0 36px; }}
.regla .relleno {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 4px; }}
.regla .marca {{ position: absolute; top: -6px; bottom: -6px; width: 1px; background: {TEXTO_2}; }}
.regla .marca span {{ position: absolute; top: 24px; left: 0; transform: translateX(-50%); white-space: nowrap;
        font-size: 12px; color: {TEXTO_3}; }}
.regla .alumno {{ position: absolute; top: 50%; width: 16px; height: 16px; border-radius: 50%;
        border: 3px solid #fff; transform: translate(-50%, -50%); box-shadow: 0 1px 2px rgba(0,0,0,.18); }}
.estado {{ font-size: 15px; color: {TEXTO}; }}
.nota {{ border: 1px solid rgba(19,35,63,.10); border-radius: 12px; padding: 16px 20px; color: {TEXTO};
        font-size: 15px; line-height: 1.55; background: rgba(255,255,255,.5); margin-bottom: 16px; }}
.nota p {{ margin: 0 0 8px; }}
.nota p:last-child {{ margin: 0; }}
.nota ul {{ margin: 4px 0 0; padding-left: 20px; }}
.nota.error {{ border-color: rgba(178,58,46,.40); }}
.lado .rotulo {{ font-size: 14px; color: {TEXTO_2}; margin-bottom: 4px; }}
.lado .valor {{ font-size: 28px; line-height: 1.2; font-weight: 500; color: {TEXTO}; font-variant-numeric: tabular-nums; }}
.lado .valor.texto {{ font-size: 18px; line-height: 1.35; }}
.lado .pie {{ font-size: 13px; color: {TEXTO_3}; margin-top: 4px; }}
.lado + .lado {{ margin-top: 24px; }}
.ficha .pie-ficha {{ border-top: 1px solid rgba(19,35,63,.10); margin-top: 20px; padding-top: 16px;
        display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.5fr); gap: 16px; }}
.ficha .pie-ficha .valor {{ font-size: 22px; }}
.ficha .pie-ficha .lado + .lado {{ margin-top: 0; }}
.ficha .pie-ficha .valor.texto {{ font-size: 15px; }}
.ficha.vacia .cifra {{ color: {NEUTRO}; }}
.ficha.vacia .estado {{ color: {TEXTO_3}; }}
div[data-testid="stColumn"]:has(.pin), div[data-testid="column"]:has(.pin) {{
        position: sticky; top: 64px; align-self: flex-start; }}
.leyenda {{ display: flex; gap: 20px; font-size: 13px; color: {TEXTO_2}; margin: 4px 0 8px; }}
.leyenda span {{ display: inline-flex; align-items: center; gap: 8px; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

ENR, EVA, APR, GRD = P1 + "(enrolled)", P1 + "(evaluations)", P1 + "(approved)", P1 + "(grade)"
CRE, WOE = P1 + "(credited)", P1 + "(without evaluations)"
SAMPLE = ROOT / "data" / "sample" / "estudiantes_demo.csv"
CTX_PATH = C.MODELS_DIR / "contexto_app.json"


@st.cache_resource
def load() -> DropoutPredictor:
    return DropoutPredictor()


@st.cache_data
def load_context() -> dict:
    return json.loads(CTX_PATH.read_text(encoding="utf-8")) if CTX_PATH.exists() else {}


def miles(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def pct(x, d: int = 0) -> str:
    """Un solo formato de porcentaje en toda la app: '98 %'."""
    return "—" if x is None or pd.isna(x) else f"{x * 100:.{d}f} %"


def punto(nivel: str) -> str:
    return f"<span class='punto' style='background:{RISK_COLOR[nivel]}'></span>"


def nota(parrafos: list[str], error: bool = False):
    """Bloque de contexto sobrio (reemplaza las cajas azul, verde y amarilla de Streamlit)."""
    html = "".join(f"<p>{x}</p>" for x in parrafos)
    st.markdown(f"<div class='nota{' error' if error else ''}'>{html}</div>", unsafe_allow_html=True)


pred = load()
card = pred.model_card()
ctx = load_context()
PERFILES = {p["nombre"]: p for p in ctx.get("perfiles", {}).values()}

st.title("Alerta temprana de deserción")
st.markdown("<p class='lead'>Qué estudiantes conviene contactar primero al cierre del 1.er semestre. Apoya la "
            "decisión del tutor; no la reemplaza ni explica causas</p>"
            f"<p class='meta'>{card['modelo']} v{card['version']} · umbral de alerta {pred.threshold:.2f} · "
            f"recall ≥ {C.MIN_RECALL * 100:.0f} % en validación · sin variables del 2.º semestre</p>",
            unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Evaluar un estudiante", "Evaluar un lote (CSV)", "Sobre el modelo"])


# ====================================================================== evaluación individual
def _marcas() -> str:
    return "".join(f"<div class='marca' style='left:{x * 100:.2f}%'><span>{t}</span></div>"
                   for x, t in [(pred.threshold, f"umbral {pred.threshold:.2f}"), (0.5, "alto 0.50")])


def ficha_riesgo(p: float, nivel: str, alerta: bool, pie: str) -> str:
    """Momento principal: la cifra, el punto de nivel, la regla de riesgo con el umbral y el 0.50 y, al pie,
    la tasa de aprobación y el perfil más cercano."""
    color = RISK_COLOR[nivel]
    estado = ("Supera el umbral de alerta: se sugiere contacto de tutoría o bienestar" if alerta
              else "Por debajo del umbral de alerta")
    return f"""<div class='ficha'>
<div class='rotulo'>Probabilidad de deserción</div>
<div class='fila'><span class='cifra'>{pct(p)}</span>
<span class='nivel' style='color:{color}'>{punto(nivel)}Riesgo {nivel.lower()}</span></div>
<div class='regla'>
<div class='relleno' style='width:{p * 100:.2f}%;background:{color};opacity:.22'></div>
{_marcas()}
<div class='alumno' style='left:{p * 100:.2f}%;background:{color}'></div>
</div>
<div class='estado'>{estado}</div>
<div class='pie-ficha'>{pie}</div>
</div>"""


def ficha_vacia() -> str:
    """Estado inicial del panel derecho: la regla sin alumno, para que se entienda qué va a aparecer."""
    return f"""<div class='ficha vacia'>
<div class='rotulo'>Probabilidad de deserción</div>
<div class='fila'><span class='cifra'>— %</span></div>
<div class='regla'>{_marcas()}</div>
<div class='estado'>Complete los datos del estudiante y pulse Calcular riesgo</div>
</div>"""


def dato_lateral(rotulo: str, valor: str, pie: str = "", texto: bool = False) -> str:
    return (f"<div class='lado'><div class='rotulo'>{rotulo}</div>"
            f"<div class='valor{' texto' if texto else ''}'>{valor}</div>"
            + (f"<div class='pie'>{pie}</div>" if pie else "") + "</div>")


def contexto_perfil(perfil: str, p: float, alerta: bool, tasa: float | None):
    """J5: el perfil es el 'más cercano'; se explica con su tasa de deserción y cuándo no fiarse de él."""
    s = PERFILES.get(perfil)
    if s is None:
        return
    lo, hi = json.loads(s["ic95"])
    txt = [f"<b>Perfil más cercano: {perfil}.</b> En entrenamiento, la deserción promedio de este perfil fue "
           f"<b>{pct(s['tasa_dropout'])}</b> (IC 95 %: {lo * 100:.0f}–{pct(hi)}; {miles(s['n_train'])} alumnos). Es el grupo "
           "de alumnos más parecido considerando a la vez notas, avance académico, pagos, beca, edad, turno "
           "y desplazamiento; no significa que el estudiante comparta todas sus características."]
    if tasa is not None and abs(tasa - s["tasa_aprobacion_tipica"]) >= 0.25:
        txt.append(f"Su tasa de aprobación ({pct(tasa)}) es muy distinta de la típica del perfil "
                   f"({pct(s['tasa_aprobacion_tipica'])}): guíese más por su probabilidad individual "
                   f"({pct(p)}) que por el promedio del perfil.")
    if not alerta and s.get("fnr_test") is not None and s["fnr_test"] >= 0.3:
        txt.append(f"En este perfil el modelo no alertó a {pct(s['fnr_test'])} de los desertores del test. "
                   "Una probabilidad baja no descarta el riesgo; mantenga el seguimiento habitual.")
    nota(txt)


def grafico_explicacion(tab: pd.DataFrame):
    t = tab.iloc[::-1]
    pp = t["contribucion"].to_numpy() * 100
    fig, ax = plt.subplots(figsize=(10, 0.44 * len(t) + 1.1))
    ax.barh([describe(v, x) for v, x in zip(t["variable"], t["valor"])], pp, height=0.62,
            color=[NARANJA if c > 0 else AZUL for c in pp])
    ax.axvline(0, c=TEXTO_3, lw=.8)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color=PISTA, lw=.8)
    ax.set_axisbelow(True)
    lim = max(abs(pp).max(), 1) * 1.35
    ax.set_xlim(-lim, lim)
    for i, c in enumerate(pp):
        ax.text(c + (lim * 0.02 if c >= 0 else -lim * 0.02), i, f"{c:+.1f}", va="center",
                ha="left" if c >= 0 else "right", fontsize=9, color=TEXTO_2)
    ax.set_xlabel("Contribución en puntos porcentuales")
    ax.set_title("Naranja sube el riesgo, azul lo baja")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def calcular(row: pd.DataFrame) -> dict:
    """Predicción y explicación se calculan una sola vez al enviar el formulario y se guardan en la sesión."""
    res = pred.predict(row).iloc[0]
    with st.spinner("Calculando explicación (SHAP)"):
        tab = pred.explain(row, top=8)
    return {"row": row, "res": res, "tab": tab}


def panel_resultado(r: dict | None):
    """Panel derecho de la vista de expediente: la ficha (o su estado vacío) y la nota del perfil."""
    st.markdown("<div class='pin'></div><h4>Resultado</h4>", unsafe_allow_html=True)
    if r is None:
        st.markdown(ficha_vacia(), unsafe_allow_html=True)
        return
    row, res = r["row"], r["res"]
    p, nivel, alerta, perfil = float(res["prob_dropout"]), res["nivel_riesgo"], bool(res["alerta"]), res.get("perfil")
    enr, appr = int(row[ENR].iloc[0]), int(row[APR].iloc[0])
    tasa = appr / enr if enr > 0 else None
    s = PERFILES.get(perfil)
    pie = (dato_lateral("Aprobación, 1.er semestre", pct(tasa), f"{appr} de {enr} unidades")
           + dato_lateral("Perfil más cercano", perfil or "—",
                          f"deserción histórica {pct(s['tasa_dropout'])}" if s else "", texto=True))
    st.markdown(ficha_riesgo(p, nivel, alerta, pie), unsafe_allow_html=True)
    if perfil:
        st.write("")
        contexto_perfil(perfil, p, alerta, tasa)


def explicacion(r: dict):
    tab, p = r["tab"], float(r["res"]["prob_dropout"])
    st.markdown("#### Qué empuja esta predicción")
    g, _ = st.columns([3, 1])
    with g:
        grafico_explicacion(tab)
    st.caption(f"Se parte de la probabilidad promedio de referencia ({pct(tab.attrs['base'])}) y cada barra "
               f"muestra cuánto la sube o la baja esa característica hasta llegar a {pct(p)} (se muestran las 8 "
               "más influyentes). Son asociaciones aprendidas por el modelo, no causas.")
    with st.expander("Ver como tabla"):
        st.dataframe(pd.DataFrame({"Variable": [label(v) for v in tab["variable"]],
                                   "Valor": [format_value(v, x) for v, x in zip(tab["variable"], tab["valor"])],
                                   "Contribución (p.p.)": (tab["contribucion"] * 100).round(1)}),
                     hide_index=True, use_container_width=True)


def opciones(var: str) -> list[int]:
    """Códigos que aparecen en entrenamiento (contexto_app.json). Respaldo: el fondo SHAP, que es una muestra de
    200 alumnos y deja fuera categorías reales (p. ej. 18 de las 19 nacionalidades)."""
    en_train = ctx.get("categorias_train", {}).get(var)
    base = en_train if en_train else pred.background[var].astype(int)
    codes = set(base) | {int(pred.defaults[var])}
    return sorted(codes, key=lambda c: code_name(var, c))


def select_codigo(col, var: str):
    ops = opciones(var)
    return col.selectbox(label(var), ops, index=ops.index(int(pred.defaults[var])),
                         format_func=lambda c: code_name(var, c))


def select_binaria(col, var: str, titulo: str | None = None, primero: int | None = None):
    ops = [0, 1] if primero is None else [primero, 1 - primero]
    d = int(pred.defaults[var])
    return col.selectbox(titulo or label(var), ops, index=ops.index(d),
                         format_func=lambda v: BINARY_LABELS[var][v])


with tab1:
    d = pred.defaults
    SS1 = st.session_state
    izq, der = st.columns([7, 5], gap="large")
    izq.markdown("<h4>Datos del estudiante</h4>", unsafe_allow_html=True)
    with izq.form("form"):
        st.markdown("##### Datos de ingreso")
        a1, a2 = st.columns([2, 1])
        a3, a4 = st.columns(2)
        courses = sorted(COURSE_ES, key=COURSE_ES.get)
        course = a1.selectbox("Carrera", courses, index=courses.index(int(d["Course"])), format_func=COURSE_ES.get)
        age = a2.number_input("Edad al ingreso", 17, 70, int(d["Age at enrollment"]))
        adm = a3.number_input("Nota de admisión (0-200)", 0.0, 200.0, float(d["Admission grade"]))
        prev = a4.number_input("Nota de estudios previos (0-200)", 0.0, 200.0,
                               float(d["Previous qualification (grade)"]))
        b1, b2, b3 = st.columns(3)
        b4, b5, b6 = st.columns(3)
        gender = select_binaria(b1, "Gender")
        day = select_binaria(b2, "Daytime/evening attendance", primero=1)
        marital = b3.selectbox("Estado civil", list(MARITAL_ES), index=list(MARITAL_ES).index(int(d["Marital status"])),
                               format_func=MARITAL_ES.get)
        displaced = select_binaria(b4, "Displaced", "Desplazado")
        # En los datos, "International" = nacionalidad no portuguesa (84 de 84 casos en train): se deriva de la
        # nacionalidad para que no se pueda ingresar una combinación imposible.
        nac = select_codigo(b5, "Nacionality")
        intl = int(nac != 1)
        nee = select_binaria(b6, "Educational special needs", "Nec. educ. especiales")
        st.markdown("##### Situación económica")
        e1, e2, e3 = st.columns(3)
        tuition = select_binaria(e1, "Tuition fees up to date", primero=1)
        debtor = select_binaria(e2, "Debtor")
        schol = select_binaria(e3, "Scholarship holder")
        st.markdown("##### Rendimiento en el 1.er semestre")
        s1, s2, s3 = st.columns(3)
        s4, s5, s6 = st.columns(3)
        enr = s1.number_input("Unidades inscritas", 0, 30, int(d[ENR]))
        ev = s2.number_input("Evaluaciones rendidas", 0, 50, int(d[EVA]))
        appr = s3.number_input("Unidades aprobadas", 0, 30, int(d[APR]))
        grade = s4.number_input("Promedio (0-20)", 0.0, 20.0, float(d[GRD]),
                                help="Escala portuguesa 0-20, se aprueba con 10. Si no aprobó ninguna unidad, "
                                     "el promedio se registra como 0.")
        cred = s5.number_input("Unidades convalidadas", 0, 30, 0)
        woe = s6.number_input("Unidades sin evaluación", 0, 30, 0)
        with st.expander("Otras variables (por defecto: valor típico de entrenamiento)"):
            o = st.columns(3)
            other = {}
            for i, var in enumerate(["Application mode", "Previous qualification",
                                     "Mother's qualification", "Father's qualification",
                                     "Mother's occupation", "Father's occupation"]):
                other[var] = select_codigo(o[i % 3], var)
            m = st.columns(2) + st.columns(2)
            other["Application order"] = m[0].number_input(
                label("Application order"), 0, 9, int(d["Application order"]),
                help="0 = primera opción del postulante … 9 = última.")
            macro_help = "Variable macroeconómica de Portugal en el año de ingreso: solo distingue la cohorte."
            other["Unemployment rate"] = m[1].number_input(label("Unemployment rate"), 0.0, 30.0,
                                                           float(d["Unemployment rate"]), help=macro_help)
            other["Inflation rate"] = m[2].number_input(label("Inflation rate"), -5.0, 15.0,
                                                        float(d["Inflation rate"]), help=macro_help)
            other["GDP"] = m[3].number_input(label("GDP"), -10.0, 10.0, float(d["GDP"]), help=macro_help)
        go = st.form_submit_button("Calcular riesgo", type="primary", icon=":material/query_stats:")
    if go:
        errores = validar_rendimiento(enr, ev, appr, grade, woe)
        with izq:
            if errores:
                SS1.pop("resultado", None)
                nota(["<b>Revise los datos del 1.er semestre</b><ul>" + "".join(f"<li>{e}</li>" for e in errores)
                      + "</ul>"], error=True)
            elif appr == 0 and grade != 0:
                nota([f"Como no aprobó ninguna unidad, el promedio se fija en 0 (ingresó {grade:.2f}): así está "
                      "registrado en los datos con los que se entrenó el modelo."])
        if not errores:
            row = {**other, "Course": course, "Age at enrollment": age, "Admission grade": adm,
                   "Previous qualification (grade)": prev, "Gender": gender, "Daytime/evening attendance": day,
                   "Marital status": marital, "Displaced": displaced, "Nacionality": nac, "International": intl,
                   "Educational special needs": nee, "Tuition fees up to date": tuition, "Debtor": debtor,
                   "Scholarship holder": schol, ENR: enr, EVA: ev, APR: appr,
                   GRD: grade if appr > 0 else 0.0, CRE: cred, WOE: woe}
            SS1["resultado"] = calcular(pd.DataFrame([row])[pred.features])
    with der:
        panel_resultado(SS1.get("resultado"))
    if SS1.get("resultado"):
        explicacion(SS1["resultado"])


# ====================================================================== lote CSV
def tabla_resumen(df: pd.DataFrame, X: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    ids = df["row_id"] if "row_id" in df.columns else pd.Series(np.arange(1, len(df) + 1), index=df.index)
    enr, appr = X[ENR].astype(int), X[APR].astype(int)
    out = pd.DataFrame({
        "ID": ids,
        "Probabilidad": res["prob_dropout"],
        "Nivel": res["nivel_riesgo"],
        "Alerta": res["alerta"].map({True: "Sí", False: "No"}),
        "Perfil": res.get("perfil", pd.Series("—", index=df.index)),
        "Carrera": X["Course"].map(lambda c: code_name("Course", c)),
        "Aprobadas / inscritas": appr.astype(str) + " / " + enr.astype(str),
        "Tasa de aprobación": (appr / enr.where(enr > 0)),
        "Pensión al día": X["Tuition fees up to date"].map(lambda v: format_value("Tuition fees up to date", v)),
        "Deudor": X["Debtor"].map(lambda v: format_value("Debtor", v)),
        "Becado": X["Scholarship holder"].map(lambda v: format_value("Scholarship holder", v)),
    }, index=df.index).sort_values("Probabilidad", ascending=False)
    out.insert(0, "Prioridad", np.arange(1, len(out) + 1))
    return out


def histograma(probs: pd.Series):
    """Cada barra toma el color del nivel que le corresponde: el umbral se lee en el propio gráfico."""
    bordes = np.linspace(0, 1, 21)
    cuenta, _ = np.histogram(probs, bins=bordes)
    centros = (bordes[:-1] + bordes[1:]) / 2
    colores = [RISK_COLOR[pred.risk_level(c)] if pred.risk_level(c) != "Bajo" else NEUTRO for c in centros]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(centros, cuenta, width=0.046, color=colores)
    for x, t in [(pred.threshold, f"umbral {pred.threshold:.2f}"), (0.5, "alto 0.50")]:
        ax.axvline(x, color=TEXTO_2, lw=.8, ls=(0, (3, 3)))
        ax.text(x, 1.02, t, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8,
                color=TEXTO_3, family="monospace")
    ax.set_xlabel("Probabilidad de deserción")
    ax.set_ylabel("Estudiantes")
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f} %")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="y", color=PISTA, lw=.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def color_nivel(v: str) -> str:
    """Solo la celda del nivel lleva color (punto de nivel), no la fila entera."""
    return f"color: {RISK_COLOR.get(v, TEXTO)}; font-weight: 500"


def csv_bytes(resumen: pd.DataFrame, X: pd.DataFrame) -> bytes:
    """Resumen en español + las 30 columnas de entrada con su nombre original (el archivo se puede volver
    a subir a la app o a la API)."""
    full = pd.concat([resumen, X.loc[resumen.index]], axis=1)
    return full.to_csv(index=False).encode("utf-8-sig")


with tab2:
    st.markdown("<p class='lead'>Suba un CSV con las 30 columnas de entrada: mismos nombres que el dataset UCI, sin "
                "variables del 2.º semestre, separadas por coma o punto y coma</p>", unsafe_allow_html=True)
    SS = st.session_state
    u1, u2 = st.columns([3, 1], vertical_alignment="center")
    up = u1.file_uploader("CSV de estudiantes", type=["csv"])
    if SAMPLE.exists():
        if u2.button("Usar el CSV de ejemplo", icon=":material/table_view:", use_container_width=True):
            SS["lote"], SS["lote_id"] = ("estudiantes_demo.csv", pd.read_csv(SAMPLE)), "demo"
        u2.download_button("Descargar el ejemplo", SAMPLE.read_bytes(), "estudiantes_demo.csv", "text/csv",
                           icon=":material/download:", use_container_width=True)
    if up is not None and SS.get("lote_id") != getattr(up, "file_id", up.name):
        try:
            SS["lote"] = (up.name, pd.read_csv(up, sep=None, engine="python"))
            SS["lote_id"] = getattr(up, "file_id", up.name)
        except Exception as e:  # noqa: BLE001
            st.error(f"No se pudo leer el CSV: {e}")

    if "lote" in SS:
        nombre, df = SS["lote"]
        st.markdown(f"<p class='meta'>{nombre} · {len(df)} filas</p>", unsafe_allow_html=True)
        fill = st.checkbox("Completar columnas faltantes con valores típicos de entrenamiento", value=False)
        try:
            res = pred.predict(df, fill_missing=fill)
            X = pred.validate(df, fill_missing=fill)
        except InputError as e:
            st.error(str(e))
        else:
            resumen = tabla_resumen(df, X, res)
            alertas = resumen[resumen["Alerta"] == "Sí"]

            k = st.columns(4)
            for col, html in zip(k, [
                    dato_lateral("Estudiantes", str(len(resumen)), nombre),
                    dato_lateral("Con alerta", str(len(alertas)), f"{pct(len(alertas) / len(resumen))} del lote"),
                    dato_lateral(f"{punto('Alto')} Riesgo alto", str(int((resumen["Nivel"] == "Alto").sum())),
                                 "probabilidad de 50 % o más"),
                    dato_lateral(f"{punto('Medio')} Riesgo medio", str(int((resumen["Nivel"] == "Medio").sum())),
                                 f"entre {pct(pred.threshold)} y 50 %")]):
                col.markdown(html, unsafe_allow_html=True)

            st.markdown("#### A quién contactar primero")
            f1, f2, f3 = st.columns([1.2, 2, 1], vertical_alignment="bottom")
            niveles = f1.multiselect("Nivel de riesgo", ["Alto", "Medio", "Bajo"], default=["Alto", "Medio", "Bajo"])
            perfiles = sorted(resumen["Perfil"].unique())
            sel_perf = f2.multiselect("Perfil", perfiles, default=perfiles)
            solo = f3.toggle("Solo alertas", value=False)
            vista = resumen[resumen["Nivel"].isin(niveles) & resumen["Perfil"].isin(sel_perf)]
            if solo:
                vista = vista[vista["Alerta"] == "Sí"]

            st.markdown(f"<p class='meta'>De mayor a menor probabilidad · {len(vista)} de {len(resumen)} "
                        "estudiantes</p>", unsafe_allow_html=True)
            # "Alerta" no se muestra: equivale a nivel Medio o Alto (se conserva en filtros y descargas)
            mostrar = vista.drop(columns="Alerta").assign(
                **{"Tasa de aprobación": vista["Tasa de aprobación"].map(pct)})
            sty = (mostrar.style.map(color_nivel, subset=["Nivel"])
                   .format({"Probabilidad": pct, "Nivel": lambda v: f"● {v}"}))
            st.dataframe(sty, hide_index=True, use_container_width=True,
                         height=min(460, 35 * (len(vista) + 1) + 3),
                         column_config={"Nivel": st.column_config.TextColumn(width="small"),
                                        "Perfil": st.column_config.TextColumn(width="large")})

            d1, d2, _ = st.columns([1, 1, 2])
            d1.download_button(f"Descargar alertas ({len(alertas)})", csv_bytes(alertas, X),
                               "alertas_desercion.csv", "text/csv", type="primary", disabled=alertas.empty,
                               icon=":material/download:", use_container_width=True)
            d2.download_button("Descargar todo", csv_bytes(resumen, X), "predicciones_desercion.csv", "text/csv",
                               use_container_width=True)
            st.caption("Los archivos incluyen el resumen en español y las 30 columnas de entrada con su nombre "
                       "original, para volver a cargarlos en la app o en la API")

            g1, g2 = st.columns([5, 6], gap="large")
            with g1:
                st.markdown("#### Distribución de probabilidades")
                if len(vista):
                    histograma(vista["Probabilidad"])
                st.caption("Estudiantes filtrados. Las barras en color superan el umbral de alerta; las rojizas "
                           "están en riesgo alto")
            with g2:
                st.markdown("#### Alertas por perfil")
                por_perfil = (resumen.groupby("Perfil")
                              .agg(Estudiantes=("ID", "size"), Alertas=("Alerta", lambda s: (s == "Sí").sum()))
                              .sort_values("Alertas", ascending=False))
                por_perfil["% con alerta"] = (por_perfil["Alertas"] / por_perfil["Estudiantes"]).map(pct)
                if PERFILES:
                    por_perfil["Deserción histórica"] = [pct(PERFILES[p]["tasa_dropout"]) if p in PERFILES else "—"
                                                         for p in por_perfil.index]
                st.dataframe(por_perfil, use_container_width=True)

            with st.expander("Ver todas las variables de entrada"):
                legible = X.loc[resumen.index].apply(lambda col: col.map(lambda v: format_value(col.name, v)))
                legible.columns = [label(c) for c in legible.columns]
                legible.insert(0, "ID", resumen["ID"])
                st.dataframe(legible, hide_index=True, use_container_width=True)


# ====================================================================== sobre el modelo
def figura(nombre: str, pie: str):
    path = C.TF1_FIG / nombre
    if path.exists():
        st.image(str(path), use_container_width=True)
        st.caption(pie)
    else:
        st.caption(f"Figura {nombre} no disponible en esta instalación")


def grafico_errores_perfil():
    """Errores por perfil (validación OOF, umbral fijado), redibujado desde models/contexto_app.json."""
    perf = sorted(PERFILES.values(), key=lambda s: s["tasa_dropout"])
    y = np.arange(len(perf))
    fnr = [s["fnr_oof"] * 100 for s in perf]
    fpr = [s["fpr_oof"] * 100 for s in perf]
    fig, ax = plt.subplots(figsize=(9, 2.9))
    ax.barh(y + 0.18, fnr, height=0.34, color=RISK_COLOR["Alto"], label="Desertores sin alerta")
    ax.barh(y - 0.18, fpr, height=0.34, color=NEUTRO, label="Falsas alertas")
    for yi, a, b in zip(y, fnr, fpr):
        ax.text(a + 1, yi + 0.18, f"{a:.0f} %", va="center", fontsize=9, color=TEXTO_2)
        ax.text(b + 1, yi - 0.18, f"{b:.0f} %", va="center", fontsize=9, color=TEXTO_3)
    ax.set_yticks(y, [f"{s['nombre']}\n{miles(s['n_train'])} alumnos · deserción {s['tasa_dropout'] * 100:.0f} %"
                      for s in perf])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f} %")
    ax.grid(axis="x", color=PISTA, lw=.8)
    ax.set_axisbelow(True)
    ax.set_title("Errores por perfil, validación OOF con el umbral fijado")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def grafico_shap_global(imp: dict, top: int = 10):
    s = pd.Series(imp).head(top)[::-1] * 100
    fig, ax = plt.subplots(figsize=(6.5, 5.4))
    ax.barh([label(v) for v in s.index], s.values, color=NEUTRO, height=0.62)
    ax.barh(label(s.index[-1]), s.values[-1], color=NARANJA, height=0.62)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color=PISTA, lw=.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Impacto medio en puntos porcentuales")
    ax.set_title("Importancia global, media del valor SHAP absoluto")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


with tab3:
    meta = pred.meta
    cv, test = card.get("cv", {}), card.get("test", {})
    op_test = ctx.get("test", {}).get("punto_operacion", {})
    op_oof = meta.get("punto_operacion_oof", {})

    st.markdown(f"""
**Pregunta:** ¿qué estudiantes tienen alto riesgo de abandonar la carrera, usando solo lo que se sabe al
{card['momento_prediccion']}?

**Datos:** UCI «Predict students' dropout and academic success» (CC BY 4.0): estudiantes de un politécnico de
Portugal (2008-2019). Positivo = Dropout; Enrolled y Graduate = negativo. Modelo entrenado con
{miles(card['n_train'])} alumnos (deserción {pct(meta.get('prevalencia_train'))}).
""")

    st.markdown("#### Desempeño")
    stats = [dato_lateral("PR-AUC, validación 5x5", f"{cv.get('pr_auc_media', float('nan')):.3f}",
                          f"± {cv.get('pr_auc_sd', float('nan')):.3f} · CV repetida en entrenamiento")]
    if test.get("pr_auc"):
        lo, hi = test["pr_auc"][1], test["pr_auc"][2]
        stats.append(dato_lateral("PR-AUC, test", f"{test['pr_auc'][0]:.3f}",
                                  f"IC 95 % {lo:.3f}–{hi:.3f} · evaluado una sola vez"))
    stats += [dato_lateral("Recall en test", pct(test.get("recall"), 1), "desertores que reciben alerta"),
              dato_lateral("Precisión en test", pct(test.get("precision"), 1), "alertas que eran desertores"),
              dato_lateral("Umbral de alerta", f"{pred.threshold:.3f}",
                           meta.get("politica_umbral", "").replace(">=", "≥"))]
    for col, html in zip(st.columns(len(stats)), stats):
        col.markdown(html, unsafe_allow_html=True)
    st.write("")

    if op_test:
        n_test = ctx["test"]["n"]
        st.markdown(
            f"En el test ({n_test} alumnos que el modelo nunca vio) el umbral produjo **{op_test['TP']} alertas "
            f"correctas**, **{op_test['FP']} falsas alertas** y **{op_test['FN']} desertores sin alerta** "
            f"({op_test['TN']} alumnos sin alerta que efectivamente no desertaron): unas "
            f"{op_test['alertas_por_100_alumnos']:.0f} alertas por cada 100 alumnos.")
    st.markdown(f"<div class='leyenda'><span>{punto('Alto')}Alto: 50 % o más</span>"
                f"<span>{punto('Medio')}Medio: entre el umbral ({pred.threshold:.2f}) y 50 %</span>"
                f"<span>{punto('Bajo')}Bajo: bajo el umbral</span></div>", unsafe_allow_html=True)

    st.markdown("#### Cómo leer el modelo")
    g1, g2 = st.columns(2, gap="large")
    with g1:
        brier = test.get("brier", [None])[0]
        figura("calibracion.png",
               "**Calibración.** Los puntos siguen la diagonal en validación (OOF) y en test: cuando el modelo "
               "dice 60 %, alrededor de 6 de cada 10 de esos alumnos desertaron. Por eso la probabilidad se puede "
               "leer como riesgo y no solo como un orden"
               + (f" (Brier en test = {brier:.3f})." if brier is not None else "."))
    with g2:
        imp = ctx.get("shap_global")
        if imp:
            grafico_shap_global(imp)
            (v1, x1), (v2, x2) = list(imp.items())[:2]
            st.caption(f"**Importancia global.** «{label(v1)}» es, con diferencia, la variable más influyente: "
                       f"en promedio mueve la probabilidad {x1 * 100:.1f} puntos, {x1 / x2:.1f} veces más que la "
                       f"siguiente («{label(v2)}»). Mide cuánto pesa cada variable en las predicciones, no su "
                       "efecto causal.")
        else:
            st.caption("(Importancia global no disponible: ejecute `python -m src.contexto_app`.)")
    if PERFILES:
        st.write("")
        e1, _ = st.columns([3, 1])
        with e1:
            grafico_errores_perfil()
        peor_fn = max(PERFILES.values(), key=lambda s: s["fnr_oof"] or 0)
        peor_fp = max(PERFILES.values(), key=lambda s: s["fpr_oof"] or 0)
        pie = (f"**Errores por perfil.** En «{peor_fn['nombre']}» el modelo deja sin alerta a "
               f"{pct(peor_fn['fnr_oof'])} de sus desertores: su avance académico no deja ver el riesgo. En "
               f"«{peor_fp['nombre']}» casi no se le escapa ninguno ({pct(peor_fp['fnr_oof'])}), pero alerta a "
               f"{pct(peor_fp['fpr_oof'])} de quienes no desertaron. El riesgo no se distribuye igual entre perfiles.")
        e1.caption(pie)

    st.markdown("#### Limitaciones")
    lim = ["**Asociaciones, no causas:** las contribuciones indican qué empuja la predicción, no por qué deserta "
           "un estudiante.",
           "**Una sola institución portuguesa (2008-2019):** antes de usarse en otra universidad (p. ej. en Perú) "
           "hay que reentrenar y validar con datos locales."]
    if test.get("recall") is not None:
        fn = 1 - test["recall"]
        extra = ""
        if ctx.get("test", {}).get("fn_pct_aprobo_todo_1s") is not None:
            extra = (f"; {pct(ctx['test']['fn_pct_aprobo_todo_1s'])} de ellos había aprobado todas las unidades "
                     "del 1.er semestre")
        lim.append(f"**No detecta a todos:** en el test, {pct(fn)} de los desertores no recibió alerta "
                   f"(≈ 1 de cada {round(1 / fn)}){extra}.")
    if test.get("precision") is not None:
        lim.append(f"**Falsas alertas:** {pct(1 - test['precision'])} de las alertas del test fueron alumnos que no "
                   "desertaron; la alerta es para priorizar una conversación, no para etiquetar al estudiante.")
    lim.append("**Variables macroeconómicas** (desempleo, inflación, PIB) solo distinguen la cohorte de ingreso.")
    st.markdown("\n".join(f"- {x}" for x in lim))

    st.markdown("#### Arquitectura")
    st.code("Usuario → App Streamlit / API FastAPI → validación\n"
            "  → Pipeline (FirstSemesterFeatures → ColumnTransformer) → Modelo\n"
            "  → probabilidad + umbral → alerta, perfil y explicación SHAP", language=None)
    with st.expander("Ficha técnica"):
        st.json({"modelo": card["modelo"], "version": card["version"],
                 "fecha_entrenamiento": card["fecha_entrenamiento"], "n_train": card["n_train"],
                 "umbral": pred.threshold, "politica_umbral": meta.get("politica_umbral"),
                 "seleccion": meta.get("seleccion"), "hiperparametros": meta.get("hiperparametros"),
                 "punto_operacion_oof": op_oof})
