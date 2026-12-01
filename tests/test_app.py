"""Test de humo de la app Streamlit (J10): abre la app, evalúa un estudiante y un lote CSV."""
import pytest

from app.reglas import validar_rendimiento
from src import config as C

APP = str(C.ROOT / "app" / "streamlit_app.py")
pytestmark = pytest.mark.skipif(not (C.MODELS_DIR / "MODELO_FINAL.json").exists(),
                                reason="Ejecute primero python -m src.run_tf1")


def _boton(at, texto):
    return next(b for b in at.button if b.label == texto)


@pytest.fixture()
def at():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(APP, default_timeout=180)
    app.run()
    assert not app.exception, app.exception
    return app


def _html(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_formulario_individual(at):
    _boton(at, "Calcular riesgo").click().run()
    assert not at.exception, at.exception
    html = _html(at)
    assert "Probabilidad de deserción" in html
    assert "class='cifra'" in html and " %</span>" in html
    assert "Perfil más cercano:" in html


def test_formulario_rechaza_alumno_imposible(at):
    inscritas = next(n for n in at.number_input if n.label == "Unidades inscritas")
    aprobadas = next(n for n in at.number_input if n.label == "Unidades aprobadas")
    inscritas.set_value(3)
    aprobadas.set_value(5)
    _boton(at, "Calcular riesgo").click().run()
    html = _html(at)
    assert "Revise los datos del 1.er semestre" in html and "no pueden superar" in html
    assert "class='alumno'" not in html          # la ficha queda vacía: no se calcula riesgo
    assert "Complete los datos del estudiante" in html


def test_lote_csv_de_ejemplo(at):
    _boton(at, "Usar el CSV de ejemplo").click().run()
    assert not at.exception, at.exception
    tabla = at.dataframe[0].value
    assert len(tabla) == 25
    assert tabla["Probabilidad"].is_monotonic_decreasing
    # Ningún nombre de columna en inglés en la tabla principal (J1)
    assert not any("Curricular" in c or "Tuition" in c for c in tabla.columns)


def test_opciones_cubren_todas_las_categorias_de_train(at):
    """Las opciones salen de train, no del fondo SHAP de 200 alumnos (que tenía 1 sola nacionalidad)."""
    nac = next(s for s in at.selectbox if s.label == "Nacionalidad")
    assert len(nac.options) > 10 and "Brasileña" in nac.options
    padre = next(s for s in at.selectbox if s.label == "Nivel educativo del padre")
    assert "Maestría" in padre.options
    # "Internacional" se deriva de la nacionalidad: ya no es un campo aparte
    assert not any(s.label == "Internacional" for s in at.selectbox)


def test_reglas_formulario():
    assert validar_rendimiento(6, 8, 6, 13.5, 0) == []
    assert validar_rendimiento(6, 8, 0, 0.0, 0) == []
    assert len(validar_rendimiento(3, 2, 5, 25.0, 4)) == 4
    assert "entre 10 y 20" in validar_rendimiento(6, 8, 6, 8.0, 0)[0]
