"""Etiquetas en español SOLO para mostrar en la app.

Nunca se usan para renombrar las columnas de entrada: el modelo recibe siempre los nombres originales
del dataset UCI. Los nombres de las categorías se tradujeron del diccionario de variables de la página
del dataset (UCI ML Repository, id 697, sección *Variables*).
"""
from __future__ import annotations

import math

P1 = "Curricular units 1st sem "

LABELS_ES = {
    "Marital status": "Estado civil",
    "Application mode": "Modalidad de postulación",
    "Application order": "Orden de preferencia de la carrera",
    "Course": "Carrera",
    "Daytime/evening attendance": "Turno",
    "Previous qualification": "Estudios previos",
    "Previous qualification (grade)": "Nota de estudios previos",
    "Nacionality": "Nacionalidad",
    "Mother's qualification": "Nivel educativo de la madre",
    "Father's qualification": "Nivel educativo del padre",
    "Mother's occupation": "Ocupación de la madre",
    "Father's occupation": "Ocupación del padre",
    "Admission grade": "Nota de admisión",
    "Displaced": "Desplazado (vive fuera de su ciudad)",
    "Educational special needs": "Necesidades educativas especiales",
    "Debtor": "Deudor",
    "Tuition fees up to date": "Pensión al día",
    "Gender": "Sexo",
    "Scholarship holder": "Becado",
    "Age at enrollment": "Edad al ingreso",
    "International": "Estudiante internacional",
    P1 + "(credited)": "Unidades convalidadas (1.er sem.)",
    P1 + "(enrolled)": "Unidades inscritas (1.er sem.)",
    P1 + "(evaluations)": "Evaluaciones rendidas (1.er sem.)",
    P1 + "(approved)": "Unidades aprobadas (1.er sem.)",
    P1 + "(grade)": "Promedio de notas (1.er sem.)",
    P1 + "(without evaluations)": "Unidades sin evaluación (1.er sem.)",
    "Unemployment rate": "Tasa de desempleo (%)",
    "Inflation rate": "Tasa de inflación (%)",
    "GDP": "Variación del PIB (%)",
}

COURSE_ES = {
    33: "Tecnologías de producción de biocombustibles", 171: "Animación y diseño multimedia",
    8014: "Servicio social (nocturno)", 9003: "Agronomía", 9070: "Diseño de comunicación",
    9085: "Enfermería veterinaria", 9119: "Ingeniería informática", 9130: "Equinocultura",
    9147: "Administración", 9238: "Servicio social", 9254: "Turismo", 9500: "Enfermería",
    9556: "Higiene oral", 9670: "Gestión de publicidad y marketing",
    9773: "Periodismo y comunicación", 9853: "Educación básica", 9991: "Administración (nocturno)",
}

MARITAL_ES = {1: "Soltero/a", 2: "Casado/a", 3: "Viudo/a", 4: "Divorciado/a", 5: "Unión de hecho",
              6: "Separado/a legalmente"}

APPLICATION_MODE_ES = {
    1: "1.ª fase — contingente general", 2: "Ordenanza n.º 612/93",
    5: "1.ª fase — contingente especial (Azores)", 7: "Titulado de otra carrera superior",
    10: "Ordenanza n.º 854-B/99", 15: "Estudiante internacional (licenciatura)",
    16: "1.ª fase — contingente especial (Madeira)", 17: "2.ª fase — contingente general",
    18: "3.ª fase — contingente general", 26: "Ordenanza n.º 533-A/99, b2 (plan distinto)",
    27: "Ordenanza n.º 533-A/99, b3 (otra institución)", 39: "Mayores de 23 años", 42: "Traslado",
    43: "Cambio de carrera", 44: "Diploma de especialización tecnológica",
    51: "Cambio de institución/carrera", 53: "Diploma de ciclo corto",
    57: "Cambio de institución/carrera (internacional)",
}

PREVIOUS_QUAL_ES = {
    1: "Educación secundaria", 2: "Superior — bachiller", 3: "Superior — licenciatura",
    4: "Superior — maestría", 5: "Superior — doctorado", 6: "Estudios superiores incompletos",
    9: "12.º año — no completado", 10: "11.º año — no completado", 12: "Otro — 11.º año",
    14: "10.º año", 15: "10.º año — no completado",
    19: "Educación básica, 3.er ciclo (9.º-11.º año)", 38: "Educación básica, 2.º ciclo (6.º-8.º año)",
    39: "Curso de especialización tecnológica", 40: "Superior — licenciatura (1.er ciclo)",
    42: "Curso técnico superior profesional", 43: "Superior — maestría (2.º ciclo)",
}

PARENT_QUAL_ES = {
    1: "Secundaria (12.º año) o equivalente", 2: "Bachiller", 3: "Licenciatura", 4: "Maestría",
    5: "Doctorado", 6: "Estudios superiores incompletos", 9: "12.º año — no completado",
    10: "11.º año — no completado", 11: "7.º año (plan antiguo)", 12: "Otro — 11.º año",
    13: "2.º año de curso complementario de secundaria", 14: "10.º año",
    18: "Curso general de comercio", 19: "Educación básica, 3.er ciclo (9.º-11.º año)",
    20: "Curso complementario de secundaria", 22: "Curso técnico-profesional",
    25: "Curso complementario de secundaria — no concluido", 26: "7.º año de escolaridad",
    27: "2.º ciclo del curso general de secundaria", 29: "9.º año — no completado", 30: "8.º año",
    31: "Curso general de administración y comercio",
    33: "Curso complementario de contabilidad y administración", 34: "Desconocido",
    35: "No sabe leer ni escribir", 36: "Sabe leer sin haber completado 4.º año",
    37: "Educación básica, 1.er ciclo (4.º-5.º año)", 38: "Educación básica, 2.º ciclo (6.º-8.º año)",
    39: "Curso de especialización tecnológica", 40: "Superior — licenciatura (1.er ciclo)",
    41: "Curso de estudios superiores especializados", 42: "Curso técnico superior profesional",
    43: "Superior — maestría (2.º ciclo)", 44: "Superior — doctorado (3.er ciclo)",
}

OCCUPATION_ES = {
    0: "Estudiante", 1: "Directivos y cargos legislativos/ejecutivos",
    2: "Especialistas en actividades intelectuales y científicas",
    3: "Técnicos y profesionales de nivel intermedio", 4: "Personal administrativo",
    5: "Servicios personales, seguridad y ventas",
    6: "Agricultores y trabajadores calificados (agro, pesca, forestal)",
    7: "Trabajadores calificados de industria, construcción y oficios",
    8: "Operadores de máquinas y ensambladores", 9: "Trabajadores no calificados",
    10: "Fuerzas Armadas", 90: "Otra situación", 99: "Sin información",
    101: "Oficiales de las Fuerzas Armadas", 102: "Sargentos de las Fuerzas Armadas",
    103: "Otro personal de las Fuerzas Armadas",
    112: "Directores de servicios administrativos y comerciales",
    114: "Directores de hotelería, restauración y comercio",
    121: "Especialistas en ciencias físicas, matemáticas e ingeniería", 122: "Profesionales de la salud",
    123: "Docentes", 124: "Especialistas en finanzas, contabilidad y administración",
    125: "Especialistas en tecnologías de la información",
    131: "Técnicos intermedios en ciencias e ingeniería", 132: "Técnicos intermedios en salud",
    134: "Técnicos intermedios en servicios jurídicos, sociales, deportivos y culturales",
    135: "Técnicos en tecnologías de la información",
    141: "Oficinistas, secretarios y operadores de datos",
    143: "Operadores de contabilidad, estadística y servicios financieros",
    144: "Otro personal de apoyo administrativo", 151: "Trabajadores de servicios personales",
    152: "Vendedores", 153: "Trabajadores de cuidados personales",
    154: "Personal de protección y seguridad",
    161: "Agricultores y trabajadores agropecuarios calificados",
    163: "Agricultores, ganaderos y pescadores de subsistencia",
    171: "Trabajadores calificados de la construcción (excepto electricistas)",
    172: "Trabajadores calificados de metalurgia", 174: "Trabajadores calificados de electricidad y electrónica",
    175: "Trabajadores de alimentos, madera y confección", 181: "Operadores de instalaciones fijas y máquinas",
    182: "Trabajadores de montaje", 183: "Conductores y operadores de equipos móviles",
    191: "Trabajadores de limpieza", 192: "Peones agrícolas, ganaderos, pesqueros y forestales",
    193: "Peones de minería, construcción, manufactura y transporte",
    194: "Ayudantes de preparación de alimentos", 195: "Vendedores ambulantes (excepto alimentos)",
}

NATIONALITY_ES = {
    1: "Portuguesa", 2: "Alemana", 6: "Española", 11: "Italiana", 13: "Neerlandesa", 14: "Inglesa",
    17: "Lituana", 21: "Angoleña", 22: "Caboverdiana", 24: "Guineana", 25: "Mozambiqueña",
    26: "Santotomense", 32: "Turca", 41: "Brasileña", 62: "Rumana", 100: "Moldava", 101: "Mexicana",
    103: "Ucraniana", 105: "Rusa", 108: "Cubana", 109: "Colombiana",
}

# Categóricas codificadas: variable -> {código: nombre}
CODE_LABELS = {
    "Course": COURSE_ES,
    "Marital status": MARITAL_ES,
    "Application mode": APPLICATION_MODE_ES,
    "Previous qualification": PREVIOUS_QUAL_ES,
    "Nacionality": NATIONALITY_ES,
    "Mother's qualification": PARENT_QUAL_ES,
    "Father's qualification": PARENT_QUAL_ES,
    "Mother's occupation": OCCUPATION_ES,
    "Father's occupation": OCCUPATION_ES,
}

# Binarias: variable -> (texto si 0, texto si 1)
BINARY_LABELS = {
    "Gender": ("Mujer", "Hombre"),
    "Daytime/evening attendance": ("Nocturno", "Diurno"),
    "Displaced": ("No", "Sí"),
    "Educational special needs": ("No", "Sí"),
    "Debtor": ("No", "Sí"),
    "Tuition fees up to date": ("No", "Sí"),
    "Scholarship holder": ("No", "Sí"),
    "International": ("No", "Sí"),
}

PERCENT_COLS = {"Unemployment rate", "Inflation rate", "GDP"}


def label(var: str) -> str:
    """Nombre en español de una variable de entrada (o el original si no está en el diccionario)."""
    return LABELS_ES.get(var, var)


def code_name(var: str, code) -> str:
    """Nombre de una categoría codificada; si el código no está documentado, 'código X'."""
    try:
        code = int(code)
    except (TypeError, ValueError):
        return str(code)
    return CODE_LABELS.get(var, {}).get(code, f"código {code}")


def format_value(var: str, x) -> str:
    """Valor legible para un tutor: 'Sí'/'No', nombre de la carrera, notas con 1 decimal, etc."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    if var in BINARY_LABELS:
        return BINARY_LABELS[var][1 if float(x) >= 0.5 else 0]
    if var in CODE_LABELS:
        return code_name(var, x)
    if var == P1 + "(grade)":
        return "0 (sin unidades aprobadas)" if float(x) == 0 else f"{float(x):.1f} / 20"
    if var in ("Admission grade", "Previous qualification (grade)"):
        return f"{float(x):.1f} / 200"
    if var in PERCENT_COLS:
        return f"{float(x):.1f} %"
    return f"{float(x):g}"


def describe(var: str, x) -> str:
    """'Pensión al día: Sí' — etiqueta y valor listos para un gráfico o una tabla."""
    return f"{label(var)}: {format_value(var, x)}"
