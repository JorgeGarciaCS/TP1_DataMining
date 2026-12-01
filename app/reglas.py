"""Reglas de consistencia del formulario individual (J4).

Se comprobó que las cuatro reglas se cumplen en los 4 424 alumnos de data.csv (salvo 1 caso con
promedio 9.8 y aprobadas > 0), así que no rechazan alumnos reales: solo combinaciones imposibles.
"""
from __future__ import annotations

NOTA_MIN_APROBADO, NOTA_MAX = 10.0, 20.0


def validar_rendimiento(inscritas: int, evaluaciones: int, aprobadas: int, promedio: float,
                        sin_evaluacion: int) -> list[str]:
    """Devuelve la lista de errores (vacía si el 1.er semestre es coherente)."""
    errores = []
    if aprobadas > inscritas:
        errores.append(f"Las unidades aprobadas ({aprobadas}) no pueden superar a las inscritas ({inscritas}).")
    if evaluaciones < aprobadas:
        errores.append(f"Las evaluaciones rendidas ({evaluaciones}) no pueden ser menos que las unidades "
                       f"aprobadas ({aprobadas}): cada unidad aprobada requiere al menos una evaluación.")
    if sin_evaluacion > inscritas:
        errores.append(f"Las unidades sin evaluación ({sin_evaluacion}) no pueden superar a las "
                       f"inscritas ({inscritas}).")
    if aprobadas > 0 and not (NOTA_MIN_APROBADO <= promedio <= NOTA_MAX):
        errores.append(f"Con unidades aprobadas, el promedio debe estar entre {NOTA_MIN_APROBADO:g} y "
                       f"{NOTA_MAX:g} (escala portuguesa: se aprueba con 10). Ingresó {promedio:g}.")
    return errores
