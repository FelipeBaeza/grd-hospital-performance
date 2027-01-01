"""Reglas de privacidad del proyecto (criterio DT04 e incidentes I-11 e I-12).

Nada de lo que se publica puede contener un RUT, una fecha completa ni un conteo de 1 a 9 casos. Estas funciones
son puras: reciben texto o filas y devuelven hallazgos. Se usan al cargar la base, en las pruebas sobre cada
respuesta de la API y al exportar.
"""

import re
from collections.abc import Iterable, Mapping
from typing import Any

CELDA_MINIMA = 10
RE_RUT = re.compile(r"\b\d{1,2}\.?\d{3}\.?\d{3}-[\dkK]\b")
RE_FECHA = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{2}-\d{2}-\d{4}|\d{2}/\d{2}/\d{4})\b")
RE_COLUMNA_CONTEO = re.compile(r"^(n|n_.*|.*_n|casos|conteo|egresos)$", re.IGNORECASE)


def contar_patrones(texto: str) -> dict[str, int]:
    return {"rut": len(RE_RUT.findall(texto)), "fechas": len(RE_FECHA.findall(texto))}


def _entero(valor: Any) -> int | None:
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return None
    return int(numero) if numero == int(numero) else None


def celdas_pequenas(filas: Iterable[Mapping[str, Any]], minimo: int = CELDA_MINIMA) -> int:
    """Cuenta valores de 1 a ``minimo``-1 en columnas de conteo."""
    hallazgos = 0
    for fila in filas:
        for columna, valor in fila.items():
            if RE_COLUMNA_CONTEO.match(columna) and (n := _entero(valor)) is not None and 1 <= n < minimo:
                hallazgos += 1
    return hallazgos


def redondear_a_decena(valor: int) -> int:
    return ((valor + 5) // 10) * 10
