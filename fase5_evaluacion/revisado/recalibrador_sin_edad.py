"""Recalibrador de mortalidad SIN los términos de edad (E0). Es el mismo de la Fase 4 v1.1 sin las indicadoras de 18-29 y 30-39 años.

Pedido del profesor guía (23-12-2026): en 2024 se informa el resultado con y sin la corrección para menores de 40 años.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ / "fase4_modelado") not in sys.path:
    sys.path.insert(0, str(RAIZ / "fase4_modelado"))

from modelado.calibracion import CurvaRiesgoEdad  # noqa: E402


class CurvaRiesgo(CurvaRiesgoEdad):
    nombre = "curva_riesgo"

    @staticmethod
    def _indicadoras_joven(edad: np.ndarray) -> np.ndarray:
        return np.empty((len(np.asarray(edad).reshape(-1)), 0), dtype=np.float64)
