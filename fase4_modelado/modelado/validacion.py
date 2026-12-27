"""Partición por año (DF4-7): se entrena siempre con años anteriores al que se valida; 2023 elige y recalibra; 2024 no se toca."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Reglas


def pliegues(df: pd.DataFrame, reglas: Reglas, anios_entrenamiento: list[int] | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Dos pliegues hacia adelante (2019–2020 → 2021 y 2019–2021 → 2022). Verifica que no haya fuga temporal."""
    v = reglas.particion
    permitidos = anios_entrenamiento or v["anios_entrenamiento"]
    definicion = [(v["pliegue1_entrenamiento"], v["pliegue1_validacion"]), (v["pliegue2_entrenamiento"], v["pliegue2_validacion"])]
    anio = df["ANIO_EGRESO"].to_numpy()
    salida = []
    for ent, val in definicion:
        comprobar_pliegue(ent, val, v["anios_entrenamiento"])
        ent = [a for a in ent if a in permitidos]
        salida.append((np.isin(anio, ent), anio == val))
    return salida


def comprobar_pliegue(entrenamiento: list[int], validacion: int, anios_permitidos: list[int]) -> None:
    if max(entrenamiento) >= validacion:
        raise ValueError("fuga temporal: se entrena con un año igual o posterior al de validación")
    if validacion not in anios_permitidos or not set(entrenamiento) <= set(anios_permitidos):
        raise ValueError("un pliegue usa un año fuera de 2019–2022 (2023 se reserva para elegir y recalibrar y 2024 está sellado)")


def mascaras_finales(df: pd.DataFrame, reglas: Reglas, anios_entrenamiento: list[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    v = reglas.particion
    anio = df["ANIO_EGRESO"].to_numpy()
    ent = anios_entrenamiento or v["anios_entrenamiento"]
    return np.isin(anio, ent), anio == v["anio_calibracion"]
