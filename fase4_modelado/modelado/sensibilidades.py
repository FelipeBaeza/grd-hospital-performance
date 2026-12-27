"""Sensibilidades del modelo principal de la Fase 4 v1.1 (reglas_fase4.toml 3.0).

Cada variante cambia una sola cosa respecto del modelo principal (algoritmo, inclusión de hospitalización domiciliaria,
columnas, filas, años de entrenamiento o cohorte), se entrena con 2019–2022, se recalibra fuera de muestra en 2023 con el
mismo método que el modelo principal y su O/E por hospital (después del ajuste nacional) se compara con el principal (V2).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .datos import (
    ELIX,
    ELIX10,
    PREDICTORES,
    PREDICTORES_FASE1,
    cargar_matriz,
    cargar_matriz_estadia_con_hd,
    cargar_matriz_opcion_b,
)


@dataclass
class Variante:
    nombre: str
    descripcion: str
    cols: list[str] = field(default_factory=lambda: list(PREDICTORES))
    extra: list[str] = field(default_factory=list)          # columnas a unir desde sensibilidad o desenlace
    filtro: str | None = None                               # columna binaria: se quitan las filas con 1
    anios_entrenamiento: list[int] | None = None
    cohorte_opcion_b: bool = False
    renombrar: dict = field(default_factory=dict)           # columna de sensibilidad -> nombre del predictor que reemplaza
    es_simple: bool = False
    es_lightgbm: bool = False
    con_hd: bool = False


def definir(reglas) -> dict[str, Variante]:
    s = reglas.sensibilidades
    sin = lambda quitar: [c for c in PREDICTORES if c not in quitar]  # noqa: E731
    anios = reglas.particion["anios_entrenamiento"]
    v = [
        Variante("simple", "Versión simple (logistica_simple en mortalidad, poisson_simple en estadía) con 34 predictores", es_simple=True),
        Variante("lightgbm", "LightGBM con 34 predictores e hiperparámetros de la v1.0, con la misma recalibración que el principal", es_lightgbm=True),
        Variante("hospitalizacion_domiciliaria", "Incluye los egresos a hospitalización domiciliaria (mortalidad: los mantiene; estadía: los agrega con tope 53 días)", con_hd=True),
        Variante("con_sospechosas", "Con los 39 predictores de la Fase 1 v1.1 (incluye las 5 comorbilidades sospechosas)", cols=list(PREDICTORES_FASE1)),
        Variante("sin_comorbilidades", "Sin las comorbilidades de Elixhauser (observación 4)", cols=sin(ELIX)),
        Variante("S2_con_nivel_cuidado", "Con el nivel de cuidado al ingreso (fuera del modelo principal por R9/D3)", cols=[*PREDICTORES, "NIVEL_CUIDADO_INGRESO"],
                 extra=["NIVEL_CUIDADO_INGRESO"]),
        Variante("S3_sin_condicionales", "Sin tipo de ingreso ni procedencia (dependen de la organización del hospital)", cols=sin(s["condicionales"])),
        Variante("S4_sin_codigos_desenlace", "Sin los egresos con un código de desenlace como diagnóstico principal (I46, R57, J96, R99, Z51.5)",
                 extra=["ES_CODIGO_DESENLACE"], filtro="ES_CODIGO_DESENLACE"),
        Variante("S5_sin_pandemia", "Entrenado sin 2020 ni 2021", anios_entrenamiento=[a for a in anios if a not in s["anios_pandemia"]]),
        Variante("S6_opcion_b", "Opción B de D14 (sin HD): salientes con el desenlace del hospital que recibe, sin entrantes enlazados", cohorte_opcion_b=True),
        Variante("S11_sin_u07", "Sin los egresos con COVID-19 (U07) en cualquier posición", extra=["U07_CUALQUIER"], filtro="U07_CUALQUIER"),
        Variante("S12_elixhauser_10", "Elixhauser (26 categorías) con las 10 primeras posiciones de diagnóstico secundario (D16)", extra=list(ELIX10),
                 renombrar=dict(zip(ELIX10, ELIX))),
    ]
    pedidas = set(s["variantes"])
    return {x.nombre: x for x in v if x.nombre in pedidas}


def aplica(v: Variante, tarea: str, reglas) -> bool:
    return not (tarea != "mortalidad" and v.nombre in reglas.sensibilidades["solo_mortalidad"])


def preparar(v: Variante, tarea: str, capas, base: pd.DataFrame | None, anios: list[int], incluir_hd_principal: bool = False) -> pd.DataFrame:
    """Matriz de la variante. Las variantes de columnas reutilizan la matriz base; las demás la leen de nuevo con lo que piden."""
    if v.cohorte_opcion_b:
        return cargar_matriz_opcion_b(capas, anios, incluir_hd=incluir_hd_principal)
    if v.con_hd:
        if tarea == "mortalidad":
            return cargar_matriz(capas, "mortalidad", extra=["ES_HOSP_DOMICILIARIA"], incluir_hd=True)
        return cargar_matriz_estadia_con_hd(capas, extra=["ES_HOSP_DOMICILIARIA"])
    df = base
    if v.extra:
        df = cargar_matriz(capas, tarea, extra=v.extra, incluir_hd=incluir_hd_principal)
    if df is None:
        df = cargar_matriz(capas, tarea, incluir_hd=incluir_hd_principal)
    if v.renombrar:
        quitar = [c for c in v.renombrar.values() if c in df.columns]
        df = df.drop(columns=quitar).rename(columns=v.renombrar)
    if v.filtro:
        df = df[~(df[v.filtro].fillna(0).astype(int) == 1)].reset_index(drop=True)
    return df


def mascara_entrenamiento(v: Variante, df: pd.DataFrame, reglas) -> np.ndarray:
    anios = v.anios_entrenamiento or reglas.particion["anios_entrenamiento"]
    return np.isin(df["ANIO_EGRESO"].to_numpy(), anios)
