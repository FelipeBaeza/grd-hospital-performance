"""Construcción de las cohortes de evaluación de la Fase 5 (enfoque revisado) para un año.

Reutiliza directamente ``marcar_q15``, ``marcar``, ``u07_principal``, ``cascada_anio`` y ``cuadra`` de
``fase3_preparacion/prep/cohortes.py``, la etiqueta de hospitalización domiciliaria ``HD`` de ``prep/oro.py`` y
el tope de estadía de 53 días de ``fase4_modelado/modelado/datos.py``. Nunca escribe ni modifica archivos en
``capas_fase3``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import polars as pl

RAIZ = Path(__file__).resolve().parents[2]
for _sub in ("fase3_preparacion", "fase4_modelado"):
    _ruta = str(RAIZ / _sub)
    if _ruta not in sys.path:
        sys.path.insert(0, _ruta)

from modelado import datos as datos_f4  # noqa: E402
from prep import cohortes as cohortes_f3  # noqa: E402
from prep import oro as oro_f3  # noqa: E402
from prep.config import cargar_umbrales  # noqa: E402

COLUMNAS_DESENLACE = [
    "ID_EPISODIO",
    "ROL",
    "ROL_ESTANCIA",
    "ESTANCIA_DIAS",
    "FECHAALTA",
    "ETIQUETA_TIPOALTA",
]

_COLS_PLATA_BASE = [
    "ID_EPISODIO",
    "MDC",
    "GRD_ESTADO",
    "EDAD_ANIOS",
    "TIPO_ACTIVIDAD",
    "DIAGNOSTICO1",
]
_COLS_PLATA_Q15 = [c for c in cohortes_f3.CLAVE_Q15 if c != "FECHAALTA"]
COLS_PLATA = list(dict.fromkeys([*_COLS_PLATA_BASE, *_COLS_PLATA_Q15, "FECHA_INGRESO"]))


def _validar_alineacion(plata: pl.DataFrame, desenlace: pl.DataFrame) -> None:
    """Exige exactamente las mismas filas y el mismo orden entre Plata y desenlace."""
    if plata.height != desenlace.height:
        raise ValueError(
            f"Plata ({plata.height}) y desenlace ({desenlace.height}) deben tener la misma cantidad de filas"
        )
    if plata.height > 0:
        if plata["ID_EPISODIO"].n_unique() != plata.height:
            raise ValueError("Plata contiene ID_EPISODIO repetidos")
        distintos = int((plata["ID_EPISODIO"] != desenlace["ID_EPISODIO"]).sum())
        if distintos > 0:
            raise ValueError("Plata y desenlace deben tener las mismas filas en el mismo orden")


def construir_cohorte_anio(
    capas: Path | str,
    anio: int,
    desenlace: pl.DataFrame,
    edad_adulto: int | None = None,
    tope_estadia: float = datos_f4.TOPE_ESTADIA,
) -> dict[str, pd.DataFrame | pl.DataFrame]:
    """Aplica las reglas de la Fase 3 y Fase 4 v1.1 para un año y devuelve las matrices de evaluación.

    Entradas:
    - ``capas``: carpeta con ``plata/plata_<anio>.parquet``, ``oro/oro_predictores_<anio>.parquet`` y
      ``oro/sensibilidad_<anio>.parquet`` (solo lectura; nunca se escribe en ``capas``).
    - ``anio``: año a evaluar (2023 en ensayo, 2024 en oficial).
    - ``desenlace``: DataFrame de Polars con las columnas ``COLUMNAS_DESENLACE`` (en 2024 viene de
      ``sellado.leer_desenlace``).

    Devuelve un diccionario con:
    - ``mortalidad``: DataFrame de pandas de la cohorte D sin hospitalización domiciliaria (con ``y``,
      ``FECHA_INGRESO`` y ``NIVEL_CUIDADO_INGRESO``).
    - ``estadia``: DataFrame de pandas de la cohorte E con estadía recortada al tope de 53 días (con ``y``,
      ``FECHA_INGRESO`` y ``NIVEL_CUIDADO_INGRESO``).
    - ``cascada``: DataFrame de Polars con la cascada de exclusiones del año.
    """
    capas = Path(capas)
    faltan_des = [c for c in COLUMNAS_DESENLACE if c not in desenlace.columns]
    if faltan_des:
        raise ValueError(f"al desenlace le faltan columnas requeridas: {faltan_des}")

    if edad_adulto is None:
        u = cargar_umbrales()
        cohortes_f3.comprobar_config(u)
        edad_adulto = int(u["edad_adulto"])

    plata = pl.read_parquet(capas / "plata" / f"plata_{anio}.parquet", columns=COLS_PLATA)
    _validar_alineacion(plata, desenlace)

    clave = plata.select(_COLS_PLATA_Q15).with_columns(desenlace["FECHAALTA"])
    dup_q15 = cohortes_f3.marcar_q15(clave)

    base = (
        plata.select(_COLS_PLATA_BASE)
        .with_columns(
            cohortes_f3.u07_principal(pl.col("DIAGNOSTICO1")).alias("U07_PRINCIPAL"),
            desenlace["ROL"],
            desenlace["ROL_ESTANCIA"],
            desenlace["ESTANCIA_DIAS"],
            dup_q15,
        )
        .drop("DIAGNOSTICO1")
    )
    marcado = cohortes_f3.marcar(base, edad_adulto=edad_adulto)
    casc = cohortes_f3.cascada_anio(marcado, anio)
    if not cohortes_f3.cuadra(casc):
        raise ValueError(f"{anio}: la cascada de exclusiones no cuadra")

    preds = pl.read_parquet(capas / "oro" / f"oro_predictores_{anio}.parquet")
    cols_pred = [*datos_f4.CLAVES, *datos_f4.PREDICTORES]
    faltan_pred = [c for c in cols_pred if c not in preds.columns]
    if faltan_pred:
        raise ValueError(f"oro_predictores_{anio}.parquet no contiene columnas requeridas: {faltan_pred}")
    preds = preds.select(cols_pred)

    # Unir NIVEL_CUIDADO_INGRESO desde oro/sensibilidad_<anio>.parquet
    ruta_sens = capas / "oro" / f"sensibilidad_{anio}.parquet"
    sens = pl.read_parquet(ruta_sens, columns=["ID_EPISODIO", "NIVEL_CUIDADO_INGRESO"])
    n_antes = preds.height
    preds = preds.join(sens, on="ID_EPISODIO", how="left", maintain_order="left")
    if preds.height != n_antes:
        raise ValueError(f"sensibilidad_{anio}.parquet tiene ID_EPISODIO repetidos")

    # Adjuntar marcas de cohorte, desenlace y fecha de ingreso manteniendo el orden de oro_predictores
    info = pl.DataFrame({
        "ID_EPISODIO": plata["ID_EPISODIO"],
        "FECHA_INGRESO": plata["FECHA_INGRESO"],
        "EN_D": marcado["D"],
        "EN_E": marcado["E"],
        "ROL": desenlace["ROL"],
        "ESTANCIA_DIAS": desenlace["ESTANCIA_DIAS"],
        "ETIQUETA_TIPOALTA": desenlace["ETIQUETA_TIPOALTA"],
    })
    unido = preds.join(info, on="ID_EPISODIO", how="inner", maintain_order="left")
    if unido.height != preds.height:
        raise ValueError(f"oro_predictores_{anio}.parquet contiene episodios ausentes en plata_{anio}.parquet")

    es_hd = (pl.col("ETIQUETA_TIPOALTA") == oro_f3.HD).fill_null(False)
    cols_salida = [*cols_pred, "NIVEL_CUIDADO_INGRESO", "FECHA_INGRESO", "y"]

    mort_pl = (
        unido.filter(pl.col("EN_D").fill_null(False) & ~es_hd)
        .with_columns((pl.col("ROL") == "EVENTO").cast(pl.Int8).alias("y"))
        .select(cols_salida)
    )
    est_pl = (
        unido.filter(pl.col("EN_E").fill_null(False))
        .with_columns(
            pl.min_horizontal(
                pl.col("ESTANCIA_DIAS").cast(pl.Float64),
                pl.lit(float(tope_estadia), dtype=pl.Float64),
            ).alias("y")
        )
        .select(cols_salida)
    )

    mort_pd = datos_f4._a_pandas(mort_pl)
    est_pd = datos_f4._a_pandas(est_pl)
    return {"mortalidad": mort_pd, "estadia": est_pd, "cascada": casc}


def verificar_contra_fase4(
    matrices_2023: dict[str, pd.DataFrame],
    capas: Path | str,
    anio: int = 2023,
) -> dict[str, dict]:
    """Comprueba en ensayo que la cohorte construida para 2023 coincide exactamente con ``datos.cargar_matriz``."""
    resumen: dict[str, dict] = {}
    for tarea in ("mortalidad", "estadia"):
        df_nuevo = matrices_2023[tarea]
        df_f4 = datos_f4.cargar_matriz(capas, tarea, incluir_hd=False)
        df_f4 = df_f4[df_f4["ANIO_EGRESO"] == anio].reset_index(drop=True)

        if len(df_nuevo) != len(df_f4):
            raise ValueError(
                f"cohorte {tarea} {anio}: filas={len(df_nuevo)} difiere de Fase 4 ({len(df_f4)})"
            )
        ids_n = set(df_nuevo["ID_EPISODIO"].tolist())
        ids_4 = set(df_f4["ID_EPISODIO"].tolist())
        if ids_n != ids_4:
            raise ValueError(
                f"cohorte {tarea} {anio}: los ID_EPISODIO no coinciden con Fase 4 "
                f"(solo nuevo={len(ids_n - ids_4)}, solo Fase 4={len(ids_4 - ids_n)})"
            )
        m = df_nuevo[["ID_EPISODIO", "y"]].merge(
            df_f4[["ID_EPISODIO", "y"]], on="ID_EPISODIO", suffixes=("_nuevo", "_f4")
        )
        dif_y = float((m["y_nuevo"].to_numpy(float) - m["y_f4"].to_numpy(float)).__abs__().max()) if len(m) else 0.0
        if dif_y > 1e-12:
            raise ValueError(f"cohorte {tarea} {anio}: diferencia máxima en y = {dif_y}")
        resumen[tarea] = {"filas": int(len(df_nuevo)), "dif_max_y": dif_y, "coincide": True}
    return resumen
