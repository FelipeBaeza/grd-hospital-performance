"""Carga del Oro de la Fase 3 v1.0 con las garantías de la Fase 4 v1.1: lista blanca de 34 predictores y ningún dato de 2024.

- Modelo principal: los 34 predictores (los 39 de la Fase 1 v1.1 menos las cinco comorbilidades dudosas de Elixhauser).
- Mortalidad principal excluye los egresos a hospitalización domiciliaria (ES_HOSP_DOMICILIARIA == 1), con opción de mantenerlos para sensibilidad.
- Estadía principal ya los excluye desde la Fase 3 (EX07b); se incluye una función para agregarlos en sensibilidad (tope 53 días).
- Las columnas de sensibilidad (``matriz_sensibilidad.parquet`` de la Fase 3) se agregan solo cuando una variante las pide.
- La matriz nunca trae filas de 2024 ni SPLIT distintos de entrenamiento (2019–2022) y calibracion (2023).
"""
from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from .config import RUTA_DICCIONARIO, sha256_archivo

CATEGORICAS = ["SEXO", "TIPO_INGRESO", "TIPO_PROCEDENCIA", "PROCEDENCIA_AGR", "CIE10_3C", "GRUPO_CLINICO"]
NUMERICAS = ["EDAD_ANIOS"]
SOSPECHOSAS = ["ELIX_04", "ELIX_22", "ELIX_24", "ELIX_25", "ELIX_26"]
ELIX_FASE1 = [f"ELIX_{i:02d}" for i in range(1, 32)]
ELIX = [c for c in ELIX_FASE1 if c not in SOSPECHOSAS]               # 26
ELIX10_FASE1 = [f"ELIX10_{i:02d}" for i in range(1, 32)]
ELIX10 = [f"ELIX10_{c.split('_')[1]}" for c in ELIX]                 # 26
BINARIAS_FASE1 = ["ES_FIN_SEMANA"] + ELIX_FASE1                      # 32
BINARIAS = ["ES_FIN_SEMANA"] + ELIX                                  # 27
PREDICTORES_FASE1 = CATEGORICAS + NUMERICAS + BINARIAS_FASE1         # 39
PREDICTORES = [c for c in PREDICTORES_FASE1 if c not in SOSPECHOSAS]  # 34, mismo orden que PREDICTORES_FASE1
CONDICIONALES = ["TIPO_INGRESO", "TIPO_PROCEDENCIA", "PROCEDENCIA_AGR"]
CLAVES = ["ID_EPISODIO", "ANIO_EGRESO", "SPLIT", "COD_HOSPITAL"]
SOLO_SENSIBILIDAD = ["NIVEL_CUIDADO_INGRESO", "DX4", "CODIGO_DESENLACE", "ES_CODIGO_DESENLACE", "U07_PRINCIPAL", "U07_CUALQUIER",
                     "ES_TRASLADO_ENTRANTE", *ELIX10_FASE1]
PROHIBIDAS = ["COD_HOSPITAL", "ANIO_EGRESO", "SPLIT", "ID_EPISODIO", "MORTALIDAD_BINARIA", "ESTANCIA_DIAS", "ESTANCIA_DIAS_TOPE",
              "N_COMORB_ELIX", "PUNTAJE_VAN_WALRAVEN", "N_DX_SECUNDARIOS", "N_DX_SEC_10", "EN_COHORTE_D", "EN_COHORTE_E", "EN_COHORTE_D_B",
              "ES_HOSP_DOMICILIARIA"]
SPLITS_PERMITIDOS = {"entrenamiento", "calibracion"}
OBJETIVO = {"mortalidad": "MORTALIDAD_BINARIA", "estadia": "ESTANCIA_DIAS_TOPE"}
ANIOS_ESTADIA = (2019, 2020, 2021, 2022, 2023)
TOPE_ESTADIA = 53.0


class DatoProhibido(PermissionError):
    """Se intentó usar una columna prohibida o un dato de 2024."""


def predictores_del_diccionario(ruta: Path | str = RUTA_DICCIONARIO) -> list[str]:
    d = pl.read_csv(ruta)
    ok = d.filter(pl.col("estado").str.starts_with("permitida") | (pl.col("estado") == "condicional"))
    return ok["columna"].to_list()


def descripciones_diccionario(ruta: Path | str = RUTA_DICCIONARIO) -> dict[str, str]:
    """Descripción clínica de cada variable desde el diccionario de la Fase 3."""
    d = pl.read_csv(ruta)
    return dict(zip(d["columna"].to_list(), d["descripcion"].to_list()))


def columnas_de_sensibilidad(ruta: Path | str = RUTA_DICCIONARIO) -> list[str]:
    d = pl.read_csv(ruta)
    return d.filter(pl.col("estado") == "solo sensibilidad")["columna"].to_list()


def verificar_lista_blanca(columnas: list[str], sensibilidad: bool = False) -> None:
    """Falla si una columna pedida a un modelo no es predictor permitido en la Fase 4 v1.1.
    Sin ``sensibilidad`` se admiten solo los 34 predictores principales (sin las 5 comorbilidades sospechosas).
    Con ``sensibilidad`` se admiten además las 5 sospechosas (variante ``con_sospechosas``) y las marcadas «solo sensibilidad»."""
    dicc = set(predictores_del_diccionario())
    permitidas = (dicc | set(columnas_de_sensibilidad())) if sensibilidad else (dicc - set(SOSPECHOSAS))
    fuera = [c for c in columnas if c not in permitidas]
    if fuera:
        raise DatoProhibido(f"columnas fuera de la lista blanca: {fuera}")


def verificar_sin_2024(df: pd.DataFrame, tope: int = 2023) -> None:
    if len(df) and (df["ANIO_EGRESO"].max() > tope or not set(df["SPLIT"].unique()) <= SPLITS_PERMITIDOS):
        raise DatoProhibido("la matriz contiene filas de 2024 o de un conjunto no permitido")


def huellas_entrada(capas: Path | str) -> dict[str, str]:
    capas = Path(capas)
    nombres = ["matriz_mortalidad", "matriz_estadia", "desenlace_mortalidad", "desenlace_estadia", "desenlace_mortalidad_opcion_b", "matriz_sensibilidad"]
    return {n: sha256_archivo(capas / "oro" / f"{n}.parquet") for n in nombres if (capas / "oro" / f"{n}.parquet").exists()}


def _a_pandas(df: pl.DataFrame) -> pd.DataFrame:
    out = df.to_pandas()
    for c in CATEGORICAS:
        if c in out.columns:
            out[c] = out[c].astype("category")
    return out


def _muestra(x: pl.DataFrame) -> pl.DataFrame:
    muestra = os.environ.get("FASE4_MUESTRA")                       # solo para pruebas rápidas de código; G7 falla si está definida en la corrida oficial
    if muestra:
        x = x.sample(fraction=float(muestra), seed=1, shuffle=False).sort("ID_EPISODIO")
    return x


def concatenar_uniendo_categorias(df_a: pd.DataFrame, df_b: pd.DataFrame, cols_cat: list[str] | None = None) -> pd.DataFrame:
    """Concatena dos DataFrames uniendo explícitamente las categorías de las columnas categóricas."""
    cols = list(df_a.columns)
    cols_cat = list(CATEGORICAS) if cols_cat is None else list(cols_cat)
    out = pd.concat([df_a[cols], df_b[cols]], ignore_index=True)
    for c in cols_cat:
        if c in cols:
            sa = df_a[c].astype("category") if not isinstance(df_a[c].dtype, pd.CategoricalDtype) else df_a[c]
            sb = df_b[c].astype("category") if not isinstance(df_b[c].dtype, pd.CategoricalDtype) else df_b[c]
            out[c] = pd.api.types.union_categoricals([sa, sb])
    return out


def cargar_matriz(capas: Path | str, tarea: str, extra: list[str] | None = None, incluir_hd: bool = False) -> pd.DataFrame:
    """Matriz de una tarea ('mortalidad' o 'estadia') con la columna objetivo 'y'.
    En mortalidad, si ``incluir_hd=False`` (por defecto en v1.1), excluye ES_HOSP_DOMICILIARIA == 1 usando la marca del desenlace.
    ``extra``: columnas del archivo de sensibilidades o del desenlace que pide una variante; se unen por ID_EPISODIO."""
    capas = Path(capas)
    extra_pedidas = list(extra or [])
    x = _muestra(pl.read_parquet(capas / "oro" / f"matriz_{tarea}.parquet"))
    d = pl.read_parquet(capas / "oro" / f"desenlace_{tarea}.parquet")
    obj = OBJETIVO[tarea]
    filtrar_hd = (tarea == "mortalidad") and (not incluir_hd) and ("ES_HOSP_DOMICILIARIA" in d.columns)
    quitar_hd = filtrar_hd and ("ES_HOSP_DOMICILIARIA" not in extra_pedidas)
    cols_d = ["ID_EPISODIO", obj]
    for c in extra_pedidas:
        if c in d.columns and c not in cols_d:
            cols_d.append(c)
    if filtrar_hd and "ES_HOSP_DOMICILIARIA" not in cols_d:
        cols_d.append("ES_HOSP_DOMICILIARIA")
    df = x.join(d.select(cols_d), on="ID_EPISODIO", how="inner")
    if df.height != x.height:
        raise ValueError("el desenlace no cubre todos los egresos de la matriz")
    if filtrar_hd:
        df = df.filter(pl.col("ES_HOSP_DOMICILIARIA").fill_null(0).cast(pl.Int8) != 1)
    if quitar_hd:
        df = df.drop("ES_HOSP_DOMICILIARIA")
    df = _agregar_sensibilidad(capas, df, [c for c in extra_pedidas if c not in cols_d])
    out = _a_pandas(df.rename({obj: "y"}))
    verificar_sin_2024(out)
    verificar_lista_blanca(PREDICTORES)
    return out


def cargar_matriz_estadia_con_hd(
    capas: Path | str,
    extra: list[str] | None = None,
    tope: float = TOPE_ESTADIA,
) -> pd.DataFrame:
    """Estadía con hospitalización domiciliaria (sensibilidad): añade a la base de estadía los egresos con
    ES_HOSP_DOMICILIARIA == 1 de mortalidad que tienen ESTANCIA_DIAS >= 1 en plata/desenlace_{2019..2023}.parquet,
    recortando la estadía al tope de 53 días y uniendo las categorías al concatenar."""
    capas = Path(capas)
    extra_pedidas = list(extra or [])
    pedir_marca_hd = "ES_HOSP_DOMICILIARIA" in extra_pedidas
    extra_sin_hd = [c for c in extra_pedidas if c != "ES_HOSP_DOMICILIARIA"]

    # Cargar filas HD desde mortalidad y liberar la matriz completa antes de cargar estadía
    df_mort = cargar_matriz(capas, "mortalidad", extra=[*extra_sin_hd, "ES_HOSP_DOMICILIARIA"], incluir_hd=True)
    mask_hd = (df_mort["ES_HOSP_DOMICILIARIA"].fillna(0).astype(int) == 1).to_numpy()
    df_hd = df_mort.iloc[np.flatnonzero(mask_hd)].copy().reset_index(drop=True)
    del df_mort
    gc.collect()

    rutas_des = [capas / "plata" / f"desenlace_{a}.parquet" for a in ANIOS_ESTADIA if (capas / "plata" / f"desenlace_{a}.parquet").exists()]
    if not rutas_des:
        raise FileNotFoundError(f"No se encontraron archivos desenlace_{{2019..2023}}.parquet en {capas / 'plata'}")
    des_est = pl.concat([pl.read_parquet(r, columns=["ID_EPISODIO", "ESTANCIA_DIAS"]) for r in rutas_des]).to_pandas()
    if des_est["ID_EPISODIO"].duplicated().any():
        raise ValueError("ID_EPISODIO repetido en plata/desenlace_{2019..2023}.parquet")
    df_hd = df_hd.merge(des_est, on="ID_EPISODIO", how="left")
    del des_est
    gc.collect()

    df_hd = df_hd[df_hd["ESTANCIA_DIAS"].notna() & (df_hd["ESTANCIA_DIAS"] >= 1)].copy().reset_index(drop=True)
    df_hd["y"] = np.minimum(df_hd["ESTANCIA_DIAS"].to_numpy(dtype=np.float64), float(tope))
    df_hd = df_hd.drop(columns=["ESTANCIA_DIAS"])
    if pedir_marca_hd:
        df_hd["ES_HOSP_DOMICILIARIA"] = np.int8(1)
    else:
        df_hd = df_hd.drop(columns=["ES_HOSP_DOMICILIARIA"])

    df_est = cargar_matriz(capas, "estadia", extra=extra_sin_hd)
    df_est["y"] = df_est["y"].astype(np.float64)
    if pedir_marca_hd:
        df_est["ES_HOSP_DOMICILIARIA"] = np.int8(0)

    if df_est["ID_EPISODIO"].duplicated().any() or df_hd["ID_EPISODIO"].duplicated().any():
        raise ValueError("ID_EPISODIO duplicado dentro de la base de estadía o de las filas HD")
    repetidos = set(df_est["ID_EPISODIO"].tolist()) & set(df_hd["ID_EPISODIO"].tolist())
    if repetidos:
        raise ValueError(f"hay {len(repetidos)} ID_EPISODIO repetidos entre estadía y hospitalización domiciliaria")

    out = concatenar_uniendo_categorias(df_est, df_hd, CATEGORICAS)
    del df_est, df_hd
    gc.collect()
    verificar_sin_2024(out)
    return out


def _agregar_sensibilidad(capas: Path, df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    if not cols:
        return df
    s = pl.read_parquet(capas / "oro" / "matriz_sensibilidad.parquet", columns=["ID_EPISODIO", *cols])
    out = df.join(s, on="ID_EPISODIO", how="left", maintain_order="left")
    if out.height != df.height:
        raise ValueError("el archivo de sensibilidades tiene egresos repetidos")
    return out


def cargar_matriz_opcion_b(capas: Path | str, anios: list[int], incluir_hd: bool = False) -> pd.DataFrame:
    """Cohorte de mortalidad de la opción B de D14 (sensibilidad S6): los predictores de cada año con EN_COHORTE_D_B y el desenlace del hospital
    que recibe al trasladado (``desenlace_mortalidad_opcion_b.parquet``). Si ``incluir_hd=False``, excluye ES_HOSP_DOMICILIARIA == 1
    uniendo la marca desde ``desenlace_mortalidad.parquet`` por ID_EPISODIO (nulo = 0)."""
    capas = Path(capas)
    p = pl.concat([pl.read_parquet(capas / "oro" / f"oro_predictores_{a}.parquet").filter(pl.col("EN_COHORTE_D_B").fill_null(False)) for a in anios])
    p = _muestra(p.select(*CLAVES, *PREDICTORES_FASE1))
    y = pl.read_parquet(capas / "oro" / "desenlace_mortalidad_opcion_b.parquet")
    df = p.join(y, on="ID_EPISODIO", how="inner").rename({"MORTALIDAD_BINARIA": "y"})
    if not incluir_hd:
        ruta_dm = capas / "oro" / "desenlace_mortalidad.parquet"
        if ruta_dm.exists():
            dm = pl.read_parquet(ruta_dm)
            if "ES_HOSP_DOMICILIARIA" in dm.columns:
                df = (
                    df.join(dm.select(["ID_EPISODIO", "ES_HOSP_DOMICILIARIA"]), on="ID_EPISODIO", how="left", maintain_order="left")
                    .filter(pl.col("ES_HOSP_DOMICILIARIA").fill_null(0).cast(pl.Int8) != 1)
                    .drop("ES_HOSP_DOMICILIARIA")
                )
    out = _a_pandas(df)
    verificar_sin_2024(out)
    return out


def X(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Columnas que ve un modelo. Por defecto, los 34 predictores; una variante puede pedir otras de la lista blanca o de sensibilidad."""
    cols = list(cols) if cols is not None else list(PREDICTORES)
    verificar_lista_blanca(cols, sensibilidad=cols != PREDICTORES)
    return df[cols]


def submuestra(n: int, fraccion: float, semilla: int) -> np.ndarray:
    """Máscara determinista de submuestreo (mismo resultado con la misma semilla y el mismo orden de filas)."""
    if fraccion >= 1:
        return np.ones(n, dtype=bool)
    return np.random.default_rng(semilla).random(n) < fraccion


def grupos_de_pares(capas: Path | str) -> pd.DataFrame:
    """Grupo de pares de cada hospital desde la tabla hospital-año de la Fase 3 v1.0 (uso interno)."""
    h = pl.read_parquet(Path(capas) / "oro" / "hospital_anio.parquet", columns=["cod_hospital", "grupo_pares"]).unique("cod_hospital")
    return h.rename({"cod_hospital": "COD_HOSPITAL"}).to_pandas()


def fechas_ingreso(capas: Path | str, ids: np.ndarray, anio: int) -> np.ndarray:
    """Fecha de ingreso de cada egreso (para los bloques de tiempo de la recalibración fuera de muestra)."""
    f = pl.read_parquet(Path(capas) / "plata" / f"plata_{anio}.parquet", columns=["ID_EPISODIO", "FECHA_INGRESO"])
    return pl.DataFrame({"ID_EPISODIO": ids}).join(f, on="ID_EPISODIO", how="left", maintain_order="left")["FECHA_INGRESO"].to_numpy()
