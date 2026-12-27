"""Datos inventados con la misma forma que las capas de la Fase 3 v1.0, para probar la Fase 4 v1.1 sin tocar datos reales."""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from modelado.datos import BINARIAS_FASE1, CATEGORICAS, ELIX10_FASE1, ELIX_FASE1, PREDICTORES_FASE1

ANIOS = (2019, 2020, 2021, 2022, 2023)


def hacer_df(n: int = 4000, semilla: int = 0, anios=ANIOS, tarea: str = "mortalidad", n_hosp: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    hosp = [str(101 + i) for i in range(n_hosp)]
    df = pd.DataFrame({
        "ID_EPISODIO": [f"{semilla}-{i}" for i in range(n)],
        "ANIO_EGRESO": rng.choice(anios, n).astype("int32"),
        "COD_HOSPITAL": rng.choice(hosp, n),
        "EDAD_ANIOS": rng.integers(18, 95, n).astype("int32"),
        "SEXO": rng.choice(["MUJER", "HOMBRE"], n),
        "TIPO_INGRESO": rng.choice(["URGENCIA", "PROGRAMADO"], n),
        "TIPO_PROCEDENCIA": rng.choice(["A", "B", "C"], n),
        "PROCEDENCIA_AGR": rng.choice(["URGENCIA", "PROGRAMADO"], n),
        "CIE10_3C": rng.choice(["J18", "I50", "K35", "OTRO"], n),
        "GRUPO_CLINICO": rng.choice(["X", "IX", "XI"], n),
        "ES_FIN_SEMANA": rng.integers(0, 2, n).astype("int8"),
        "NIVEL_CUIDADO_INGRESO": rng.integers(0, 2, n).astype("int8"),
    })
    for c in BINARIAS_FASE1:
        if c not in df:
            df[c] = (rng.random(n) < 0.1).astype("int8")
    efecto = dict(zip(hosp, rng.normal(0, 0.25, n_hosp)))
    lin = -3.0 + 0.04 * (df["EDAD_ANIOS"] - 60) + 1.2 * df["ELIX_01"] + 0.8 * df["NIVEL_CUIDADO_INGRESO"] + df["COD_HOSPITAL"].map(efecto)
    riesgo = 1 / (1 + np.exp(-lin))
    if tarea == "mortalidad":
        df["y"] = (rng.random(n) < riesgo).astype(int)
    else:
        df["y"] = rng.poisson(3 + 6 * riesgo + 1.5 * df["ELIX_02"]).clip(1, 53)
    df["SPLIT"] = np.where(df["ANIO_EGRESO"] <= 2022, "entrenamiento", np.where(df["ANIO_EGRESO"] == 2023, "calibracion", "prueba"))
    for c in CATEGORICAS:
        df[c] = df[c].astype("category")
    return df


def _pl(df: pd.DataFrame, cols: list[str]) -> pl.DataFrame:
    x = pl.from_pandas(df[cols])
    return x.with_columns([pl.col(c).cast(pl.String) for c in CATEGORICAS if c in cols])


def escribir_capas(carpeta, df: pd.DataFrame, tarea: str = "mortalidad", hd: np.ndarray | None = None) -> None:
    """Solo la matriz y el desenlace de una tarea (pruebas de carga)."""
    oro = Path(carpeta) / "oro"
    oro.mkdir(parents=True, exist_ok=True)
    _pl(df, ["ID_EPISODIO", "ANIO_EGRESO", "SPLIT", "COD_HOSPITAL", *PREDICTORES_FASE1]).write_parquet(oro / f"matriz_{tarea}.parquet")
    obj = "MORTALIDAD_BINARIA" if tarea == "mortalidad" else "ESTANCIA_DIAS_TOPE"
    datos_d = {"ID_EPISODIO": df["ID_EPISODIO"].tolist(), obj: df["y"].tolist()}
    if tarea == "mortalidad":
        datos_d["ES_HOSP_DOMICILIARIA"] = (np.zeros(len(df), dtype=bool) if hd is None else np.asarray(hd, dtype=bool)).tolist()
    pl.DataFrame(datos_d).write_parquet(oro / f"desenlace_{tarea}.parquet")


def escribir_capas_completas(carpeta, n: int = 24000, n_hosp: int = 24, semilla: int = 3) -> dict:
    """Todas las capas que lee la Fase 4 v1.1: matrices (39 predictores de Fase 3), desenlaces (con ES_HOSP_DOMICILIARIA),
    desenlaces anuales de Plata 2019–2023 con ESTANCIA_DIAS, archivo de sensibilidades, opción B, hospital_anio y plata_2023."""
    carpeta = Path(carpeta)
    oro, plata = carpeta / "oro", carpeta / "plata"
    oro.mkdir(parents=True, exist_ok=True)
    plata.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(semilla)
    d = hacer_df(n, semilla, tarea="mortalidad", n_hosp=n_hosp)
    claves = ["ID_EPISODIO", "ANIO_EGRESO", "SPLIT", "COD_HOSPITAL"]
    es_hd = (rng.random(n) < 0.04)

    # mortalidad (cohorte D completa, incluyendo HD)
    _pl(d, [*claves, *PREDICTORES_FASE1]).write_parquet(oro / "matriz_mortalidad.parquet")
    pl.DataFrame({
        "ID_EPISODIO": d["ID_EPISODIO"].tolist(),
        "MORTALIDAD_BINARIA": d["y"].astype("int8").tolist(),
        "ES_HOSP_DOMICILIARIA": es_hd.tolist(),
    }).write_parquet(oro / "desenlace_mortalidad.parquet")

    # estadía (cohorte E: sobrevivientes SIN HD, igual que EX07b en la Fase 3)
    estancia_bruta = rng.poisson(2 + 0.03 * (d["EDAD_ANIOS"] - 18) + 2 * d["ELIX_02"]).astype("int32")
    # Asegurar algunos casos HD con estancia 0 y otros > 53 para probar filtro >=1 y tope 53
    idx_hd = np.flatnonzero(es_hd)
    if len(idx_hd) >= 4:
        estancia_bruta[idx_hd[0]] = 0
        estancia_bruta[idx_hd[1]] = 80

    e_mask = (d["y"].to_numpy() == 0) & (~es_hd) & (estancia_bruta >= 1)
    e = d.loc[e_mask].reset_index(drop=True)
    _pl(e, [*claves, *PREDICTORES_FASE1]).write_parquet(oro / "matriz_estadia.parquet")
    pl.DataFrame({
        "ID_EPISODIO": e["ID_EPISODIO"].tolist(),
        "ESTANCIA_DIAS_TOPE": np.minimum(estancia_bruta[e_mask], 53).astype("int32").tolist(),
    }).write_parquet(oro / "desenlace_estadia.parquet")

    # desenlace_{2019..2023}.parquet en Plata con ESTANCIA_DIAS (para sensibilidad estadía con HD)
    for a in ANIOS:
        k = (d["ANIO_EGRESO"] == a).to_numpy()
        pl.DataFrame({
            "ID_EPISODIO": d.loc[k, "ID_EPISODIO"].tolist(),
            "ESTANCIA_DIAS": estancia_bruta[k].tolist(),
        }).write_parquet(plata / f"desenlace_{a}.parquet")

    # sensibilidades (cohorte C)
    s = {
        "ID_EPISODIO": d["ID_EPISODIO"].tolist(),
        "NIVEL_CUIDADO_INGRESO": d["NIVEL_CUIDADO_INGRESO"].astype(float).where(rng.random(n) > 0.05).tolist(),
        "ES_CODIGO_DESENLACE": (rng.random(n) < 0.03).tolist(),
        "U07_CUALQUIER": (rng.random(n) < 0.04).tolist(),
    }
    for c10, c in zip(ELIX10_FASE1, ELIX_FASE1):
        s[c10] = (d[c].to_numpy() * (rng.random(n) > 0.1)).astype("int8").tolist()
    pl.DataFrame(s).write_parquet(oro / "matriz_sensibilidad.parquet")

    # opción B
    for a in ANIOS:
        k = d["ANIO_EGRESO"] == a
        p = _pl(d[k], [*claves, *PREDICTORES_FASE1]).with_columns(pl.lit(True).alias("EN_COHORTE_D_B"))
        p.write_parquet(oro / f"oro_predictores_{a}.parquet")
    yb = np.where(rng.random(n) < 0.03, 1 - d["y"].to_numpy(), d["y"].to_numpy())
    pl.DataFrame({"ID_EPISODIO": d["ID_EPISODIO"].tolist(), "MORTALIDAD_BINARIA": yb.astype("int8").tolist()}).write_parquet(
        oro / "desenlace_mortalidad_opcion_b.parquet"
    )

    # grupos de pares
    hosp = sorted(d["COD_HOSPITAL"].unique())
    grupos = ["General de alta complejidad" if i % 2 == 0 else "General de mediana complejidad" for i in range(len(hosp))]
    grupos[-1] = "Instituto"
    pl.DataFrame({"anio": [2023] * len(hosp), "cod_hospital": hosp, "grupo_pares": grupos}).write_parquet(oro / "hospital_anio.parquet")

    # fecha de ingreso de 2023
    k = d["ANIO_EGRESO"] == 2023
    inicio = dt.date(2023, 1, 1)
    fechas = [inicio + dt.timedelta(days=int(x)) for x in rng.integers(0, 365, int(k.sum()))]
    pl.DataFrame({"ID_EPISODIO": d.loc[k, "ID_EPISODIO"].tolist(), "FECHA_INGRESO": fechas}).write_parquet(plata / "plata_2023.parquet")

    return {"mortalidad": len(d), "mortalidad_principal": int((~es_hd).sum()), "estadia": len(e)}


def reglas_rapidas(destino: Path, filas: dict, origen: Path | None = None) -> Path:
    """Copia de reglas_fase4.toml v3.0 con parámetros chicos para pruebas rápidas con datos sintéticos."""
    from modelado.config import RUTA_REGLAS

    t = Path(origen or RUTA_REGLAS).read_text(encoding="utf8")
    cambios = {
        "filas_mortalidad": str(filas["mortalidad"]),
        "filas_mortalidad_principal": str(filas["mortalidad_principal"]),
        "filas_estadia": str(filas["estadia"]),
        "frecuencia_minima_combinacion": "10",
        "n_hilos": "2",
        "replicas_bootstrap": "40",
        "min_egresos": "30",
        "min_esperado": "1",
        "muestra_entrenamiento": "3000",
        "muestra_evaluacion": "1500",
        "iteraciones": "10",
        "muestra_contribuciones": "2000",
    }
    for k, v in cambios.items():
        t, n = re.subn(rf"^{k}\s*=.*$", f"{k} = {v}", t, flags=re.M)
        assert n == 1, k
    Path(destino).mkdir(parents=True, exist_ok=True)
    ruta = Path(destino) / "reglas_prueba.toml"
    ruta.write_text(t, encoding="utf8")
    return ruta


def lightgbm_rapido(destino: Path) -> Path:
    """Archivo lightgbm_v10 alternativo con pocos árboles para pruebas rápidas."""
    params = {
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "num_leaves": 15,
        "min_child_samples": 20,
    }
    obj = {
        "mortalidad": {"n_arboles_final": 25, "params": params},
        "estadia": {"n_arboles_final": 25, "params": {**params, "objetivo": "poisson", "potencia": None}},
    }
    ruta = Path(destino) / "lightgbm_v10_prueba.json"
    ruta.write_text(json.dumps(obj, indent=2), encoding="utf8")
    return ruta
