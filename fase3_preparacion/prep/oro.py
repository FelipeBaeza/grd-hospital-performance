"""Capa Oro de la Fase 3 v1.0 (enfoque revisado; única versión vigente): predictores, matrices, desenlaces y archivo de sensibilidades.

Modelo principal (Fase 1 v1.1, ``variables_modelo_principal``): 39 predictores
  EDAD_ANIOS, SEXO, ES_FIN_SEMANA, TIPO_INGRESO, TIPO_PROCEDENCIA, PROCEDENCIA_AGR, CIE10_3C, GRUPO_CLINICO y las 31 categorías de
  Elixhauser (ELIX_01 a ELIX_31, solo diagnósticos secundarios, regla R3).
NIVEL_CUIDADO_INGRESO sale del modelo principal (R9 / D3: depende de la capacidad o la práctica del hospital) y queda solo en el archivo de
sensibilidades (S2). La puerta P4 falla si aparece en una matriz o en los predictores.

Archivo de sensibilidades (``sensibilidad_<año>.parquet`` y ``matriz_sensibilidad.parquet``, una fila por egreso de la cohorte C):
  NIVEL_CUIDADO_INGRESO (S2), DX4 y CODIGO_DESENLACE / ES_CODIGO_DESENLACE (S4, C2), U07_PRINCIPAL y U07_CUALQUIER (S11), ELIX10_01 a
  ELIX10_31 (S12: Elixhauser con las 10 primeras posiciones de diagnóstico secundario, D16) y ES_TRASLADO_ENTRANTE (C3).
Opción B de D14 (S6): EN_COHORTE_D_B en los predictores y ``desenlace_mortalidad_opcion_b.parquet``.
Hospitalización domiciliaria como censura (S7): ES_HOSP_DOMICILIARIA en ``desenlace_mortalidad.parquet``.

Reglas:
- Partición de la Fase 1 v1.1 (DF4-7): los vocabularios y el tope de estadía se aprenden SOLO con los años de entrenamiento (2019 a 2022).
  SPLIT: entrenamiento (2019–2022), calibracion (2023), prueba (2024).
- La fecha de nacimiento no pasa a Oro. Los agregados de comorbilidad y los conteos de diagnósticos van a la tabla de línea base.
- Los desenlaces van en archivos distintos de los predictores. El de 2024 sigue sellado: no se lee.
- No se imputa nada.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from . import definiciones as dfn
from . import elixhauser, esquema
from .config import ANIO_SELLADO, ANIOS_RESULTADO, Umbrales, anio_split, cargar_umbrales

CATEGORICAS = ("SEXO", "TIPO_INGRESO", "TIPO_PROCEDENCIA", "PROCEDENCIA_AGR", "GRUPO_CLINICO", "CIE10_3C")
ELIX = elixhauser.IDS
ELIX10 = tuple(i.replace("ELIX_", "ELIX10_") for i in ELIX)
PREDICTORES = ("EDAD_ANIOS", "SEXO", "ES_FIN_SEMANA", "TIPO_INGRESO", "TIPO_PROCEDENCIA", "PROCEDENCIA_AGR", "CIE10_3C", "GRUPO_CLINICO", *ELIX)
CLAVES = ("ID_EPISODIO", "ANIO_EGRESO", "SPLIT", "COD_HOSPITAL")
MARCAS = ("EN_COHORTE_D", "EN_COHORTE_E", "EN_COHORTE_D_B")
SOLO_SENSIBILIDAD = ("NIVEL_CUIDADO_INGRESO", "DX4", "CODIGO_DESENLACE", "ES_CODIGO_DESENLACE", "U07_PRINCIPAL", "U07_CUALQUIER",
                     "ES_TRASLADO_ENTRANTE", *ELIX10)
"""Columnas que solo pueden estar en el archivo de sensibilidades, nunca en las matrices del modelo principal."""
PROHIBIDAS = ("IR_29301_MORTALIDAD", "IR_29301_SEVERIDAD", "IR_29301_PESO", "FECHA_NACIMIENTO", "FECHAALTA", "TIPOALTA", "ESTANCIA_DIAS",
              "N_PROCEDIMIENTOS", "N_TRASLADOS_INTERNOS", "ESPECIALIDAD_MEDICA", "SERVICIOINGRESO", "MES_INGRESO", "DIA_SEMANA", "N_COMORB_ELIX",
              "PUNTAJE_VAN_WALRAVEN", "N_DX_SECUNDARIOS", "N_DX_SEC_10", "NIVEL_CUIDADO_INGRESO")
"""Columnas que nunca pueden estar en una matriz de predictores del modelo principal."""
COLS_PLATA_ORO = ["ID_EPISODIO", "ANIO_EGRESO", "COD_HOSPITAL", "SEXO", "FECHA_INGRESO", "EDAD_ANIOS", "TIPO_INGRESO", "TIPO_PROCEDENCIA", "SERVICIOINGRESO",
                  "N_DX_SECUNDARIOS", "N_DX_SEC_10", "ES_TRASLADO_ENTRANTE", *esquema.DIAG]
HD = "HOSPITALIZACIÓN DOMICILIARIA"


def codigo_desenlace(dx1: pl.Expr) -> pl.Expr:
    """I46, R57, J96, R99 (3 caracteres) o Z515 (4 caracteres) como diagnóstico principal; nulo si no es un código de desenlace."""
    return (pl.when(dx1.str.slice(0, 4).is_in(list(dfn.CODIGOS_DESENLACE_4C))).then(dx1.str.slice(0, 4))
            .when(dx1.str.slice(0, 3).is_in(list(dfn.CODIGOS_DESENLACE_3C))).then(dx1.str.slice(0, 3)))


def predictores_crudos(df: pl.DataFrame, capitulos: dict[str, str], e: elixhauser.Elixhauser) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Un bloque de Plata (filas de la cohorte C) -> (predictores con las categóricas sin agrupar, línea base, sensibilidades)."""
    flags = elixhauser.calcular_flags(df, esquema.DIAG_SEC, e)
    flags10 = elixhauser.calcular_flags(df, esquema.DIAG_SEC[:10], e)
    dx1 = pl.col("DIAGNOSTICO1")
    cat3 = df.select(esquema.normalizar_cie10(dx1).str.slice(0, 3).alias("c"))["c"]
    cie = dfn.limpiar_categorica(cat3.alias("CIE10_3C"))
    capitulo = pl.Series("GRUPO_CLINICO", [dfn.SIN_DATO if v == dfn.SIN_DATO else capitulos.get(v, "sin capítulo") for v in cie.to_list()])
    dia = df["FECHA_INGRESO"].dt.weekday()
    pred = pl.DataFrame({
        "ID_EPISODIO": df["ID_EPISODIO"], "ANIO_EGRESO": df["ANIO_EGRESO"], "COD_HOSPITAL": df["COD_HOSPITAL"],
        "EDAD_ANIOS": df["EDAD_ANIOS"], "SEXO": df["SEXO"], "ES_FIN_SEMANA": (dia >= 6).cast(pl.Int8),
        "TIPO_INGRESO": dfn.limpiar_categorica(df["TIPO_INGRESO"]), "TIPO_PROCEDENCIA": dfn.limpiar_categorica(df["TIPO_PROCEDENCIA"]),
        "PROCEDENCIA_AGR": dfn.agrupar_procedencia(df["TIPO_PROCEDENCIA"]), "CIE10_3C": cie, "GRUPO_CLINICO": capitulo,
        **{i: flags[i].cast(pl.Int8) for i in ELIX},
    })
    base = pl.DataFrame({
        "ID_EPISODIO": df["ID_EPISODIO"], "N_COMORB_ELIX": flags["N_COMORB_ELIX"].cast(pl.Int32),
        "PUNTAJE_VAN_WALRAVEN": flags["SCORE_VANWALRAVEN"].cast(pl.Int32), "N_DX_SECUNDARIOS": df["N_DX_SECUNDARIOS"],
        "N_DX_SEC_10": df["N_DX_SEC_10"],
    })
    d = df.select(
        dx1.str.slice(0, 4).alias("DX4"), codigo_desenlace(dx1).alias("CODIGO_DESENLACE"),
        (dx1.str.slice(0, 3) == "U07").fill_null(False).alias("U07_PRINCIPAL"),
        pl.any_horizontal([pl.col(c).str.starts_with("U07").fill_null(False) for c in esquema.DIAG]).alias("U07_CUALQUIER"))
    sens = pl.DataFrame({
        "ID_EPISODIO": df["ID_EPISODIO"], "NIVEL_CUIDADO_INGRESO": dfn.nivel_cuidado_ingreso(df["SERVICIOINGRESO"]),
        "DX4": dfn.limpiar_categorica(d["DX4"]), "CODIGO_DESENLACE": d["CODIGO_DESENLACE"],
        "ES_CODIGO_DESENLACE": d["CODIGO_DESENLACE"].is_not_null().cast(pl.Int8), "U07_PRINCIPAL": d["U07_PRINCIPAL"].cast(pl.Int8),
        "U07_CUALQUIER": d["U07_CUALQUIER"].cast(pl.Int8), "ES_TRASLADO_ENTRANTE": df["ES_TRASLADO_ENTRANTE"].cast(pl.Int8),
        **{j: flags10[i].cast(pl.Int8) for i, j in zip(ELIX, ELIX10)},
    })
    return pred, base, sens


def calcular_vocabularios(pred: pl.DataFrame, min_filas: int) -> dict[str, list[str]]:
    """Niveles que se conservan de cada categórica. ``pred`` debe contener SOLO filas de los años de aprendizaje.

    Un nivel con menos de ``min_filas`` egresos pasa a RARO. «(sin dato)» y «(sin mapeo)» nunca se agrupan."""
    voc: dict[str, list[str]] = {}
    for v in CATEGORICAS:
        cnt = pred.group_by(v).len().sort(["len", v], descending=[True, False])
        voc[v] = [r[0] for r in cnt.iter_rows() if r[0] in (dfn.SIN_DATO, dfn.SIN_MAPEO) or r[1] >= min_filas]
    return voc


def aplicar_vocabularios(pred: pl.DataFrame, voc: dict[str, list[str]]) -> pl.DataFrame:
    return pred.with_columns([pl.when(pl.col(v).is_in(voc[v])).then(pl.col(v)).otherwise(pl.lit("RARO")).alias(v) for v in CATEGORICAS])


def percentil_estancia(dias: np.ndarray, q: float) -> int:
    """Menor valor v tal que al menos q % de los datos es ≤ v (percentil por rango más cercano)."""
    d = np.sort(np.asarray(dias))
    k = int(np.ceil(q / 100.0 * len(d))) - 1
    return int(d[max(k, 0)])


def construir_oro(anios: list[int], dir_plata: Path | str, dir_cohortes: Path | str, dir_oro: Path | str, ruta_cie10: Path | str,
                  u: Umbrales | None = None, e: elixhauser.Elixhauser | None = None) -> dict:
    u = u or cargar_umbrales()
    e = e or elixhauser.cargar()
    dir_plata, dir_cohortes, dir_oro = Path(dir_plata), Path(dir_cohortes), Path(dir_oro)
    dir_oro.mkdir(parents=True, exist_ok=True)
    capitulos = dfn.cargar_capitulos_cie10(str(ruta_cie10))
    aprend = u.anios_aprendizaje
    # ---- pasada 1: predictores crudos de la cohorte C de cada año
    for a in anios:
        coh = pl.read_parquet(dir_cohortes / f"cohorte_{a}.parquet")
        plata = pl.read_parquet(dir_plata / f"plata_{a}.parquet", columns=COLS_PLATA_ORO)
        if plata["ID_EPISODIO"].to_list() != coh["ID_EPISODIO"].to_list():
            raise ValueError(f"{a}: Plata y cohorte no tienen las mismas filas")
        mask_c = coh["C"]
        sel = plata.filter(mask_c)
        del plata
        pred, base, sens = predictores_crudos(sel, capitulos, e)
        c_ids = coh.filter(mask_c)
        ruta_enl = dir_cohortes / f"enlaces_{a}.parquet"
        if "D" in c_ids.columns:
            pred = pred.with_columns(c_ids["D"].alias("EN_COHORTE_D"), c_ids["E"].alias("EN_COHORTE_E"))
            enl = pl.read_parquet(ruta_enl, columns=["D_OPCION_B"]).filter(mask_c) if ruta_enl.is_file() else None
            pred = pred.with_columns(enl["D_OPCION_B"].alias("EN_COHORTE_D_B") if enl is not None else pl.lit(None, dtype=pl.Boolean).alias("EN_COHORTE_D_B"))
        else:
            pred = pred.with_columns([pl.lit(None, dtype=pl.Boolean).alias(m) for m in MARCAS])
        pred = pred.with_columns(pl.lit(anio_split(a, u)).alias("SPLIT"))
        pred.write_parquet(dir_oro / f"_crudo_{a}.parquet", compression="zstd")
        base.write_parquet(dir_oro / f"linea_base_{a}.parquet", compression="zstd")
        sens.write_parquet(dir_oro / f"sensibilidad_{a}.parquet", compression="zstd")
        del sel, pred, base, sens
    # ---- vocabularios: solo años de entrenamiento
    crudos = pl.concat([pl.read_parquet(dir_oro / f"_crudo_{a}.parquet", columns=list(CATEGORICAS)) for a in anios if a in aprend])
    voc = calcular_vocabularios(crudos, int(u["min_filas_nivel"]))
    tabla_voc = pl.concat([
        crudos.group_by(v).len().rename({v: "nivel", "len": "n_aprendizaje"}).with_columns(pl.lit(v).alias("variable"),
        pl.col("nivel").is_in(voc[v]).alias("conservado")) for v in CATEGORICAS
    ]).select("variable", "nivel", "n_aprendizaje", "conservado").sort(["variable", "n_aprendizaje"], descending=[False, True])
    del crudos
    # ---- pasada 2: aplicar vocabularios y escribir
    orden = [*CLAVES, *PREDICTORES, *MARCAS]
    for a in anios:
        pred = aplicar_vocabularios(pl.read_parquet(dir_oro / f"_crudo_{a}.parquet"), voc).select(orden)
        pred.write_parquet(dir_oro / f"oro_predictores_{a}.parquet", compression="zstd")
        (dir_oro / f"_crudo_{a}.parquet").unlink()
    return {"anios": anios, "anios_aprendizaje": aprend, "vocabularios": {k: len(v) for k, v in voc.items()}, "tabla_vocabularios": tabla_voc}


def construir_matrices(anios: list[int], dir_plata: Path | str, dir_oro: Path | str, u: Umbrales | None = None,
                       dir_cohortes: Path | str | None = None) -> dict:
    """Matrices del modelo principal, desenlaces separados y archivo de sensibilidades. Desenlaces solo de 2019 a 2023."""
    u = u or cargar_umbrales()
    dir_plata, dir_oro = Path(dir_plata), Path(dir_oro)
    dir_cohortes = Path(dir_cohortes) if dir_cohortes else dir_oro.parent / "cohortes"
    libres = [a for a in anios if a in ANIOS_RESULTADO]
    preds = pl.concat([pl.read_parquet(dir_oro / f"oro_predictores_{a}.parquet") for a in libres])
    des = pl.concat([pl.read_parquet(dir_plata / f"desenlace_{a}.parquet", columns=["ID_EPISODIO", "ROL", "ESTANCIA_DIAS", "ETIQUETA_TIPOALTA"])
                     for a in libres])
    cols = [*CLAVES, *PREDICTORES]
    mort = preds.filter(preds["EN_COHORTE_D"].fill_null(False)).select(cols)
    est = preds.filter(preds["EN_COHORTE_E"].fill_null(False)).select(cols)
    y_mort = mort.select("ID_EPISODIO").join(des, on="ID_EPISODIO", how="left", maintain_order="left").select(
        "ID_EPISODIO", (pl.col("ROL") == "EVENTO").cast(pl.Int8).alias("MORTALIDAD_BINARIA"),
        (pl.col("ETIQUETA_TIPOALTA") == HD).cast(pl.Int8).alias("ES_HOSP_DOMICILIARIA"))
    y_est = est.select("ID_EPISODIO").join(des, on="ID_EPISODIO", how="left", maintain_order="left").select("ID_EPISODIO", "ESTANCIA_DIAS")
    # opción B de D14 (S6): la cohorte y el desenlace del hospital que recibe vienen de enlaces.py
    enl = pl.concat([pl.read_parquet(dir_cohortes / f"enlaces_{a}.parquet", columns=["ID_EPISODIO", "D_OPCION_B", "EVENTO_OPCION_B"]) for a in libres])
    y_b = enl.filter(pl.col("D_OPCION_B")).select("ID_EPISODIO", pl.col("EVENTO_OPCION_B").cast(pl.Int8).alias("MORTALIDAD_BINARIA"))
    # el tope de estadía (percentil 99) se calcula UNA vez con los sobrevivientes de los años de aprendizaje
    aprend = u.anios_aprendizaje
    ids_aprend = est.filter(pl.col("ANIO_EGRESO").is_in(aprend)).select("ID_EPISODIO")
    dias = y_est.join(ids_aprend, on="ID_EPISODIO", how="semi")["ESTANCIA_DIAS"].to_numpy()
    tope = percentil_estancia(dias, float(u["percentil_estancia"]))
    y_est = y_est.with_columns(pl.min_horizontal(pl.col("ESTANCIA_DIAS"), pl.lit(tope, dtype=pl.Int32)).alias("ESTANCIA_DIAS_TOPE"))
    mort.write_parquet(dir_oro / "matriz_mortalidad.parquet", compression="zstd")
    est.write_parquet(dir_oro / "matriz_estadia.parquet", compression="zstd")
    y_mort.write_parquet(dir_oro / "desenlace_mortalidad.parquet", compression="zstd")
    y_est.write_parquet(dir_oro / "desenlace_estadia.parquet", compression="zstd")
    y_b.write_parquet(dir_oro / "desenlace_mortalidad_opcion_b.parquet", compression="zstd")
    sens = pl.concat([pl.read_parquet(dir_oro / f"sensibilidad_{a}.parquet") for a in anios])
    sens.write_parquet(dir_oro / "matriz_sensibilidad.parquet", compression="zstd")
    info = {"version_fase": "1.0", "anios_aprendizaje": aprend, "tope_estancia_dias": tope, "n_aprendizaje_estadia": int(len(dias)),
            "n_afectados_tope_aprendizaje": int((dias > tope).sum()), "filas_mortalidad": mort.height, "filas_estadia": est.height,
            "filas_mortalidad_opcion_b": y_b.height, "n_predictores": len(PREDICTORES)}
    if ANIO_SELLADO in anios:
        p24 = pl.read_parquet(dir_oro / f"oro_predictores_{ANIO_SELLADO}.parquet").select(cols)
        p24.write_parquet(dir_oro / "predictores_2024_cohorte_C.parquet", compression="zstd")
        info["filas_2024_cohorte_C"] = p24.height
    (dir_oro / "parametros_oro.json").write_text(json.dumps(info, indent=1), encoding="utf8")
    return info
