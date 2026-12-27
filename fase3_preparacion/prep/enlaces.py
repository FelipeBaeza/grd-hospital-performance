"""Enlaces entre egresos del mismo paciente (Fase 3 v1.0): opción B de D14 (sensibilidad S6), enlace de salientes y reingreso (B4).

Mismas definiciones que la Fase 2 v1.0 (``fase2_eda/eda/fase2_v1.py``: ``enlazar_salientes``, ``enlazar_entrantes``, ``reingresos`` y
``tabla_variante_traslados``), para que las cifras coincidan exactamente:

- Los cruces se hacen solo dentro del régimen de identificadores (2019–2020 y 2021–2024) y solo con años de desenlace libre (2019 a 2023):
  el desenlace de 2024 no se lee.
- Saliente: egreso de la cohorte C cuyo tipo de alta es una derivación (ES_DERIVACION). Se enlaza con el ingreso más cercano del mismo
  paciente en OTRO hospital entre 0 y W días después del alta (cualquier egreso, de cualquier edad o actividad); el desenlace del hospital
  que recibe es el ROL de ese ingreso. Empates: el de menor año y menor fila.
- Entrante enlazado: egreso de la cohorte C con procedencia «otros hospitales» y un alta por derivación del mismo paciente en otro
  hospital entre 0 y W días antes del ingreso.
- Opción B: la cohorte D sin los entrantes enlazados, más los salientes enlazados cuyo desenlace de destino se conoce (sin filas repetidas
  Q15 ni U07 principal), con el desenlace del hospital que recibe.
- Reingreso: para los egresos vivos de D, la siguiente hospitalización del mismo paciente desde el día siguiente al alta (cualquier
  hospital); elegible si la ventana completa cabe en el régimen observado.

Escribe ``enlaces_<año>.parquet`` (mismas filas y orden que Plata) en la carpeta de cohortes.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl

from . import definiciones as dfn
from .config import ANIOS_RESULTADO, Umbrales, cargar_umbrales

COLUMNAS = ("ID_EPISODIO", "SALIENTE", "SALIENTE_ENLAZADO", "SALIENTE_ELEGIBLE", "ROL_DESTINO", "ENTRANTE_ENLAZADO", "D_OPCION_B",
            "EVENTO_OPCION_B", "REINGRESO_ELEGIBLE", "REINGRESO_30", "REINGRESO_URGENCIA_30")


def regimenes(u: Umbrales) -> list[list[int]]:
    return [[int(a) for a in g] for g in u.datos["regimenes_id"]["anios"]]


def regimen_de(anio: int, u: Umbrales) -> int:
    for i, g in enumerate(regimenes(u)):
        if anio in g:
            return i
    raise ValueError(f"año sin régimen de identificadores: {anio}")


def fin_observado(u: Umbrales, anios_res: list[int]) -> dict[int, dt.date]:
    """Último día con desenlace observable de cada régimen (31 de diciembre del último año con desenlace del régimen)."""
    out = {}
    for i, g in enumerate(regimenes(u)):
        a = [x for x in g if x in anios_res]
        if a:
            out[i] = dt.date(max(a), 12, 31)
    return out


def episodios(anios_res: list[int], dir_plata: Path, dir_cohortes: Path, u: Umbrales) -> pl.DataFrame:
    """Una fila por egreso de los años con desenlace, con lo mínimo para los enlaces."""
    partes = []
    reg = {a: regimen_de(a, u) for a in anios_res}
    for a in anios_res:
        p = pl.read_parquet(dir_plata / f"plata_{a}.parquet", columns=["ID_EPISODIO", "COD_HOSPITAL", "ID_PACIENTE_NUM", "FECHA_INGRESO", "TIPO_ACTIVIDAD",
                                                                     "TIPO_INGRESO", "ES_TRASLADO_ENTRANTE"])
        d = pl.read_parquet(dir_plata / f"desenlace_{a}.parquet", columns=["ROL", "FECHAALTA", "ES_DERIVACION"])
        c = pl.read_parquet(dir_cohortes / f"cohorte_{a}.parquet", columns=["C", "D", "DUP_Q15", "U07_PRINCIPAL"])
        if not (p.height == d.height == c.height):
            raise ValueError(f"{a}: Plata, desenlace y cohorte no tienen las mismas filas")
        partes.append(pl.concat([p, d, c], how="horizontal").with_row_index("fila").with_columns(
            pl.lit(a, dtype=pl.Int32).alias("anio"), pl.lit(reg[a], dtype=pl.Int32).alias("reg"),
            (pl.col("TIPO_ACTIVIDAD") == dfn.ACTIVIDAD_HOSP).fill_null(False).alias("hosp"),
            (pl.col("TIPO_INGRESO") == "URGENCIA").fill_null(False).alias("urgencia"),
            (pl.col("ES_DERIVACION") == 1).fill_null(False).alias("deriv"),
            (pl.col("ES_TRASLADO_ENTRANTE") == 1).fill_null(False).alias("entrante")))
    return pl.concat(partes).with_row_index("idx")


def enlazar_salientes(ep: pl.DataFrame, w: int, fines: dict[int, dt.date]) -> pl.DataFrame:
    c = pl.col
    sal = ep.filter(c("C") & c("deriv")).select("idx", "reg", "ID_PACIENTE_NUM", "FECHAALTA", "COD_HOSPITAL")
    dest = ep.filter(c("ID_PACIENTE_NUM").is_not_null() & c("FECHA_INGRESO").is_not_null()).select(
        c("idx").alias("idx_dest"), "reg", "ID_PACIENTE_NUM", c("FECHA_INGRESO").alias("ing_d"), c("COD_HOSPITAL").alias("hosp_d"), c("ROL").alias("rol_d"))
    pares = (sal.filter(c("ID_PACIENTE_NUM").is_not_null() & c("FECHAALTA").is_not_null()).join(dest, on=["ID_PACIENTE_NUM", "reg"])
             .with_columns((c("ing_d") - c("FECHAALTA")).dt.total_days().alias("delta"))
             .filter((c("delta") >= 0) & (c("delta") <= w) & (c("COD_HOSPITAL") != c("hosp_d"))))
    mejor = pares.sort(["idx", "delta", "idx_dest"]).group_by("idx", maintain_order=True).first().select("idx", "idx_dest", "rol_d")
    out = sal.join(mejor, on="idx", how="left").with_columns(c("reg").replace_strict(fines, return_dtype=pl.Date).alias("_fin"))
    return out.select("idx", c("idx_dest").is_not_null().alias("SALIENTE_ENLAZADO"), c("rol_d").alias("ROL_DESTINO"),
                      (c("ID_PACIENTE_NUM").is_not_null() & c("FECHAALTA").is_not_null() & (c("FECHAALTA").dt.offset_by(f"{w}d") <= c("_fin")))
                      .fill_null(False).alias("SALIENTE_ELEGIBLE"))


def enlazar_entrantes(ep: pl.DataFrame, w: int) -> pl.Series:
    c = pl.col
    ent = ep.filter(c("C") & c("entrante") & c("ID_PACIENTE_NUM").is_not_null() & c("FECHA_INGRESO").is_not_null()).select(
        "idx", "reg", "ID_PACIENTE_NUM", "FECHA_INGRESO", "COD_HOSPITAL")
    previos = ep.filter(c("deriv") & c("ID_PACIENTE_NUM").is_not_null() & c("FECHAALTA").is_not_null()).select(
        "reg", "ID_PACIENTE_NUM", c("FECHAALTA").alias("alta_p"), c("COD_HOSPITAL").alias("hosp_p"))
    j = (ent.join(previos, on=["ID_PACIENTE_NUM", "reg"]).with_columns((c("FECHA_INGRESO") - c("alta_p")).dt.total_days().alias("delta"))
         .filter((c("delta") >= 0) & (c("delta") <= w) & (c("COD_HOSPITAL") != c("hosp_p"))))
    return j["idx"].unique()


def reingresos(ep: pl.DataFrame, w: int, fines: dict[int, dt.date]) -> pl.DataFrame:
    c = pl.col
    vivos = ep.filter(c("D") & (c("ROL") == "NO_EVENTO")).select("idx", "reg", "ID_PACIENTE_NUM", "FECHAALTA")
    sig = (ep.filter(c("ID_PACIENTE_NUM").is_not_null() & c("FECHA_INGRESO").is_not_null() & c("hosp"))
           .select("ID_PACIENTE_NUM", "reg", c("FECHA_INGRESO").alias("ing_s"), c("urgencia").alias("urg_s")).sort("ing_s"))
    izq = vivos.filter(c("ID_PACIENTE_NUM").is_not_null() & c("FECHAALTA").is_not_null()).sort("FECHAALTA")
    j = izq.join_asof(sig, left_on="FECHAALTA", right_on="ing_s", by=["ID_PACIENTE_NUM", "reg"], strategy="forward",
                      allow_exact_matches=False, check_sortedness=False)
    dentro = ((c("ing_s") - c("FECHAALTA")).dt.total_days() <= w).fill_null(False)
    j = j.select("idx", dentro.alias("REINGRESO_30"), (dentro & c("urg_s").fill_null(False)).alias("REINGRESO_URGENCIA_30"))
    out = vivos.join(j, on="idx", how="left").with_columns(c("reg").replace_strict(fines, return_dtype=pl.Date).alias("_fin"))
    return out.select("idx", (c("ID_PACIENTE_NUM").is_not_null() & c("FECHAALTA").is_not_null() & (c("FECHAALTA").dt.offset_by(f"{w}d") <= c("_fin")))
                      .fill_null(False).alias("REINGRESO_ELEGIBLE"), c("REINGRESO_30").fill_null(False), c("REINGRESO_URGENCIA_30").fill_null(False))


def calcular(ep: pl.DataFrame, u: Umbrales, anios_res: list[int]) -> pl.DataFrame:
    """Columnas de enlace para cada fila de ``ep`` (mismo orden)."""
    c = pl.col
    w = int(u["ventana_enlace_traslado_dias"])
    fines = fin_observado(u, anios_res)
    sal = enlazar_salientes(ep, w, fines)
    ent = enlazar_entrantes(ep, w)
    rein = reingresos(ep, w, fines)
    b = (ep.select("idx", "ID_EPISODIO", "anio", "fila", "C", "D", "DUP_Q15", "U07_PRINCIPAL", "ROL", "deriv")
         .join(sal, on="idx", how="left").join(rein, on="idx", how="left").sort("idx"))
    b = b.with_columns((c("C") & c("deriv")).alias("SALIENTE"), c("SALIENTE_ENLAZADO").fill_null(False), c("SALIENTE_ELEGIBLE").fill_null(False),
                       c("idx").is_in(ent.implode()).alias("ENTRANTE_ENLAZADO"),
                       c("REINGRESO_ELEGIBLE").fill_null(False), c("REINGRESO_30").fill_null(False), c("REINGRESO_URGENCIA_30").fill_null(False))
    sal_b = (c("SALIENTE") & c("SALIENTE_ENLAZADO") & c("ROL_DESTINO").is_in(["EVENTO", "NO_EVENTO"]).fill_null(False)
             & ~c("DUP_Q15").fill_null(False) & ~c("U07_PRINCIPAL"))
    d_b = (c("D") & ~c("ENTRANTE_ENLAZADO")) | sal_b
    evento = pl.when(sal_b).then(c("ROL_DESTINO") == "EVENTO").when(d_b).then(c("ROL") == "EVENTO")
    return b.with_columns(d_b.alias("D_OPCION_B"), evento.alias("EVENTO_OPCION_B"))


def tabla_variante(e: pl.DataFrame, anios_res: list[int]) -> pl.DataFrame:
    """Opción A frente a opción B por año y en el período (mismo formato que ``v1_variante_traslados`` de la Fase 2 v1.0)."""
    c = pl.col
    filas = []
    for anio in [*anios_res, None]:
        s = e if anio is None else e.filter(c("anio") == anio)
        d = s.filter(c("D"))
        ok = s.filter(c("SALIENTE") & c("SALIENTE_ENLAZADO") & c("ROL_DESTINO").is_in(["EVENTO", "NO_EVENTO"]).fill_null(False))
        b = s.filter(c("D_OPCION_B"))
        filas.append({"periodo": f"{anios_res[0]}-{anios_res[-1]}" if anio is None else str(anio),
                      "n_d_opcion_a": d.height, "fallecidos_opcion_a": int((d["ROL"] == "EVENTO").sum()),
                      "entrantes_enlazados": int(d["ENTRANTE_ENLAZADO"].sum()),
                      "fallecidos_entrantes_enlazados": int((d["ENTRANTE_ENLAZADO"] & (d["ROL"] == "EVENTO")).sum()),
                      "salientes": int(s["SALIENTE"].sum()), "salientes_enlazados_con_desenlace": ok.height,
                      "fallecidos_salientes_enlazados": int((ok["ROL_DESTINO"] == "EVENTO").sum()),
                      "n_d_opcion_b": b.height, "fallecidos_opcion_b": int(b["EVENTO_OPCION_B"].sum())})
    return pl.DataFrame(filas).with_columns((c("fallecidos_opcion_a") / c("n_d_opcion_a")).alias("mortalidad_opcion_a"),
                                            (c("fallecidos_opcion_b") / c("n_d_opcion_b")).alias("mortalidad_opcion_b"))


def construir_enlaces(anios: list[int], dir_plata: Path | str, dir_cohortes: Path | str, u: Umbrales | None = None) -> pl.DataFrame:
    """Calcula y escribe ``enlaces_<año>.parquet`` para los años con desenlace. Devuelve la tabla de la variante de traslados."""
    u = u or cargar_umbrales()
    dir_plata, dir_cohortes = Path(dir_plata), Path(dir_cohortes)
    anios_res = sorted(a for a in anios if a in ANIOS_RESULTADO)
    if not anios_res:
        return pl.DataFrame()
    ep = episodios(anios_res, dir_plata, dir_cohortes, u)
    e = calcular(ep, u, anios_res)
    del ep
    for a in anios_res:
        e.filter(pl.col("anio") == a).sort("fila").select(list(COLUMNAS)).write_parquet(dir_cohortes / f"enlaces_{a}.parquet", compression="zstd")
    return tabla_variante(e, anios_res)
