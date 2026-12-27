"""Tabla hospital-año de la Fase 3 v1.0: grupo de pares, primer año con GRD, volumen y medida de balance y de contexto (B2 a C3).

Uso INTERNO (lleva el código DEIS del hospital y conteos sin suprimir; Fase 1 v1.1, D9): se escribe en la carpeta de capas, junto a Oro, y
nunca en ``salidas``. La Fase 4 y la Fase 5 la leen para el gráfico de embudo, la medida de balance y la lectura por grupo de pares.

Definiciones idénticas a ``indicadores_hospital`` de la Fase 2 v1.0 (``fase2_eda/eda/fase2_v1.py``), con los mismos nombres de indicador,
para que la puerta P9 compare cifra por cifra con ``v1_hospital_indicador.csv``:

  B2 traslado saliente                     derivaciones / egresos de la cohorte C (años con desenlace)
  B3 hospitalización domiciliaria           altas a hospitalización domiciliaria / egresos de C
  B4 reingreso de urgencia a 30 días        reingresos de urgencia / egresos vivos de D elegibles (enlaces.py)
  C1 exhaustividad de codificación          diagnósticos secundarios observados / esperados (media nacional del año por diagnóstico
                                            principal de 3 caracteres, grupo de edad y sexo), cohorte C, todos los años
  C1 exhaustividad (10 primeras posiciones) lo mismo con las 10 primeras posiciones (D16)
  Diagnósticos secundarios por egreso       suma de diagnósticos secundarios / egresos de C
  C2 códigos de desenlace                   I46, R57, J96, R99 o Z51.5 como diagnóstico principal / egresos de C
  C3 traslados entrantes                    procedencia «otros hospitales» / egresos de C
  COVID-19 (U07 en cualquier posición)      / egresos de C
  Enlace de traslados salientes a 30 días   salientes enlazados / salientes elegibles
  Mortalidad estandarizada por edad y sexo (opción A y opción B)   observadas / esperadas (estandarización indirecta)
  Volumen cohorte D                          egresos de D
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from . import definiciones as dfn
from .config import ANIOS_RESULTADO, DIR_CONFIG, Umbrales, cargar_umbrales

GRUPOS_EDAD = (("0 a 4", 0, 4), ("5 a 14", 5, 14), ("15 a 24", 15, 24), ("25 a 34", 25, 34), ("35 a 44", 35, 44),
               ("45 a 54", 45, 54), ("55 a 64", 55, 64), ("65 a 74", 65, 74), ("75 a 84", 75, 84), ("85 o más", 85, 200))
EDAD_DESCONOCIDA = "(edad desconocida)"
GRUPO_PARES = {"general de alta complejidad": "General de alta complejidad", "general de mediana complejidad": "General de mediana complejidad",
               "instituto monográfico": "Instituto", "pediátrico": "Pediátrico"}
INDICADORES_COMPARABLES = ("B2 traslado saliente", "B3 hospitalización domiciliaria", "B4 reingreso de urgencia a 30 días",
                           "C1 exhaustividad de codificación", "C1 exhaustividad (10 primeras posiciones)", "Diagnósticos secundarios por egreso",
                           "C2 códigos de desenlace", "C3 traslados entrantes", "COVID-19 (U07 en cualquier posición)",
                           "Enlace de traslados salientes a 30 días", "Mortalidad estandarizada por edad y sexo (opción A)",
                           "Mortalidad estandarizada por edad y sexo (opción B)", "Volumen cohorte D")


def grupo_edad(col: str = "EDAD_ANIOS") -> pl.Expr:
    e = pl.col(col)
    expr = pl.when(e.is_null()).then(pl.lit(EDAD_DESCONOCIDA))
    for nombre, lo, hi in GRUPOS_EDAD:
        expr = expr.when((e >= lo) & (e <= hi)).then(pl.lit(nombre))
    return expr.otherwise(pl.lit(EDAD_DESCONOCIDA))


def cargar_pares(ruta: Path = DIR_CONFIG / "tipo_establecimiento.csv") -> pl.DataFrame:
    d = pl.read_csv(ruta, infer_schema=False)
    return d.select(pl.col("cod_hospital").alias("hospital"), pl.col("tipo").replace_strict(GRUPO_PARES, default="Sin clasificar").alias("grupo_pares"),
                    pl.col("primer_anio_grd").cast(pl.Int32, strict=False))


def esperadas(d: pl.DataFrame, evento: str) -> pl.DataFrame:
    """Muertes esperadas por hospital y año: tasa nacional del año por grupo de edad y sexo (estandarización indirecta)."""
    g = d.with_columns(grupo_edad().alias("ge"))
    tasa = g.group_by("anio", "ge", "SEXO").agg((pl.col(evento).sum() / pl.len()).alias("_t"))
    return g.join(tasa, on=["anio", "ge", "SEXO"]).group_by("anio", "hospital").agg(
        pl.len().alias("n"), pl.col(evento).sum().alias("observadas"), pl.col("_t").sum().alias("esperadas"))


def indice_codificacion(cc: pl.DataFrame, col: str) -> pl.DataFrame:
    g = cc.with_columns(grupo_edad().alias("ge"))
    m = g.group_by("anio", "cat3", "ge", "SEXO").agg(pl.col(col).mean().alias("_m"))
    return g.join(m, on=["anio", "cat3", "ge", "SEXO"], nulls_equal=True).group_by("anio", "hospital").agg(
        pl.len().alias("n"), pl.col(col).sum().alias("obs"), pl.col("_m").sum().alias("esp"))


def recolectar(anios: list[int], dir_plata: Path, dir_cohortes: Path) -> pl.DataFrame:
    """Una fila por egreso de la cohorte C de cada año, con lo necesario para los indicadores."""
    partes = []
    for a in anios:
        p = pl.read_parquet(dir_plata / f"plata_{a}.parquet", columns=["COD_HOSPITAL", "EDAD_ANIOS", "SEXO", "DIAGNOSTICO1", "N_DX_SECUNDARIOS",
                                                                     "N_DX_SEC_10", "ES_TRASLADO_ENTRANTE", *[f"DIAGNOSTICO{i}" for i in range(2, 36)]])
        c = pl.read_parquet(dir_cohortes / f"cohorte_{a}.parquet")
        dx = p.select(
            pl.col("DIAGNOSTICO1").str.slice(0, 3).alias("cat3"),
            (pl.col("DIAGNOSTICO1").str.slice(0, 3).is_in(list(dfn.CODIGOS_DESENLACE_3C))
             | pl.col("DIAGNOSTICO1").str.slice(0, 4).is_in(list(dfn.CODIGOS_DESENLACE_4C))).fill_null(False).alias("c2"),
            pl.any_horizontal([pl.col(f"DIAGNOSTICO{i}").str.starts_with("U07").fill_null(False) for i in range(1, 36)]).alias("u07"))
        b = pl.concat([p.select(pl.lit(a, dtype=pl.Int32).alias("anio"), pl.col("COD_HOSPITAL").alias("hospital"), "EDAD_ANIOS", "SEXO",
                                pl.col("N_DX_SECUNDARIOS").alias("n_dx"), pl.col("N_DX_SEC_10").alias("n_dx_10"),
                                (pl.col("ES_TRASLADO_ENTRANTE") == 1).alias("c3")), dx, c.select("C")], how="horizontal")
        if a in ANIOS_RESULTADO:
            d = pl.read_parquet(dir_plata / f"desenlace_{a}.parquet", columns=["ROL", "ES_DERIVACION", "ETIQUETA_TIPOALTA"])
            e = pl.read_parquet(dir_cohortes / f"enlaces_{a}.parquet", columns=["SALIENTE", "SALIENTE_ENLAZADO", "SALIENTE_ELEGIBLE", "D_OPCION_B",
                                                                               "EVENTO_OPCION_B", "REINGRESO_ELEGIBLE", "REINGRESO_URGENCIA_30"])
            b = pl.concat([b, c.select("D"), d.select((pl.col("ES_DERIVACION") == 1).alias("b2"), (pl.col("ETIQUETA_TIPOALTA") == "HOSPITALIZACIÓN DOMICILIARIA").alias("b3"),
                                                      (pl.col("ROL") == "EVENTO").alias("evento")), e], how="horizontal")
        partes.append(b.filter(pl.col("C")))          # D, la opción B, los salientes y los reingresos son subconjuntos de C
    return pl.concat(partes, how="diagonal_relaxed")


def indicadores(ep: pl.DataFrame, anios: list[int]) -> pl.DataFrame:
    """Formato largo: anio, hospital, indicador, numerador, denominador, tasa (sin proteger: uso interno)."""
    c = pl.col
    cc = ep.filter(c("C"))
    res = cc.filter(c("anio").is_in([a for a in anios if a in ANIOS_RESULTADO]))
    partes = []

    def agrega(df: pl.DataFrame, nombre: str, num: str, den: str) -> None:
        partes.append(df.select(c("anio").cast(pl.Int32), c("hospital").cast(pl.String), pl.lit(nombre).alias("indicador"),
                                c(num).cast(pl.Float64).alias("numerador"), c(den).cast(pl.Float64).alias("denominador")))

    if res.height:
        g = res.group_by("anio", "hospital").agg(pl.len().alias("n"), c("b2").sum().alias("b2"), c("b3").sum().alias("b3"))
        agrega(g, "B2 traslado saliente", "b2", "n")
        agrega(g, "B3 hospitalización domiciliaria", "b3", "n")
        r = ep.filter(c("REINGRESO_ELEGIBLE").fill_null(False)).group_by("anio", "hospital").agg(pl.len().alias("n"), c("REINGRESO_URGENCIA_30").sum().alias("k"))
        agrega(r, "B4 reingreso de urgencia a 30 días", "k", "n")
        s = ep.filter(c("SALIENTE").fill_null(False) & c("SALIENTE_ELEGIBLE").fill_null(False)).group_by("anio", "hospital").agg(
            pl.len().alias("n"), c("SALIENTE_ENLAZADO").sum().alias("k"))
        agrega(s, "Enlace de traslados salientes a 30 días", "k", "n")
        esp = esperadas(ep.filter(c("D").fill_null(False)), "evento")
        agrega(esp, "Mortalidad estandarizada por edad y sexo (opción A)", "observadas", "esperadas")
        agrega(esp, "Volumen cohorte D", "n", "n")
        espb = esperadas(ep.filter(c("D_OPCION_B").fill_null(False)), "EVENTO_OPCION_B")
        agrega(espb, "Mortalidad estandarizada por edad y sexo (opción B)", "observadas", "esperadas")
    ci = indice_codificacion(cc, "n_dx")
    agrega(ci, "C1 exhaustividad de codificación", "obs", "esp")
    agrega(indice_codificacion(cc, "n_dx_10"), "C1 exhaustividad (10 primeras posiciones)", "obs", "esp")
    agrega(ci, "Diagnósticos secundarios por egreso", "obs", "n")
    g = cc.group_by("anio", "hospital").agg(pl.len().alias("n"), c("c2").sum().alias("c2"), c("c3").sum().alias("c3"), c("u07").sum().alias("u07"))
    agrega(g, "C2 códigos de desenlace", "c2", "n")
    agrega(g, "C3 traslados entrantes", "c3", "n")
    agrega(g, "COVID-19 (U07 en cualquier posición)", "u07", "n")
    return pl.concat(partes).with_columns((c("numerador") / c("denominador")).alias("tasa")).sort("anio", "hospital", "indicador")


def tabla_ancha(ind: pl.DataFrame, pares: pl.DataFrame, primer_anio_datos: int, volumen_minimo: int) -> pl.DataFrame:
    """Una fila por hospital y año: grupo de pares, primer año con GRD, volumen (D; C en el año sin desenlace) y la tasa de cada indicador."""
    w = ind.pivot(on="indicador", index=["anio", "hospital"], values="tasa")
    n = ind.filter(pl.col("indicador") == "Diagnósticos secundarios por egreso").select("anio", "hospital", pl.col("denominador").cast(pl.Int64).alias("n_cohorte_c"))
    d = ind.filter(pl.col("indicador") == "Volumen cohorte D").select("anio", "hospital", pl.col("denominador").cast(pl.Int64).alias("n_cohorte_d"))
    out = n.join(d, on=["anio", "hospital"], how="left").join(w.drop("Volumen cohorte D", strict=False), on=["anio", "hospital"], how="left")
    out = out.join(pares, on="hospital", how="left").with_columns(pl.col("grupo_pares").fill_null("Sin clasificar"))
    return out.with_columns(
        (pl.coalesce("n_cohorte_d", "n_cohorte_c") >= volumen_minimo).alias("cumple_volumen"),
        ((pl.col("primer_anio_grd") == pl.col("anio")) & (pl.col("primer_anio_grd") > primer_anio_datos)).fill_null(False).alias("primer_anio_con_grd"),
    ).select("anio", pl.col("hospital").alias("cod_hospital"), "grupo_pares", "primer_anio_grd", "primer_anio_con_grd", "n_cohorte_c", "n_cohorte_d",
             "cumple_volumen", *[x for x in w.columns if x not in ("anio", "hospital", "Volumen cohorte D")]).sort("anio", "cod_hospital")


def construir(anios: list[int], dir_plata: Path | str, dir_cohortes: Path | str, dir_oro: Path | str, u: Umbrales | None = None,
              ruta_pares: Path | None = None) -> dict:
    """Escribe ``hospital_anio_indicadores.parquet`` (largo) y ``hospital_anio.parquet`` (ancho) en la carpeta de Oro."""
    u = u or cargar_umbrales()
    dir_plata, dir_cohortes, dir_oro = Path(dir_plata), Path(dir_cohortes), Path(dir_oro)
    dir_oro.mkdir(parents=True, exist_ok=True)
    ep = recolectar(anios, dir_plata, dir_cohortes)
    ind = indicadores(ep, anios)
    del ep
    pares = cargar_pares(ruta_pares) if ruta_pares else cargar_pares()
    ancha = tabla_ancha(ind, pares, min(anios), int(u["volumen_minimo"]))
    ind.write_parquet(dir_oro / "hospital_anio_indicadores.parquet", compression="zstd")
    ancha.write_parquet(dir_oro / "hospital_anio.parquet", compression="zstd")
    return {"filas_largo": ind.height, "filas_ancho": ancha.height,
            "hospital_anio_cumplen_volumen": int(ancha["cumple_volumen"].sum())}


def comparar_con_fase2(ind: pl.DataFrame, ruta_fase2: Path | str, tolerancia_relativa: float = 1e-6) -> pl.DataFrame:
    """Compara numerador y denominador con ``v1_hospital_indicador.csv`` de la Fase 2 v1.0 (solo las celdas que la Fase 2 no ocultó).
    Devuelve una fila por indicador con cuántas celdas se compararon y cuántas difieren. Para uso interno: no lleva hospitales."""
    f2 = pl.read_csv(ruta_fase2, infer_schema=False).filter(pl.col("numerador").is_not_null() & (pl.col("numerador") != "")).select(
        pl.col("anio").cast(pl.Int32), pl.col("hospital"), "indicador", pl.col("numerador").cast(pl.Float64).alias("num2"),
        pl.col("denominador").cast(pl.Float64).alias("den2"))
    j = f2.join(ind.select("anio", "hospital", "indicador", pl.col("numerador").alias("num3"), pl.col("denominador").alias("den3")),
                on=["anio", "hospital", "indicador"], how="left")
    dif = lambda a, b: ((pl.col(a) - pl.col(b)).abs() > tolerancia_relativa * pl.max_horizontal(pl.col(b).abs(), pl.lit(1.0))).fill_null(True)  # noqa: E731
    j = j.with_columns((dif("num3", "num2") | dif("den3", "den2")).alias("difiere"))
    return j.group_by("indicador").agg(pl.len().alias("celdas_comparadas"), pl.col("difiere").sum().alias("celdas_distintas")).sort("indicador")
