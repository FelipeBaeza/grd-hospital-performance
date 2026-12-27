"""Fase 2, versión 1.0 (enfoque revisado): descripción de los datos que respalda la Fase 1 v1.1.

Responde a la revisión senior de la Fase 2 (04-12-2026), pasos 2 a 6 del plan. Son análisis descriptivos, sin modelo, que siguen las
reglas de la suite:

- el desenlace (tipo y fecha de alta) solo se lee en 2019 a 2023; 2024 se lee solo con propósito ``estructura`` (codificación,
  diagnósticos principales, procedencia);
- ninguna celda de 1 a 9 casos se publica: supresión primaria en ``Contexto.escribir_tabla`` y complementaria propia por grupo en la
  tabla por hospital (``complementar_por_grupo``);
- la tabla por hospital lleva el código DEIS del hospital y es de uso interno (Fase 1 v1.1, D9): no lleva nombres.

Tablas ``v1_*``:

- ``v1_cascada``: cascada de la cohorte del enfoque revisado (reglas de la enmienda 03 + exclusión de U07 principal), con la cascada
  anterior al lado para ver las diferencias.
- ``v1_mortalidad_anio``: mortalidad de la cohorte D v1 por año, con intervalo de Wilson, y tope de estadía p99 recalculado.
- ``v1_variante_traslados``: la cohorte de mortalidad con la opción A (salientes fuera, todos los entrantes dentro) y con la opción B
  (salientes enlazados con el desenlace del hospital que recibe; entrantes enlazados fuera), por año.
- ``v1_enlace_destino``: tasa de enlace a 30 días de los traslados salientes por tipo de destino y año.
- ``v1_reingreso``: factibilidad y tasa de reingreso a 30 días (todo reingreso y solo urgencias) por año y régimen.
- ``v1_codigos_desenlace``: códigos de desenlace como diagnóstico principal (I46, R57, J96, R99, Z51.5) por año, con su mortalidad.
- ``v1_u07``: egresos con COVID-19 (U07 principal y solo secundario) por año.
- ``v1_hospital_indicador`` (uso interno): una fila por año, hospital e indicador (B2, B3, B4, C1, C2, C3, U07, enlace, mortalidad
  estandarizada por edad y sexo), con numerador, denominador y tasa.
- ``v1_distribucion``: percentiles entre hospitales de cada indicador por grupo de pares y año.
- ``v1_estabilidad``: correlación de orden de cada indicador entre años consecutivos y con la mortalidad estandarizada.
- ``v1_codificacion``: crecimiento de la codificación por hospital y efecto de limitar los diagnósticos a las 10 primeras posiciones.
- ``v1_ensayo_lectura``: cuántos hospitales marcaría cada condición de lectura con el esquema v1.0 (percentiles en todos los generales)
  y con el v1.1 (percentiles dentro de cada nivel de complejidad).
- ``v1_volumen``: hospitales que cumplen el volumen mínimo con la cohorte nueva, por grupo de pares.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from . import catalogos, cohorte, elixhauser, esquema, rutas
from . import transformaciones as tr
from .contexto import Contexto
from .hospitales import TEXTO_ENTRANTE
from .revision_profesor import tope_p99

TAREA = "V1"
VOLUMEN_MINIMO = 500
MUERTES_ESPERADAS_MINIMAS = 10
VENTANA_DIAS = 30
POSICIONES_LIMITE = 10
CLAVE_Q15 = ("CIP_ENCRIPTADO", "COD_HOSPITAL", "FECHA_INGRESO", "FECHAALTA", "DIAGNOSTICO1", "FECHA_NACIMIENTO", "SEXO")
REGIMENES = ((2019, 2020), (2021, 2022, 2023, 2024))
DERIVACIONES = ("DERIV_HOSP_SERVICIO", "DERIV_HOSP_RED", "DERIV_OTROS_CENTROS", "DERIV_PRIVADA_COMPRA", "DERIV_PRIVADA_VOLUNTARIO")
ETIQUETA_DESTINO = {
    "DERIV_HOSP_SERVICIO": "Otro hospital del servicio", "DERIV_HOSP_RED": "Otro hospital de la red nacional",
    "DERIV_OTROS_CENTROS": "Otros centros (cárcel, hogar)", "DERIV_PRIVADA_COMPRA": "Institución privada (compra)",
    "DERIV_PRIVADA_VOLUNTARIO": "Institución privada (voluntaria)",
}
DESENLACE_3C = ("I46", "R57", "J96", "R99")
DESENLACE_4C = ("Z515",)
ETIQUETA_DESENLACE = {"I46": "Paro cardíaco (I46)", "R57": "Shock (R57)", "J96": "Insuficiencia respiratoria (J96)",
                      "R99": "Causas mal definidas de muerte (R99)", "Z515": "Cuidados paliativos (Z51.5)"}
RUTA_TIPOS = rutas.RAIZ_PROYECTO / "fase3_preparacion" / "config" / "tipo_establecimiento.csv"
GRUPO_PARES = {
    "general de alta complejidad": "General de alta complejidad",
    "general de mediana complejidad": "General de mediana complejidad",
    "instituto monográfico": "Instituto",
    "pediátrico": "Pediátrico",
}
ORDEN_PARES = ("General de alta complejidad", "General de mediana complejidad", "Instituto", "Pediátrico", "Sin clasificar")
GENERALES = ("General de alta complejidad", "General de mediana complejidad")

PASOS_V1 = {
    "TOTAL": ("total", "Egresos leídos"),
    "EX01": ("exclusion", "GRD no agrupable: sin código, centinela, formato inválido o MDC 99"),
    "EX02": ("exclusion", "Recién nacidos (MDC 15)"),
    "EX03": ("exclusion", "Embarazo, parto y puerperio (todo el MDC 14)"),
    "A": ("cohorte", "Cohorte A: cohorte dura"),
    "EX04": ("exclusion", "Menores de 18 años o con edad desconocida"),
    "B": ("cohorte", "Cohorte B: adultos"),
    "EX05": ("exclusion", "Actividad distinta de hospitalización"),
    "C": ("cohorte", "Cohorte C: adultos hospitalizados"),
    "EX06": ("exclusion", "Traslados salientes y altas sin desenlace conocido (la hospitalización domiciliaria cuenta como egreso vivo)"),
    "EX09": ("exclusion", "Filas repetidas por clave natural (Q15)"),
    "EX10": ("exclusion", "COVID-19 como diagnóstico principal (U07)"),
    "D": ("cohorte", "Cohorte D: modelo de mortalidad"),
    "EX07": ("exclusion", "Fallecidos"),
    "EX07b": ("exclusion", "Hospitalización domiciliaria"),
    "EX08": ("exclusion", "Sobrevivientes con estadía de 0 días o desconocida"),
    "E": ("cohorte", "Cohorte E: modelo de estadía"),
}
GRUPOS_CASCADA = (("TOTAL", ("EX01", "EX02", "EX03"), "A"), ("A", ("EX04",), "B"), ("B", ("EX05",), "C"),
                  ("C", ("EX06", "EX09", "EX10"), "D"), ("D", ("EX07", "EX07b", "EX08"), "E"))


# ------------------------------------------------------------------------------------------------------------------------- catálogo
def cargar_pares(ruta: Path = RUTA_TIPOS) -> pl.DataFrame:
    """Código DEIS -> grupo de pares (institutos y pediátricos por separado) y primer año con GRD."""
    if not Path(ruta).is_file():
        return pl.DataFrame(schema={"hospital": pl.String, "grupo": pl.String, "primer_anio_grd": pl.Int32})
    d = pl.read_csv(ruta, infer_schema=False)
    return d.select(pl.col("cod_hospital").alias("hospital"),
                    pl.col("tipo").replace_strict(GRUPO_PARES, default="Sin clasificar").alias("grupo"),
                    pl.col("primer_anio_grd").cast(pl.Int32, strict=False))


def regimen_de(anio: int) -> int:
    for i, r in enumerate(REGIMENES):
        if anio in r:
            return i
    raise ValueError(anio)


def fin_observado(regimen: int, anios_res: list[int]) -> dt.date:
    """Último día con desenlace observable del régimen (no se buscan ingresos en el año expuesto)."""
    ult = max(a for a in REGIMENES[regimen] if a in anios_res)
    return dt.date(ult, 12, 31)


# -------------------------------------------------------------------------------------------------------------------------- lectura
def _extras(ctx: Contexto, anio: int, con_res: bool, id_min: int) -> pl.DataFrame:
    cols = ["CIP_ENCRIPTADO", "FECHA_INGRESO", "DIAGNOSTICO1"] + (list(CLAVE_Q15) if con_res else [])
    df = ctx.lector.leer(anio, list(dict.fromkeys(cols)), proposito="resultado" if con_res else "estructura", tarea=TAREA)
    idc = pl.col("CIP_ENCRIPTADO").str.strip_chars()
    valido = (idc.str.contains(r"^\d+$") & (idc.str.len_chars() >= id_min) & ~esquema.es_centinela(idc)).fill_null(False)
    dx1 = esquema.normalizar_cie10(pl.col("DIAGNOSTICO1"))
    out = [pl.when(valido).then(idc.cast(pl.Int64, strict=False)).alias("id_num"), tr.a_fecha(pl.col("FECHA_INGRESO")).alias("ing"),
           dx1.str.slice(0, 4).alias("dx4")]
    if con_res:
        out += [tr.a_fecha(pl.col("FECHAALTA")).alias("alta"), (pl.struct(list(CLAVE_Q15)).is_first_distinct().not_() & valido).alias("q15_sobrante")]
    return df.select(out)


def _diagnosticos(ctx: Contexto, anio: int) -> pl.DataFrame:
    """U07 en un diagnóstico secundario y número de diagnósticos secundarios informados (todos y en las 10 primeras posiciones)."""
    dx = ctx.lector.leer(anio, list(esquema.DIAG_SEC), proposito="estructura", tarea=TAREA)
    inf = [(pl.col(c).is_not_null() & (pl.col(c).str.strip_chars() != "") & ~esquema.es_centinela(pl.col(c))).fill_null(False) for c in dx.columns]
    out = dx.select(
        pl.any_horizontal([esquema.normalizar_cie10(pl.col(c)).str.starts_with("U07").fill_null(False) for c in dx.columns]).alias("u07_sec"),
        pl.sum_horizontal([x.cast(pl.Int32) for x in inf]).alias("n_dx"),
        pl.sum_horizontal([x.cast(pl.Int32) for x in inf[:POSICIONES_LIMITE]]).alias("n_dx_10"),
    )
    del dx
    return out


def marcar_v1(b: pl.DataFrame, edad_adulto: int, con_res: bool) -> pl.DataFrame:
    """Marcas de la cohorte del enfoque revisado. Necesita ``ex01``, ``mdc``, ``edad``, ``actividad``, ``cat3``, ``dx4`` y, con desenlace,
    ``codigo_alta``, ``rol``, ``estancia``, ``q15_sobrante``."""
    c, f = pl.col, (lambda e: e.fill_null(False))
    b = b.with_columns(f(~c("ex01") & (c("mdc") == "15")).alias("v_ex02"), f(~c("ex01") & (c("mdc") == "14")).alias("v_ex03"),
                       f(c("cat3") == "U07").alias("u07p"))
    b = b.with_columns((~(c("ex01") | c("v_ex02") | c("v_ex03"))).alias("vA"))
    b = b.with_columns(f(c("vA") & (c("edad") >= edad_adulto)).alias("vB"))
    b = b.with_columns(f(c("vB") & (c("actividad") == cohorte.ACTIVIDAD_HOSP)).alias("vC"),
                       f(c("cat3").is_in(list(DESENLACE_3C)) | c("dx4").is_in(list(DESENLACE_4C))).alias("desenlace"),
                       pl.when(c("dx4") == "Z515").then(pl.lit("Z515")).when(c("cat3").is_in(list(DESENLACE_3C))).then(c("cat3")).alias("cod_desenlace"))
    if not con_res:
        return b
    hd = f(c("codigo_alta") == "HOSP_DOMICILIARIA")
    rol = pl.when(hd).then(pl.lit("NO_EVENTO")).otherwise(c("rol"))
    b = b.with_columns(rol.alias("rol_v1"), hd.alias("hd"), f(c("codigo_alta").is_in(list(DERIVACIONES))).alias("deriv"))
    b = b.with_columns(f(c("rol_v1").is_in(["EVENTO", "NO_EVENTO"])).alias("conocido_v1"))
    b = b.with_columns((c("vC") & ~c("conocido_v1")).alias("v_ex06"))
    b = b.with_columns(f(c("vC") & c("conocido_v1") & c("q15_sobrante")).alias("v_ex09"))
    b = b.with_columns(f(c("vC") & c("conocido_v1") & ~c("q15_sobrante") & c("u07p")).alias("v_ex10"))
    b = b.with_columns(f(c("vC") & c("conocido_v1") & ~c("q15_sobrante") & ~c("u07p")).alias("vD"))
    b = b.with_columns(f(c("vD") & (c("rol_v1") == "EVENTO")).alias("v_ex07"))
    b = b.with_columns(f(c("vD") & ~c("v_ex07") & c("hd")).alias("v_ex07b"))
    b = b.with_columns(f(c("vD") & ~c("v_ex07") & ~c("hd") & ~f(c("estancia") > 0)).alias("v_ex08"),
                       f(c("vD") & ~c("v_ex07") & ~c("hd") & (c("estancia") > 0)).alias("vE"))
    return b


def leer_anio(ctx: Contexto, anio: int, cat: catalogos.Catalogos, e, e3) -> pl.DataFrame:
    """Base tipada de un año con las marcas de la cohorte anterior (para comparar), el diagnóstico de 3 caracteres y el traslado entrante.
    Igual que ``revision_profesor.leer_anio`` pero registra los accesos con la tarea de este módulo."""
    con_res = anio in set(ctx.umbrales.particion["anios_resultado"])
    cols = list(cohorte.COLS_BASE) + ["COD_HOSPITAL"] + (list(cohorte.COLS_RESULTADO) if con_res else [])
    df = ctx.lector.leer(anio, cols, proposito="resultado" if con_res else "estructura", tarea=TAREA)
    cat3 = df.select(esquema.normalizar_cie10(pl.col("DIAGNOSTICO1")).str.slice(0, 3).alias("cat3"))
    base = cohorte.tipar(df, anio, cat, ctx.umbrales).hstack(cat3)
    del df
    dx = ctx.lector.leer(anio, list(esquema.DIAG_SEC), proposito="estructura", tarea=TAREA)
    base = cohorte.agregar_comorbilidad(base, dx, e, e3)
    del dx
    base = cohorte.marcar(base, int(ctx.umbrales["edad_adulto"]))
    if con_res:
        codigo = pl.col("etiqueta_roles").replace_strict(cohorte.CODIGO_TIPOALTA, default=None, return_dtype=pl.String)
        base = base.with_columns(codigo.alias("codigo_alta"))
    return base.with_columns(pl.col("procedencia").str.to_uppercase().str.contains(TEXTO_ENTRANTE).fill_null(False).alias("entrante"))


def recolectar(ctx: Contexto, cat: catalogos.Catalogos | None = None) -> pl.DataFrame:
    """Una fila por egreso con lo mínimo para todas las tablas (todas las columnas son agregables; nada se escribe por fila)."""
    cat = cat or catalogos.cargar_catalogos()
    e, e3 = elixhauser.cargar(), elixhauser.cargar(solo_3c=True)
    u = ctx.umbrales
    anios_res = set(u.particion["anios_resultado"])
    edad_adulto, id_min = int(u["edad_adulto"]), int(u["id_largo_minimo"])
    partes = []
    for anio in ctx.fuente.anios():
        con_res = anio in anios_res
        b = leer_anio(ctx, anio, cat, e, e3)
        b = b.hstack(_extras(ctx, anio, con_res, id_min)).hstack(_diagnosticos(ctx, anio))
        b = marcar_v1(b, edad_adulto, con_res)
        keep = ["anio", "hospital", "edad", "sexo", "tipo_ingreso", "cat3", "dx4", "C", "entrante", "id_num", "ing", "n_dx", "n_dx_10",
                "u07p", "u07_sec", "desenlace", "cod_desenlace", "ex01", "v_ex02", "v_ex03", "vA", "vB", "vC", "actividad"]
        if con_res:
            keep += ["D", "E", "alta", "codigo_alta", "rol_v1", "hd", "deriv", "estancia", "q15_sobrante", "v_ex06", "v_ex09", "v_ex10", "vD",
                     "v_ex07", "v_ex07b", "v_ex08", "vE"]
        b = b.with_columns(pl.col("anio").cast(pl.Int32), (pl.col("tipo_ingreso") == "URGENCIA").fill_null(False).alias("urgencia"))
        keep.append("urgencia")
        partes.append(b.select(keep).with_columns([pl.col(x).cast(pl.Categorical) for x in ("hospital", "sexo", "cat3", "dx4", "cod_desenlace")
                                                   + (("codigo_alta", "rol_v1") if con_res else ())]))
        del b
    return pl.concat(partes, how="diagonal_relaxed").with_row_index("idx")


# --------------------------------------------------------------------------------------------------------------------------- enlaces
def enlazar_salientes(ep: pl.DataFrame, anios_res: list[int], ventana: int = VENTANA_DIAS) -> pl.DataFrame:
    """Para cada traslado saliente de un adulto hospitalizado (cohorte C v1): ¿hay un ingreso en otro hospital dentro de ``ventana`` días, dentro del
    mismo régimen de identificadores? Devuelve ``idx`` del saliente, ``elegible``, ``enlazado``, ``idx_dest`` (el ingreso más cercano) y el desenlace
    del hospital que recibe (``rol_dest``). No se buscan ingresos del año expuesto."""
    c = pl.col
    res = ep.filter(c("anio").is_in(anios_res))
    sal = res.filter(c("vC") & c("deriv")).select("idx", "anio", "id_num", "alta", "hospital", "codigo_alta")
    sal = sal.with_columns(c("anio").map_elements(regimen_de, return_dtype=pl.Int32).alias("reg"))
    dest = res.filter(c("id_num").is_not_null() & c("ing").is_not_null()).select(
        c("idx").alias("idx_dest"), "id_num", c("ing").alias("ing_d"), c("hospital").alias("hosp_d"), c("rol_v1").alias("rol_dest"),
        c("anio").map_elements(regimen_de, return_dtype=pl.Int32).alias("reg"))
    pares = (sal.filter(c("id_num").is_not_null() & c("alta").is_not_null()).join(dest, on=["id_num", "reg"])
             .with_columns((c("ing_d") - c("alta")).dt.total_days().alias("delta"))
             .filter((c("delta") >= 0) & (c("delta") <= ventana) & (c("hospital").cast(pl.String) != c("hosp_d").cast(pl.String))))
    mejor = pares.sort(["idx", "delta", "idx_dest"]).group_by("idx", maintain_order=True).first().select("idx", "idx_dest", "delta", "rol_dest")
    fines = {i: fin_observado(i, anios_res) for i in range(len(REGIMENES))}
    out = sal.join(mejor, on="idx", how="left").with_columns(
        c("reg").replace_strict(fines, return_dtype=pl.Date).alias("_fin"))
    return out.with_columns(
        (c("id_num").is_not_null() & c("alta").is_not_null() & (c("alta").dt.offset_by(f"{ventana}d") <= c("_fin"))).fill_null(False).alias("elegible"),
        c("idx_dest").is_not_null().alias("enlazado")).drop("_fin")


def enlazar_entrantes(ep: pl.DataFrame, anios_res: list[int], ventana: int = VENTANA_DIAS) -> pl.Series:
    """``idx`` de los traslados entrantes (cohorte C v1) que se enlazan con un traslado saliente previo de otro hospital dentro de ``ventana`` días."""
    c = pl.col
    res = ep.filter(c("anio").is_in(anios_res))
    ent = res.filter(c("vC") & c("entrante") & c("id_num").is_not_null() & c("ing").is_not_null()).select(
        "idx", "id_num", "ing", "hospital", c("anio").map_elements(regimen_de, return_dtype=pl.Int32).alias("reg"))
    previos = res.filter(c("deriv") & c("id_num").is_not_null() & c("alta").is_not_null()).select(
        "id_num", c("alta").alias("alta_p"), c("hospital").alias("hosp_p"), c("anio").map_elements(regimen_de, return_dtype=pl.Int32).alias("reg"))
    j = (ent.join(previos, on=["id_num", "reg"]).with_columns((c("ing") - c("alta_p")).dt.total_days().alias("delta"))
         .filter((c("delta") >= 0) & (c("delta") <= ventana) & (c("hospital").cast(pl.String) != c("hosp_p").cast(pl.String))))
    return j["idx"].unique()


def reingresos(ep: pl.DataFrame, anios_res: list[int], ventana: int = VENTANA_DIAS) -> pl.DataFrame:
    """Egresos vivos de la cohorte D v1 con su elegibilidad (ventana completa dentro del régimen observado) y si la siguiente hospitalización del mismo
    paciente (en cualquier hospital con GRD, desde el día siguiente al alta) ocurre dentro de ``ventana`` días; también si fue de urgencia.
    Se usa un cruce ordenado por fecha (el primer ingreso posterior), que no multiplica filas en pacientes con muchos egresos."""
    c = pl.col
    res = ep.filter(c("anio").is_in(anios_res))
    reg = c("anio").map_elements(regimen_de, return_dtype=pl.Int32).alias("reg")
    idx_ep = res.filter(c("vD") & (c("rol_v1") == "NO_EVENTO")).select("idx", "anio", "hospital", "id_num", "alta", reg)
    sig = (res.filter(c("id_num").is_not_null() & c("ing").is_not_null() & (c("actividad") == cohorte.ACTIVIDAD_HOSP))
           .select("id_num", reg, c("ing").alias("ing_s"), c("urgencia").alias("urg_s")).sort("ing_s"))
    izq = idx_ep.filter(c("id_num").is_not_null() & c("alta").is_not_null()).select("idx", "id_num", "reg", "alta").sort("alta")
    j = izq.join_asof(sig, left_on="alta", right_on="ing_s", by=["id_num", "reg"], strategy="forward", allow_exact_matches=False,
                      check_sortedness=False)
    j = j.select("idx", ((c("ing_s") - c("alta")).dt.total_days() <= ventana).fill_null(False).alias("reingreso"),
                 (((c("ing_s") - c("alta")).dt.total_days() <= ventana) & c("urg_s")).fill_null(False).alias("reingreso_urgencia"))
    fines = {i: fin_observado(i, anios_res) for i in range(len(REGIMENES))}
    out = idx_ep.join(j, on="idx", how="left").with_columns(c("reg").replace_strict(fines, return_dtype=pl.Date).alias("_fin"))
    return out.select("idx", "anio", "hospital", "reg",
                      (c("id_num").is_not_null() & c("alta").is_not_null() & (c("alta").dt.offset_by(f"{ventana}d") <= c("_fin"))).fill_null(False).alias("elegible"),
                      c("reingreso").fill_null(False), c("reingreso_urgencia").fill_null(False))


# --------------------------------------------------------------------------------------------------------------------- estandarización
def esperadas_edad_sexo(d: pl.DataFrame, k: str = "evento_v1") -> pl.DataFrame:
    """Muertes esperadas por hospital y año por estandarización indirecta (tasa nacional del año por grupo de edad y sexo)."""
    g = d.with_columns(cohorte._grupo_edad_expr().alias("ge"))
    tasa = g.group_by("anio", "ge", "sexo").agg((pl.col(k).sum() / pl.len()).alias("_t"))
    return g.join(tasa, on=["anio", "ge", "sexo"]).group_by("anio", "hospital").agg(
        pl.len().alias("n"), pl.col(k).sum().alias("observadas"), pl.col("_t").sum().alias("esperadas"))


def indice_codificacion(cc: pl.DataFrame, col: str = "n_dx") -> pl.DataFrame:
    """C1: diagnósticos secundarios observados sobre esperados por hospital y año. Esperado = media nacional del año en el mismo diagnóstico
    principal (3 caracteres), grupo de edad y sexo."""
    g = cc.with_columns(cohorte._grupo_edad_expr().alias("ge"))
    m = g.group_by("anio", "cat3", "ge", "sexo").agg(pl.col(col).mean().alias("_m"))
    return g.join(m, on=["anio", "cat3", "ge", "sexo"], nulls_equal=True).group_by("anio", "hospital").agg(
        pl.len().alias("n"), pl.col(col).sum().alias("obs"), pl.col("_m").sum().alias("esp"), pl.col(col).mean().alias("media"))


def poisson_ic(k: np.ndarray, e: np.ndarray, conf: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Intervalo exacto de Poisson de la razón observadas/esperadas."""
    a = (1 - conf) / 2
    lo = np.where(k > 0, stats.chi2.ppf(a, 2 * k) / 2, 0.0) / e
    hi = stats.chi2.ppf(1 - a, 2 * (k + 1)) / 2 / e
    return lo, hi


# ------------------------------------------------------------------------------------------------------------------------- protección
def complementar_por_grupo(df: pl.DataFrame, grupo: list[str], col_n: str, minimo: int, extra_nulas: list[str]) -> pl.DataFrame:
    """Supresión primaria (1 a minimo-1) y complementaria: si en un grupo queda una sola celda oculta, se oculta también la menor de las demás
    celdas positivas. Anula además ``extra_nulas`` en las filas ocultas. Así la suma del grupo no permite despejar la celda pequeña."""
    d = df.with_row_index("_r")
    # una celda ya oculta (nula) cuenta como oculta: así una segunda pasada con otra agrupación respeta la primera
    peq = ((pl.col(col_n) >= 1) & (pl.col(col_n) < minimo)).fill_null(True)
    d = d.with_columns(peq.alias("_o"))
    ocultas = set(d.filter(pl.col("_o"))["_r"].to_list())
    for _, sub in d.group_by(grupo):
        n_o = int(sub["_o"].sum())
        if n_o == 1 and sub.height > 1:
            cand = sub.filter(~pl.col("_o") & (pl.col(col_n) > 0)).sort([col_n, "_r"])
            if cand.height:
                ocultas.add(int(cand["_r"][0]))
    m = pl.col("_r").is_in(sorted(ocultas))
    return d.with_columns([pl.when(m).then(None).otherwise(pl.col(x)).alias(x) for x in [col_n, *extra_nulas]]).drop("_r", "_o")


# ---------------------------------------------------------------------------------------------------------------------------- tablas
def tabla_cascada(ep: pl.DataFrame, anios_res: list[int]) -> pl.DataFrame:
    c = pl.col
    filas = []
    periodos = [(str(a), [a]) for a in anios_res] + [(f"{anios_res[0]}-{anios_res[-1]}", anios_res)]
    for p, anios in periodos:
        s = ep.filter(c("anio").is_in(anios))
        n = {"TOTAL": s.height, "EX01": int(s["ex01"].sum()), "EX02": int(s["v_ex02"].sum()), "EX03": int(s["v_ex03"].sum()), "A": int(s["vA"].sum()),
             "EX04": int((s["vA"] & ~s["vB"]).sum()), "B": int(s["vB"].sum()), "EX05": int((s["vB"] & ~s["vC"]).sum()), "C": int(s["vC"].sum()),
             "EX06": int(s["v_ex06"].sum()), "EX09": int(s["v_ex09"].sum()), "EX10": int(s["v_ex10"].sum()), "D": int(s["vD"].sum()),
             "EX07": int(s["v_ex07"].sum()), "EX07b": int(s["v_ex07b"].sum()), "EX08": int(s["v_ex08"].sum()), "E": int(s["vE"].sum())}
        ant = {"C": int(s["C"].sum()), "D": int(s["D"].sum()), "E": int(s["E"].sum())}
        for paso, (tipo, desc) in PASOS_V1.items():
            filas.append({"periodo": p, "paso": paso, "tipo": tipo, "descripcion": desc, "n": n[paso], "prop_total": n[paso] / n["TOTAL"],
                          "n_version_anterior": ant.get(paso)})
    t = pl.DataFrame(filas)
    # complementaria: entre dos cohortes publicadas, ningún paso puede quedar como el único oculto
    out = []
    for p in t["periodo"].unique(maintain_order=True).to_list():
        s = t.filter(c("periodo") == p)
        ocultos = set()
        for _, pasos, _ in GRUPOS_CASCADA:
            g = s.filter(c("paso").is_in(list(pasos)))
            peq = g.filter((c("n") >= 1) & (c("n") < 10))["paso"].to_list()
            ocultos |= set(peq)
            if len(peq) == 1:
                resto = g.filter(~c("paso").is_in(peq) & (c("n") > 0)).sort("n")
                if resto.height:
                    ocultos.add(resto["paso"][0])
                else:
                    raise ValueError(f"cascada {p}: un paso pequeño sin otro paso con el que protegerlo")
        out.append(s.with_columns(pl.when(c("paso").is_in(sorted(ocultos))).then(None).otherwise(c("n")).alias("n"),
                                  pl.when(c("paso").is_in(sorted(ocultos))).then(None).otherwise(c("prop_total")).alias("prop_total")))
    return pl.concat(out)


def tabla_mortalidad(ep: pl.DataFrame, anios_res: list[int], z: float) -> pl.DataFrame:
    d = ep.filter(pl.col("vD") & pl.col("anio").is_in(anios_res))
    t = d.group_by("anio").agg(pl.len().alias("n_d"), (pl.col("rol_v1") == "EVENTO").sum().alias("n_fallecidos"),
                               pl.col("D").sum().alias("_d_ant")).sort("anio")
    ant = ep.filter(pl.col("D") & pl.col("anio").is_in(anios_res)).group_by("anio").agg(
        pl.len().alias("n_d_anterior"), (pl.col("rol_v1") == "EVENTO").sum().alias("n_fallecidos_anterior"))
    t = t.drop("_d_ant").join(ant, on="anio").with_columns((pl.col("n_fallecidos") / pl.col("n_d")).alias("mortalidad"),
                                                          (pl.col("n_fallecidos_anterior") / pl.col("n_d_anterior")).alias("mortalidad_anterior"))
    return cohorte.con_wilson(t, "n_fallecidos", "n_d", "", z)


def tabla_variante_traslados(ep: pl.DataFrame, sal: pl.DataFrame, ent_enl: pl.Series, anios_res: list[int]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Opción A (v1.0): salientes fuera, todos los entrantes dentro. Opción B (decisión 13 aprobada el 02-11-2026): los salientes enlazados se quedan
    con el desenlace del hospital que recibe (si ese desenlace se conoce) y los entrantes enlazados salen. Devuelve la tabla por año y la base por
    egreso de la opción B (hospital, anio, evento) para la tabla por hospital."""
    c = pl.col
    a = ep.filter(c("vD")).select("idx", "anio", "hospital", "edad", "sexo", (c("rol_v1") == "EVENTO").alias("evento_v1"), "entrante")
    a = a.with_columns(c("idx").is_in(ent_enl.implode()).alias("ent_enl"))
    s_ok = sal.filter(c("enlazado") & c("rol_dest").cast(pl.String).is_in(["EVENTO", "NO_EVENTO"]))
    base_s = ep.filter(c("idx").is_in(s_ok["idx"].implode()) & ~c("q15_sobrante") & ~c("u07p")).select("idx", "anio", "hospital", "edad", "sexo")
    base_s = base_s.join(s_ok.select("idx", (c("rol_dest").cast(pl.String) == "EVENTO").alias("evento_v1")), on="idx")
    b = pl.concat([a.filter(~c("ent_enl")).select("idx", "anio", "hospital", "edad", "sexo", "evento_v1"),
                   base_s.select("idx", "anio", "hospital", "edad", "sexo", "evento_v1")], how="vertical_relaxed")
    filas = []
    for anio in anios_res + [None]:
        fa = a if anio is None else a.filter(c("anio") == anio)
        fb = b if anio is None else b.filter(c("anio") == anio)
        fs = sal if anio is None else sal.filter(c("anio") == anio)
        fso = s_ok if anio is None else s_ok.filter(c("anio") == anio)
        filas.append({"periodo": f"{anios_res[0]}-{anios_res[-1]}" if anio is None else str(anio),
                      "n_d_opcion_a": fa.height, "fallecidos_opcion_a": int(fa["evento_v1"].sum()),
                      "entrantes_enlazados": int(fa["ent_enl"].sum()), "fallecidos_entrantes_enlazados": int((fa["ent_enl"] & fa["evento_v1"]).sum()),
                      "salientes": fs.height, "salientes_enlazados_con_desenlace": fso.height,
                      "fallecidos_salientes_enlazados": int((fso["rol_dest"].cast(pl.String) == "EVENTO").sum()),
                      "n_d_opcion_b": fb.height, "fallecidos_opcion_b": int(fb["evento_v1"].sum())})
    t = pl.DataFrame(filas).with_columns((c("fallecidos_opcion_a") / c("n_d_opcion_a")).alias("mortalidad_opcion_a"),
                                         (c("fallecidos_opcion_b") / c("n_d_opcion_b")).alias("mortalidad_opcion_b"))
    return t, b


def tabla_enlace_destino(sal: pl.DataFrame, anios_res: list[int], z: float) -> pl.DataFrame:
    c = pl.col
    s = sal.with_columns(c("codigo_alta").cast(pl.String).replace_strict(ETIQUETA_DESTINO, default="Otro").alias("destino"))
    filas = []
    for anio in anios_res + [None]:
        sub = s if anio is None else s.filter(c("anio") == anio)
        for dest in [*ETIQUETA_DESTINO.values(), "Todos"]:
            g = sub if dest == "Todos" else sub.filter(c("destino") == dest)
            el = g.filter(c("elegible"))
            filas.append({"periodo": f"{anios_res[0]}-{anios_res[-1]}" if anio is None else str(anio), "destino": dest, "n_salientes": g.height,
                          "n_elegibles": el.height, "n_enlazados": int(el["enlazado"].sum()),
                          "n_enlazados_fallecen": int((el["enlazado"] & (el["rol_dest"].cast(pl.String) == "EVENTO")).sum())})
    t = pl.DataFrame(filas).with_columns((c("n_enlazados") / c("n_elegibles")).alias("tasa_enlace"))
    return cohorte.con_wilson(t, "n_enlazados", "n_elegibles", "", z)


def tabla_reingreso(rein: pl.DataFrame, anios_res: list[int], z: float) -> pl.DataFrame:
    c = pl.col
    filas = []
    for anio in anios_res:
        g = rein.filter(c("anio") == anio)
        el = g.filter(c("elegible"))
        filas.append({"anio": anio, "regimen": "2019-2020" if anio <= 2020 else "2021-2024", "n_vivos": g.height, "n_elegibles": el.height,
                      "n_reingreso": int(el["reingreso"].sum()), "n_reingreso_urgencia": int(el["reingreso_urgencia"].sum())})
    t = pl.DataFrame(filas).with_columns((c("n_elegibles") / c("n_vivos")).alias("prop_elegibles"), (c("n_reingreso") / c("n_elegibles")).alias("tasa_reingreso"),
                                         (c("n_reingreso_urgencia") / c("n_elegibles")).alias("tasa_reingreso_urgencia"))
    return cohorte.con_wilson(t, "n_reingreso_urgencia", "n_elegibles", "", z)


def tabla_desenlace(ep: pl.DataFrame, anios_res: list[int]) -> pl.DataFrame:
    c = pl.col
    cc = ep.filter(c("vC"))
    filas = []
    for anio in sorted(cc["anio"].unique().to_list()):
        s = cc.filter(c("anio") == anio)
        con_res = anio in anios_res
        for cod in [*DESENLACE_3C, *DESENLACE_4C, "Todos"]:
            g = s.filter(c("desenlace")) if cod == "Todos" else s.filter(c("cod_desenlace").cast(pl.String) == cod)
            f = {"anio": anio, "codigo": ETIQUETA_DESENLACE.get(cod, "Todos los códigos de desenlace"), "n_c": g.height, "prop_c": g.height / s.height}
            if con_res:
                d = g.filter(c("conocido_v1")) if "conocido_v1" in g.columns else g.filter(c("rol_v1").cast(pl.String).is_in(["EVENTO", "NO_EVENTO"]))
                f |= {"n_desenlace_conocido": d.height, "n_fallecidos": int((d["rol_v1"].cast(pl.String) == "EVENTO").sum())}
            filas.append(f)
    t = pl.DataFrame(filas, infer_schema_length=None)
    return t.with_columns((c("n_fallecidos") / c("n_desenlace_conocido")).alias("mortalidad"))


def tabla_u07(ep: pl.DataFrame) -> pl.DataFrame:
    c = pl.col
    return (ep.filter(c("vC")).group_by("anio").agg(pl.len().alias("n_c"), c("u07p").sum().alias("n_u07_principal"),
                                                     (~c("u07p") & c("u07_sec")).sum().alias("n_u07_solo_secundario"))
            .sort("anio").with_columns((c("n_u07_principal") / c("n_c")).alias("prop_u07_principal"),
                                       (c("n_u07_solo_secundario") / c("n_c")).alias("prop_u07_solo_secundario")))


def indicadores_hospital(ep: pl.DataFrame, sal: pl.DataFrame, rein: pl.DataFrame, b_opcion_b: pl.DataFrame, anios_res: list[int]) -> pl.DataFrame:
    """Formato largo: anio, hospital, indicador, numerador, denominador, tasa. Sin proteger (la protección se aplica al escribir)."""
    c = pl.col
    cc = ep.filter(c("vC"))
    partes = []

    def agrega(df: pl.DataFrame, nombre: str, num: str, den: str) -> None:
        partes.append(df.select("anio", c("hospital").cast(pl.String), pl.lit(nombre).alias("indicador"),
                                c(num).cast(pl.Float64).alias("numerador"), c(den).cast(pl.Float64).alias("denominador")))

    res = cc.filter(c("anio").is_in(anios_res))
    g = res.group_by("anio", "hospital").agg(pl.len().alias("n"), c("deriv").sum().alias("b2"), c("hd").sum().alias("b3"))
    agrega(g, "B2 traslado saliente", "b2", "n")
    agrega(g, "B3 hospitalización domiciliaria", "b3", "n")
    r = rein.filter(c("elegible")).group_by("anio", "hospital").agg(pl.len().alias("n"), c("reingreso_urgencia").sum().alias("k"))
    agrega(r, "B4 reingreso de urgencia a 30 días", "k", "n")
    ci = indice_codificacion(cc)
    agrega(ci, "C1 exhaustividad de codificación", "obs", "esp")
    ci10 = indice_codificacion(cc, "n_dx_10")
    agrega(ci10, "C1 exhaustividad (10 primeras posiciones)", "obs", "esp")
    agrega(ci.with_columns(c("obs").alias("suma")), "Diagnósticos secundarios por egreso", "suma", "n")
    g = cc.group_by("anio", "hospital").agg(pl.len().alias("n"), c("desenlace").sum().alias("c2"), c("entrante").sum().alias("c3"),
                                           (c("u07p") | c("u07_sec")).sum().alias("u07"))
    agrega(g, "C2 códigos de desenlace", "c2", "n")
    agrega(g, "C3 traslados entrantes", "c3", "n")
    agrega(g, "COVID-19 (U07 en cualquier posición)", "u07", "n")
    s = sal.filter(c("elegible")).group_by("anio", "hospital").agg(pl.len().alias("n"), c("enlazado").sum().alias("k"))
    agrega(s, "Enlace de traslados salientes a 30 días", "k", "n")
    d = ep.filter(c("vD")).with_columns((c("rol_v1") == "EVENTO").alias("evento_v1"))
    esp = esperadas_edad_sexo(d)
    agrega(esp, "Mortalidad estandarizada por edad y sexo (opción A)", "observadas", "esperadas")
    agrega(esp, "Volumen cohorte D", "n", "n")
    espb = esperadas_edad_sexo(b_opcion_b)
    agrega(espb, "Mortalidad estandarizada por edad y sexo (opción B)", "observadas", "esperadas")
    t = pl.concat(partes).with_columns((c("numerador") / c("denominador")).alias("tasa"))
    return t.sort("anio", "hospital", "indicador")


def _pivot(ind: pl.DataFrame) -> pl.DataFrame:
    return ind.pivot(on="indicador", index=["anio", "hospital"], values="tasa")


def _con_pares(df: pl.DataFrame, pares: pl.DataFrame) -> pl.DataFrame:
    return df.join(pares, on="hospital", how="left").with_columns(pl.col("grupo").fill_null("Sin clasificar"))


def _cuantiles(v: np.ndarray) -> dict[str, float | None]:
    v = v[~np.isnan(v)]
    if v.size == 0:
        return {k: None for k in ("p10", "p25", "mediana", "p75", "p90", "minimo", "maximo")}
    q = np.percentile(v, [10, 25, 50, 75, 90])
    return dict(zip(("p10", "p25", "mediana", "p75", "p90"), map(float, q))) | {"minimo": float(v.min()), "maximo": float(v.max())}


def grandes(ind: pl.DataFrame) -> pl.DataFrame:
    """Hospital-año con al menos VOLUMEN_MINIMO egresos en la cohorte D v1 (años con desenlace) o en la cohorte C v1 (año sin desenlace)."""
    d = ind.filter(pl.col("indicador") == "Volumen cohorte D").select("anio", "hospital", pl.col("denominador").alias("_d"))
    cc = ind.filter(pl.col("indicador") == "Diagnósticos secundarios por egreso").select("anio", "hospital", pl.col("denominador").alias("_c"))
    vol = cc.join(d, on=["anio", "hospital"], how="left").with_columns(pl.coalesce("_d", "_c").alias("_n"))
    return vol.filter(pl.col("_n") >= VOLUMEN_MINIMO).select("anio", "hospital")


def tabla_distribucion(ind: pl.DataFrame, pares: pl.DataFrame) -> pl.DataFrame:
    w = _con_pares(_pivot(ind).join(grandes(ind), on=["anio", "hospital"]), pares)
    filas = []
    indicadores = [x for x in w.columns if x not in ("anio", "hospital", "grupo", "primer_anio_grd") and x != "Volumen cohorte D"]
    for anio in sorted(w["anio"].unique().to_list()):
        for grupo in ("Todos los generales", *ORDEN_PARES):
            s = w.filter(pl.col("anio") == anio)
            s = s.filter(pl.col("grupo").is_in(GENERALES)) if grupo == "Todos los generales" else s.filter(pl.col("grupo") == grupo)
            if s.is_empty():
                continue
            for x in indicadores:
                v = s[x].cast(pl.Float64).to_numpy()
                if np.isnan(v).all():
                    continue
                filas.append({"anio": anio, "grupo": grupo, "indicador": x, "n_hospitales": int((~np.isnan(v)).sum())} | _cuantiles(v))
    return pl.DataFrame(filas)


def _spearman(a: np.ndarray, b: np.ndarray) -> tuple[float | None, int]:
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 5 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return None, int(ok.sum())
    return float(stats.spearmanr(a[ok], b[ok]).statistic), int(ok.sum())


def tabla_estabilidad(ind: pl.DataFrame, pares: pl.DataFrame) -> pl.DataFrame:
    w = _con_pares(_pivot(ind).join(grandes(ind), on=["anio", "hospital"]), pares).filter(pl.col("grupo").is_in(GENERALES))
    smr = "Mortalidad estandarizada por edad y sexo (opción A)"
    indicadores = [x for x in w.columns if x not in ("anio", "hospital", "grupo", "primer_anio_grd", "Volumen cohorte D")]
    anios = sorted(w["anio"].unique().to_list())
    filas = []
    for x in indicadores:
        for a0, a1 in zip(anios, anios[1:]):
            j = w.filter(pl.col("anio") == a0).select("hospital", pl.col(x).alias("v0")).join(
                w.filter(pl.col("anio") == a1).select("hospital", pl.col(x).alias("v1")), on="hospital")
            r, n = _spearman(j["v0"].cast(pl.Float64).to_numpy(), j["v1"].cast(pl.Float64).to_numpy())
            filas.append({"indicador": x, "comparacion": f"{a0} con {a1}", "tipo": "entre años", "n_hospitales": n, "rho_spearman": r})
        if x != smr and smr in w.columns:
            for a in anios:
                s = w.filter(pl.col("anio") == a)
                r, n = _spearman(s[x].cast(pl.Float64).to_numpy(), s[smr].cast(pl.Float64).to_numpy())
                if n:
                    filas.append({"indicador": x, "comparacion": f"con la mortalidad estandarizada, {a}", "tipo": "con mortalidad", "n_hospitales": n, "rho_spearman": r})
    return pl.DataFrame(filas)


def tabla_codificacion(ind: pl.DataFrame, pares: pl.DataFrame) -> pl.DataFrame:
    """Cambio relativo de los diagnósticos secundarios por egreso por hospital entre pares de años, y dispersión entre hospitales con todas las
    posiciones y con las 10 primeras (razón p90/p10)."""
    w = _con_pares(_pivot(ind).join(grandes(ind), on=["anio", "hospital"]), pares).filter(pl.col("grupo").is_in(GENERALES))
    x, x10 = "Diagnósticos secundarios por egreso", "C1 exhaustividad (10 primeras posiciones)"
    anios = sorted(w["anio"].unique().to_list())
    filas = []
    pares_anios = [(anios[0], a) for a in anios[1:]] + list(zip(anios, anios[1:]))
    for a0, a1 in dict.fromkeys(pares_anios):
        j = w.filter(pl.col("anio") == a0).select("hospital", pl.col(x).alias("v0")).join(
            w.filter(pl.col("anio") == a1).select("hospital", pl.col(x).alias("v1")), on="hospital")
        ch = (j["v1"] / j["v0"] - 1).cast(pl.Float64).to_numpy()
        filas.append({"medida": "cambio relativo de los diagnósticos secundarios por egreso", "comparacion": f"{a0} a {a1}",
                      "n_hospitales": int((~np.isnan(ch)).sum())} | _cuantiles(ch))
    for a in anios:
        s = w.filter(pl.col("anio") == a)
        for nom, col in (("C1 con todas las posiciones", "C1 exhaustividad de codificación"), ("C1 con las 10 primeras posiciones", x10)):
            if col not in s.columns:
                continue
            v = s[col].cast(pl.Float64).to_numpy()
            q = _cuantiles(v)
            filas.append({"medida": nom, "comparacion": str(a), "n_hospitales": int((~np.isnan(v)).sum())} | q
                         | {"razon_p90_p10": (q["p90"] / q["p10"]) if q["p10"] else None})
    return pl.DataFrame(filas, infer_schema_length=None)


CONDICIONES = (
    ("bajo", "B2 traslado saliente", "alto", "alta anticipada"),
    ("bajo", "B3 hospitalización domiciliaria", "alto", "alta anticipada"),
    ("bajo", "B4 reingreso de urgencia a 30 días", "alto", "alta anticipada"),
    ("bajo", "C1 exhaustividad de codificación", "alto", "codificación"),
    ("bajo", "C2 códigos de desenlace", "alto", "codificación"),
    ("sobre", "C1 exhaustividad de codificación", "bajo", "subregistro de comorbilidades"),
    ("sobre", "C3 traslados entrantes", "alto", "hospital de derivación"),
)


def tabla_ensayo(ind: pl.DataFrame, pares: pl.DataFrame, anios_res: list[int]) -> pl.DataFrame:
    """Ensayo de las condiciones de lectura con la mortalidad estandarizada por edad y sexo (sin modelo) en los hospitales generales que cumplen el
    volumen mínimo. Zona: «bajo» o «sobre» si el intervalo exacto de Poisson al 95 % no contiene 1. Esquema v1.0: percentiles 10 y 90 entre todos los
    generales; esquema v1.1: dentro de cada nivel de complejidad. Cuenta hospitales (no pacientes)."""
    c = pl.col
    smr = ind.filter(c("indicador") == "Mortalidad estandarizada por edad y sexo (opción A)").select(
        "anio", "hospital", c("numerador").alias("k"), c("denominador").alias("e"))
    w = _con_pares(_pivot(ind).join(smr, on=["anio", "hospital"]).join(grandes(ind), on=["anio", "hospital"]), pares)
    w = w.filter(c("grupo").is_in(GENERALES) & c("anio").is_in(anios_res) & (c("e") >= MUERTES_ESPERADAS_MINIMAS))
    lo, hi = poisson_ic(w["k"].to_numpy(), w["e"].to_numpy())
    w = w.with_columns(pl.Series("zona", np.where(hi < 1, "bajo", np.where(lo > 1, "sobre", "dentro"))))
    filas, marcas = [], {}
    for esquema_ in ("v1.0 (todos los generales)", "v1.1 (por nivel de complejidad)"):
        llaves = ["anio"] if esquema_.startswith("v1.0") else ["anio", "grupo"]
        for zona, ind_, lado, etiqueta in CONDICIONES:
            if ind_ not in w.columns:
                continue
            q = w.group_by(llaves).agg(c(ind_).quantile(0.9, "linear").alias("_p90"), c(ind_).quantile(0.1, "linear").alias("_p10"))
            x = w.join(q, on=llaves)
            marca = (c(ind_) >= c("_p90")) if lado == "alto" else (c(ind_) <= c("_p10"))
            x = x.with_columns((marca & (c("zona") == zona)).fill_null(False).alias("_m"), marca.fill_null(False).alias("_u"))
            for anio in anios_res:
                s = x.filter(c("anio") == anio)
                m = s.filter(c("_m"))
                marcas[(esquema_, ind_, zona, anio)] = set(m["hospital"].to_list())
                filas.append({"esquema": esquema_, "anio": anio, "zona": zona, "indicador": ind_, "lado": lado, "lectura": etiqueta,
                              "hospitales_evaluados": s.height, "hospitales_en_zona": int((s["zona"] == zona).sum()),
                              "hospitales_sobre_umbral": int(s["_u"].sum()),
                              "de_mediana_sobre_umbral": int((s["_u"] & (s["grupo"] == GENERALES[1])).sum()),
                              "hospitales_marcados": m.height, "de_mediana_marcados": int((m["grupo"] == GENERALES[1]).sum())})
    t = pl.DataFrame(filas)
    return t.sort("esquema", "indicador", "zona", "anio")


def tabla_persistencia(ind: pl.DataFrame, pares: pl.DataFrame, anios_res: list[int]) -> pl.DataFrame:
    """De los hospitales generales sobre el umbral de una condición en un año, cuántos vuelven a estarlo el año siguiente (por esquema)."""
    c = pl.col
    w = _con_pares(_pivot(ind).join(grandes(ind), on=["anio", "hospital"]), pares).filter(c("grupo").is_in(GENERALES) & c("anio").is_in(anios_res))
    filas = []
    for esquema_ in ("v1.0 (todos los generales)", "v1.1 (por nivel de complejidad)"):
        llaves = ["anio"] if esquema_.startswith("v1.0") else ["anio", "grupo"]
        for ind_, lado in dict.fromkeys((x[1], x[2]) for x in CONDICIONES):
            if ind_ not in w.columns:
                continue
            q = w.group_by(llaves).agg(c(ind_).quantile(0.9, "linear").alias("_p90"), c(ind_).quantile(0.1, "linear").alias("_p10"))
            x = w.join(q, on=llaves).with_columns(((c(ind_) >= c("_p90")) if lado == "alto" else (c(ind_) <= c("_p10"))).fill_null(False).alias("_u"))
            for a0, a1 in zip(anios_res, anios_res[1:]):
                s0 = set(x.filter((c("anio") == a0) & c("_u"))["hospital"].to_list())
                s1 = set(x.filter((c("anio") == a1) & c("_u"))["hospital"].to_list())
                presentes = set(x.filter(c("anio") == a1)["hospital"].to_list())
                base = s0 & presentes
                filas.append({"esquema": esquema_, "indicador": ind_, "lado": lado, "comparacion": f"{a0} con {a1}", "sobre_umbral_primer_anio": len(base),
                              "repiten": len(base & s1), "prop_repiten": len(base & s1) / len(base) if base else None})
    return pl.DataFrame(filas)


def proteger(df: pl.DataFrame, grupos: list[list[str]], cols: list[str], dependientes: list[str], minimo: int) -> pl.DataFrame:
    """Supresión primaria y complementaria de varias columnas de conteo en tablas con totales (filas «Todos» o períodos agregados)."""
    for _ in range(2):
        for col in cols:
            for g in grupos:
                df = complementar_por_grupo(df, g, col, minimo, [])
    oculta = pl.any_horizontal([pl.col(c).is_null() for c in cols])
    return df.with_columns([pl.when(oculta).then(None).otherwise(pl.col(d)).alias(d) for d in dependientes if d in df.columns])


def tabla_volumen(ind: pl.DataFrame, pares: pl.DataFrame, anios_res: list[int]) -> pl.DataFrame:
    c = pl.col
    v = ind.filter(c("indicador") == "Mortalidad estandarizada por edad y sexo (opción A)").select("anio", "hospital", c("denominador").alias("e"))
    n = ind.filter(c("indicador") == "Volumen cohorte D").select("anio", "hospital", c("numerador").alias("n"))
    w = _con_pares(n.join(v, on=["anio", "hospital"]), pares)
    filas = []
    for anio in anios_res:
        for grupo in ("Todos", *ORDEN_PARES):
            s = w.filter(c("anio") == anio)
            s = s if grupo == "Todos" else s.filter(c("grupo") == grupo)
            if s.is_empty():
                continue
            filas.append({"anio": anio, "grupo": grupo, "hospitales": s.height, "con_500_egresos": int((s["n"] >= VOLUMEN_MINIMO).sum()),
                          "con_500_y_10_esperadas": int(((s["n"] >= VOLUMEN_MINIMO) & (s["e"] >= MUERTES_ESPERADAS_MINIMAS)).sum())})
    return pl.DataFrame(filas)


# -------------------------------------------------------------------------------------------------------------------------- ejecución
def ejecutar(ctx: Contexto, cat: catalogos.Catalogos | None = None, pares: pl.DataFrame | None = None) -> dict[str, Any]:
    pares = cargar_pares() if pares is None else pares
    anios_res = [int(a) for a in ctx.umbrales.particion["anios_resultado"]]
    z = float(ctx.umbrales["z_95"])
    minimo = ctx.celda_minima
    ep = recolectar(ctx, cat)

    def w(nombre: str, df: pl.DataFrame, **kw: Any) -> Path:
        if df.width == 0:  # sin hospitales que cumplan el volumen mínimo (solo ocurre con datos de prueba pequeños)
            df = pl.DataFrame({"nota": ["sin filas: ningún hospital cumple el volumen mínimo"]})
            kw = {k: v for k, v in kw.items() if k in ("tarea", "descripcion")}
        return ctx.escribir_tabla(nombre, df, **kw)

    tope = tope_p99(ep.filter(pl.col("vE")).select("anio", "estancia"), ctx.umbrales.particion["anios_ranking"])
    sal = enlazar_salientes(ep, anios_res)
    ent_enl = enlazar_entrantes(ep, anios_res)
    rein = reingresos(ep, anios_res)

    w("v1_cascada.csv", tabla_cascada(ep, anios_res), tarea=TAREA, descripcion="Cascada de la cohorte del enfoque revisado y cohortes de la versión anterior",
      cols_n=("n", "n_version_anterior"), dependientes=("prop_total",))
    mort = tabla_mortalidad(ep, anios_res, z).with_columns(pl.lit(tope).alias("tope_estadia_p99"))
    w("v1_mortalidad_anio.csv", mort, tarea=TAREA, descripcion="Mortalidad de la cohorte D v1 y de la anterior, por año",
      cols_n=("n_d", "n_fallecidos", "n_d_anterior", "n_fallecidos_anterior"), dependientes=("mortalidad", "mortalidad_anterior", "ic_bajo", "ic_alto"))
    var, b_opcion_b = tabla_variante_traslados(ep, sal, ent_enl, anios_res)
    w("v1_variante_traslados.csv", var, tarea=TAREA, descripcion="Cohorte de mortalidad con la opción A y con la opción B de traslados",
      cols_n=("n_d_opcion_a", "fallecidos_opcion_a", "entrantes_enlazados", "fallecidos_entrantes_enlazados", "salientes",
              "salientes_enlazados_con_desenlace", "fallecidos_salientes_enlazados", "n_d_opcion_b", "fallecidos_opcion_b"),
      dependientes=("mortalidad_opcion_a", "mortalidad_opcion_b"))
    enl = proteger(tabla_enlace_destino(sal, anios_res, z), [["periodo"], ["destino"]], ["n_salientes", "n_elegibles", "n_enlazados", "n_enlazados_fallecen"],
                   ["tasa_enlace", "ic_bajo", "ic_alto"], minimo)
    w("v1_enlace_destino.csv", enl, tarea=TAREA, descripcion="Enlace a 30 días de los traslados salientes por tipo de destino",
      cols_n=("n_salientes", "n_elegibles", "n_enlazados", "n_enlazados_fallecen"), dependientes=("tasa_enlace", "ic_bajo", "ic_alto"))
    w("v1_reingreso.csv", tabla_reingreso(rein, anios_res, z), tarea=TAREA, descripcion="Factibilidad y tasa de reingreso a 30 días",
      cols_n=("n_vivos", "n_elegibles", "n_reingreso", "n_reingreso_urgencia"),
      dependientes=("prop_elegibles", "tasa_reingreso", "tasa_reingreso_urgencia", "ic_bajo", "ic_alto"))
    des = proteger(tabla_desenlace(ep, anios_res), [["anio"]], ["n_c", "n_desenlace_conocido", "n_fallecidos"], ["prop_c", "mortalidad"], minimo)
    w("v1_codigos_desenlace.csv", des, tarea=TAREA, descripcion="Códigos de desenlace como diagnóstico principal (cohorte C v1)",
      cols_n=("n_c", "n_desenlace_conocido", "n_fallecidos"), dependientes=("prop_c", "mortalidad"))
    w("v1_u07.csv", tabla_u07(ep), tarea=TAREA, descripcion="COVID-19 (U07) en la cohorte C v1", cols_n=("n_c", "n_u07_principal", "n_u07_solo_secundario"),
      dependientes=("prop_u07_principal", "prop_u07_solo_secundario"))

    ind = indicadores_hospital(ep, sal, rein, b_opcion_b, anios_res)
    publicable = ind.filter(~pl.col("indicador").is_in(["C1 exhaustividad de codificación", "C1 exhaustividad (10 primeras posiciones)",
                                                          "Mortalidad estandarizada por edad y sexo (opción A)", "Mortalidad estandarizada por edad y sexo (opción B)"]))
    tasas = ind.filter(pl.col("indicador").is_in(["C1 exhaustividad de codificación", "C1 exhaustividad (10 primeras posiciones)",
                                                   "Mortalidad estandarizada por edad y sexo (opción A)", "Mortalidad estandarizada por edad y sexo (opción B)"]))
    prot = complementar_por_grupo(publicable, ["anio", "indicador"], "numerador", minimo, ["tasa"])
    prot = complementar_por_grupo(prot, ["anio", "indicador"], "denominador", minimo, ["numerador", "tasa"])
    # razones observadas/esperadas: el numerador es un conteo (muertes o diagnósticos) y se protege igual; el denominador esperado no es un conteo
    tprot = complementar_por_grupo(tasas, ["anio", "indicador"], "numerador", minimo, ["tasa", "denominador"])
    hosp = _con_pares(pl.concat([prot, tprot]).sort("anio", "hospital", "indicador"), pares).with_columns(
        ((pl.col("primer_anio_grd") == pl.col("anio")) & (pl.col("primer_anio_grd") > min(ctx.fuente.anios()))).fill_null(False).alias("primer_anio_con_grd")).drop("primer_anio_grd")
    w("v1_hospital_indicador.csv", hosp, tarea=TAREA, descripcion="USO INTERNO: indicadores de balance y contexto por hospital y año (sin nombres)",
      cols_n=("numerador",), dependientes=("tasa",))

    w("v1_distribucion.csv", tabla_distribucion(ind, pares), tarea=TAREA, descripcion="Distribución de los indicadores entre hospitales por grupo de pares")
    w("v1_estabilidad.csv", tabla_estabilidad(ind, pares), tarea=TAREA, descripcion="Estabilidad entre años y correlación con la mortalidad estandarizada")
    w("v1_codificacion.csv", tabla_codificacion(ind, pares), tarea=TAREA, descripcion="Crecimiento de la codificación y efecto de limitar a 10 posiciones")
    w("v1_ensayo_lectura.csv", tabla_ensayo(ind, pares, anios_res), tarea=TAREA, descripcion="Ensayo de las condiciones de lectura (cuenta hospitales)")
    w("v1_persistencia.csv", tabla_persistencia(ind, pares, anios_res), tarea=TAREA, descripcion="Persistencia de las marcas de lectura entre años (cuenta hospitales)")
    w("v1_volumen.csv", tabla_volumen(ind, pares, anios_res), tarea=TAREA, descripcion="Hospitales que cumplen el volumen mínimo con la cohorte nueva")
    print(f"Fase 2 v1.0: tope p99 = {tope} días; {ep.height} egresos; {sal.height} salientes; {ent_enl.len()} entrantes enlazados")
    return {"tope": tope, "n": ep.height}
