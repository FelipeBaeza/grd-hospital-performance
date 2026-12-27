"""Cohortes A a E y cascada de exclusiones de la Fase 3 v1.0 (enfoque revisado; única versión vigente).

Reglas de la Fase 1 v1.1 (sección de la cohorte y decisiones D14 a D16) y de la Fase 2 v1.0 (``fase2_eda/eda/fase2_v1.py``, ``marcar_v1``),
con la misma numeración de pasos que la Fase 2 v1.0:

  EX01 GRD no agrupable (sin código, centinela, formato inválido o MDC 99)
  EX02 recién nacidos (MDC 15)
  EX03 embarazo, parto y puerperio (todo el MDC 14)
  A = cohorte dura
  EX04 menores de 18 años o con edad desconocida                 B = adultos
  EX05 actividad distinta de hospitalización                     C = adultos hospitalizados
  EX06 traslados salientes y altas sin desenlace conocido (la hospitalización domiciliaria cuenta como egreso vivo)
  EX09 filas repetidas por clave natural (Q15; se conserva la primera)
  EX10 COVID-19 como diagnóstico principal (U07)                 D = cohorte del modelo de mortalidad (opción A de D14)
  EX07 fallecidos
  EX07b hospitalización domiciliaria (egreso vivo en D, fuera de E: su estadía depende del programa de cada hospital)
  EX08 sobrevivientes con estadía de 0 días o desconocida        E = cohorte del modelo de estadía

Los roles de TIPOALTA (ROL y ROL_ESTANCIA) vienen de Plata, que los toma de ``tipoalta_roles_v1.0.csv`` de la Fase 1. Las exclusiones se
aplican en secuencia, por eso suman exactamente el total de egresos del año. Para 2024 solo se construye hasta C: D y E necesitan el
desenlace, que está sellado; la marca U07_PRINCIPAL se guarda igual para que la Fase 5 aplique EX10.

La opción B de D14 (sensibilidad S6) no cambia esta cascada: se construye en ``enlaces.py``.
No hay opciones apagadas ni versiones paralelas: las reglas de la enmienda 02 y de la segunda revisión del profesor (EX11, EX12) quedan
en el historial (``VERSIONES.md``).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from . import definiciones as dfn
from .config import ANIO_SELLADO, Umbrales, cargar_umbrales

PASOS = [
    ("TOTAL", "total", "Egresos leídos", "no"),
    ("EX01", "exclusion", "GRD no agrupable: sin código, centinela, formato inválido o MDC 99", "no"),
    ("EX02", "exclusion", "Recién nacidos (MDC 15)", "no"),
    ("EX03", "exclusion", "Embarazo, parto y puerperio (todo el MDC 14)", "no"),
    ("A", "cohorte", "Cohorte A: cohorte dura", "no"),
    ("EX04", "exclusion", "Menores de 18 años o con edad desconocida", "no"),
    ("B", "cohorte", "Cohorte B: adultos", "no"),
    ("EX05", "exclusion", "Actividad distinta de hospitalización", "no"),
    ("C", "cohorte", "Cohorte C: adultos hospitalizados", "no"),
    ("EX06", "exclusion", "Traslados salientes y altas sin desenlace conocido (la hospitalización domiciliaria cuenta como egreso vivo)", "si"),
    ("EX09", "exclusion", "Filas repetidas por clave natural (Q15)", "si"),
    ("EX10", "exclusion", "COVID-19 como diagnóstico principal (U07)", "si"),
    ("D", "cohorte", "Cohorte D: modelo de mortalidad", "si"),
    ("EX07", "exclusion", "Fallecidos", "si"),
    ("EX07b", "exclusion", "Hospitalización domiciliaria", "si"),
    ("EX08", "exclusion", "Sobrevivientes con estadía de 0 días o desconocida", "si"),
    ("E", "cohorte", "Cohorte E: modelo de estadía", "si"),
]
GRUPOS = (("TOTAL", ("EX01", "EX02", "EX03"), "A"), ("A", ("EX04",), "B"), ("B", ("EX05",), "C"),
          ("C", ("EX06", "EX09", "EX10"), "D"), ("D", ("EX07", "EX07b", "EX08"), "E"))
CLAVE_Q15 = ("ID_PACIENTE_NUM", "COD_HOSPITAL", "FECHA_INGRESO", "FECHAALTA", "DIAGNOSTICO1", "FECHA_NACIMIENTO", "SEXO")
DESC_EX06_CON_Q15 = "Traslados salientes, altas sin desenlace conocido o filas repetidas (Q15)"
CONOCIDOS = ("EVENTO", "NO_EVENTO")


def comprobar_config(u: Umbrales) -> None:
    """La sección [cohorte] de umbrales_fase3.toml debe describir exactamente las reglas de este módulo (no hay variantes)."""
    c = u.cohorte
    esperado = {"mdc14_completo": True, "deduplicar_q15": True, "excluir_u07_principal": True, "opcion_traslados_principal": "A"}
    malas = {k: c.get(k) for k, v in esperado.items() if c.get(k) != v}
    if malas:
        raise ValueError(f"umbrales_fase3.toml [cohorte] no coincide con las reglas de la Fase 3 v1.0: {malas}")


def u07_principal(diagnostico1: pl.Expr) -> pl.Expr:
    """Diagnóstico principal U07 (COVID-19). ``diagnostico1`` ya viene normalizado desde Plata."""
    return (diagnostico1.str.slice(0, 3) == "U07").fill_null(False)


def marcar_q15(clave: pl.DataFrame) -> pl.Series:
    """Verdadero en las filas repetidas por clave natural (Q15), salvo la primera de cada clave. Solo con identificador válido."""
    return (clave["ID_PACIENTE_NUM"].is_not_null() & ~clave.select(pl.struct(list(CLAVE_Q15)).is_first_distinct()).to_series()).alias("DUP_Q15")


def marcar(base: pl.DataFrame, edad_adulto: int = 18) -> pl.DataFrame:
    """Indicadores de exclusión y de cohorte.

    ``base`` trae MDC, GRD_ESTADO, EDAD_ANIOS, TIPO_ACTIVIDAD y U07_PRINCIPAL; si hay desenlace, también ROL, ROL_ESTANCIA, ESTANCIA_DIAS y
    DUP_Q15."""
    c = pl.col
    f = lambda e: e.fill_null(False)  # noqa: E731
    con_res = "ROL" in base.columns
    if con_res:
        falta = [k for k in ("ROL_ESTANCIA", "ESTANCIA_DIAS", "DUP_Q15") if k not in base.columns]
        if falta:
            raise ValueError(f"con desenlace la cohorte necesita las columnas {falta}")
    b = base.with_columns((c("GRD_ESTADO") != "agrupable").alias("EX01"))
    b = b.with_columns(f(~c("EX01") & (c("MDC") == "15")).alias("EX02"), f(~c("EX01") & (c("MDC") == "14")).alias("EX03"))
    b = b.with_columns((~(c("EX01") | c("EX02") | c("EX03"))).alias("A"))
    b = b.with_columns(f(c("A") & (c("EDAD_ANIOS") >= edad_adulto)).alias("B"))
    b = b.with_columns(f(c("B") & (c("TIPO_ACTIVIDAD") == dfn.ACTIVIDAD_HOSP)).alias("C"))
    if not con_res:
        return b
    conocido = f(c("ROL").is_in(list(CONOCIDOS)))
    b = b.with_columns((c("C") & ~conocido).alias("EX06"))
    b = b.with_columns(f(c("C") & conocido & c("DUP_Q15")).alias("EX09"))
    b = b.with_columns(f(c("C") & conocido & ~c("DUP_Q15") & c("U07_PRINCIPAL")).alias("EX10"))
    b = b.with_columns(f(c("C") & conocido & ~c("DUP_Q15") & ~c("U07_PRINCIPAL")).alias("D"))
    b = b.with_columns(f(c("D") & (c("ROL") == "EVENTO")).alias("EX07"))
    vivo = c("D") & (c("ROL") == "NO_EVENTO")
    b = b.with_columns(f(vivo & (c("ROL_ESTANCIA") != "INCLUIDO")).alias("EX07b"))
    b = b.with_columns(f(vivo & (c("ROL_ESTANCIA") == "INCLUIDO") & ~(c("ESTANCIA_DIAS") > 0).fill_null(False)).alias("EX08"),
                       f(vivo & (c("ROL_ESTANCIA") == "INCLUIDO") & (c("ESTANCIA_DIAS") > 0)).alias("E"))
    return b


def cascada_anio(b: pl.DataFrame, anio: int) -> pl.DataFrame:
    """Tabla de la cascada de un año (periodo, orden, paso, tipo, descripcion, n, prop_del_total, usa_desenlace, alcance)."""
    con_res = "D" in b.columns
    n = b.height
    pasos = ["EX01", "EX02", "EX03", "A", "B", "C"] + (["EX06", "EX09", "EX10", "D", "EX07", "EX07b", "EX08", "E"] if con_res else [])
    v = {"TOTAL": n, **{k: int(x) for k, x in b.select([pl.col(k).sum().alias(k) for k in pasos]).row(0, named=True).items()}}
    v["EX04"], v["EX05"] = v["A"] - v["B"], v["B"] - v["C"]
    filas = []
    for orden, (paso, tipo, desc, usa) in enumerate(PASOS):
        if paso not in v:
            continue
        filas.append({"periodo": str(anio), "orden": orden, "paso": paso, "tipo": tipo, "descripcion": desc, "n": v[paso],
                      "prop_del_total": v[paso] / n if n else 0.0, "usa_desenlace": usa,
                      "alcance": "resultado" if usa == "si" else "estructura"})
    return pl.DataFrame(filas)


def cuadra(df: pl.DataFrame) -> bool:
    """Entrada = salida + excluidos en cada tramo de la cascada."""
    v = dict(zip(df["paso"], df["n"]))
    ok = True
    for entrada, excl, salida in GRUPOS:
        if salida not in v:
            continue
        ok = ok and v[entrada] == sum(v[k] for k in excl) + v[salida]
    return bool(ok)


def cascada_publicable(casc: pl.DataFrame, minimo: int = 10) -> pl.DataFrame:
    """Cascada por año para publicar. EX09 (filas repetidas, a veces de 1 a 9 por año) se suma a EX06; después, si en un tramo queda un
    solo paso de 1 a ``minimo``-1, se oculta también el menor de los otros pasos del tramo (supresión complementaria, como la Fase 2 v1.0)."""
    out = []
    for p in casc["periodo"].unique(maintain_order=True).to_list():
        s = casc.filter(pl.col("periodo") == p)
        if "EX09" in s["paso"].to_list():
            ex09 = int(s.filter(pl.col("paso") == "EX09")["n"][0])
            s = s.filter(pl.col("paso") != "EX09").with_columns(
                pl.when(pl.col("paso") == "EX06").then(pl.col("n") + ex09).otherwise(pl.col("n")).alias("n"),
                pl.when(pl.col("paso") == "EX06").then(pl.lit(DESC_EX06_CON_Q15)).otherwise(pl.col("descripcion")).alias("descripcion"))
            tot = int(s.filter(pl.col("paso") == "TOTAL")["n"][0])
            s = s.with_columns((pl.col("n") / tot).alias("prop_del_total"))
        ocultos: set[str] = set()
        for _, excl, _ in GRUPOS:
            g = s.filter(pl.col("paso").is_in(list(excl)))
            peq = g.filter((pl.col("n") >= 1) & (pl.col("n") < minimo))["paso"].to_list()
            ocultos |= set(peq)
            if len(peq) == 1:
                resto = g.filter(~pl.col("paso").is_in(peq) & (pl.col("n") > 0)).sort("n")
                if resto.height:
                    ocultos.add(resto["paso"][0])
        m = pl.col("paso").is_in(sorted(ocultos))
        out.append(s.with_columns(pl.when(m).then(None).otherwise(pl.col("n")).alias("n"),
                                  pl.when(m).then(None).otherwise(pl.col("prop_del_total")).alias("prop_del_total")))
    return pl.concat(out, how="vertical_relaxed")


def comparar_con_referencia(cascada: pl.DataFrame, ruta_ref: Path | str) -> pl.DataFrame:
    """Diferencia con las cifras publicadas por la Fase 2 v1.0, por periodo y paso. Solo se comparan las cifras que la Fase 2 publicó (no
    suprimidas). ``coincide`` debe ser verdadero en todas las filas."""
    ref = pl.read_csv(ruta_ref, infer_schema=False).filter(pl.col("n").is_not_null() & (pl.col("n") != "")).select(
        "periodo", "paso", pl.col("n").cast(pl.Int64).alias("n_fase2"))
    return ref.join(cascada.select(pl.col("periodo").cast(pl.String), "paso", pl.col("n").cast(pl.Int64).alias("n_fase3")),
                    on=["periodo", "paso"], how="left").with_columns((pl.col("n_fase3") - pl.col("n_fase2")).alias("diferencia"),
                                                                    (pl.col("n_fase3") == pl.col("n_fase2")).fill_null(False).alias("coincide"))


def construir_cohorte(anio: int, dir_plata: Path | str, dir_cohortes: Path | str, u: Umbrales | None = None) -> pl.DataFrame:
    """Marca las cohortes de un año y escribe ``cohorte_<año>.parquet``. Devuelve la cascada del año."""
    u = u or cargar_umbrales()
    comprobar_config(u)
    dir_plata, dir_cohortes = Path(dir_plata), Path(dir_cohortes)
    dir_cohortes.mkdir(parents=True, exist_ok=True)
    cols = ["ID_EPISODIO", "MDC", "GRD_ESTADO", "EDAD_ANIOS", "TIPO_ACTIVIDAD", "DIAGNOSTICO1"]
    base = pl.read_parquet(dir_plata / f"plata_{anio}.parquet", columns=cols)
    base = base.with_columns(u07_principal(pl.col("DIAGNOSTICO1")).alias("U07_PRINCIPAL")).drop("DIAGNOSTICO1")
    if anio != ANIO_SELLADO:
        des = pl.read_parquet(dir_plata / f"desenlace_{anio}.parquet", columns=["ID_EPISODIO", "ROL", "ROL_ESTANCIA", "ESTANCIA_DIAS", "FECHAALTA"])
        if des["ID_EPISODIO"].to_list() != base["ID_EPISODIO"].to_list():
            raise ValueError("Plata y desenlace deben tener las mismas filas en el mismo orden")
        clave = pl.read_parquet(dir_plata / f"plata_{anio}.parquet", columns=[k for k in CLAVE_Q15 if k != "FECHAALTA"]).with_columns(des["FECHAALTA"])
        base = base.with_columns(des["ROL"], des["ROL_ESTANCIA"], des["ESTANCIA_DIAS"], marcar_q15(clave))
    marcado = marcar(base, int(u["edad_adulto"]))
    casc = cascada_anio(marcado, anio)
    if not cuadra(casc):
        raise ValueError(f"{anio}: la cascada no cuadra")
    keep = ["ID_EPISODIO", "U07_PRINCIPAL", "EX01", "EX02", "EX03", "A", "B", "C"]
    if "D" in marcado.columns:
        keep += ["DUP_Q15", "EX06", "EX09", "EX10", "D", "EX07", "EX07b", "EX08", "E"]
    marcado.select(keep).write_parquet(dir_cohortes / f"cohorte_{anio}.parquet", compression="zstd")
    return casc
