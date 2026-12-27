"""Orquestador de la Fase 3 v1.0 (enfoque revisado; única versión vigente): corre las etapas en orden, escribe las tablas de salida y verifica las nueve puertas."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import polars as pl

from . import bronce, catalogo, cohortes, definiciones as dfn, elixhauser, enlaces, hospital_anio, oro, plata, verificacion
from .config import ANIO_SELLADO, ANIOS, ANIOS_RESULTADO, DIR_CONFIG, DIR_SALIDAS, RAIZ, RAIZ_PROYECTO, RUTA_ROLES, cargar_umbrales

ETAPAS = ("bronce", "plata", "cohortes", "oro", "hospital", "catalogo", "verificacion")
RUTA_FASE2_HOSPITAL = RAIZ_PROYECTO / "fase2_eda" / "salidas" / "fase2_v1" / "completo" / "tablas" / "v1_hospital_indicador.csv"
# tablas de versiones anteriores de la Fase 3 que ya no se generan: se borran al verificar para que no se lean como vigentes
SALIDAS_OBSOLETAS = ("cascada_control_vs_oficial.csv", "comparacion_cascada_revision.csv", "cascada_revision.csv")


def pico_ram_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6      # kB -> GB en Linux


def localizar_archivo(data_root: Path, anio: int) -> Path:
    candidatos = [p for p in data_root.rglob("*.txt") if str(anio) in p.name and p.name.upper().startswith("GRD_PUBLICO")]
    if not candidatos:
        raise FileNotFoundError(f"no se encontró el archivo de {anio} en {data_root}")
    return sorted(candidatos)[0]


def escribir(df: pl.DataFrame, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(ruta)


def texto_suprimido(df: pl.DataFrame, columnas: list[str], minimo: int) -> pl.DataFrame:
    """Reemplaza por «<minimo» los conteos de 1 a minimo-1 (regla de privacidad DT04 de la Fase 2); el resto se guarda como texto."""
    return df.with_columns([pl.when((pl.col(c) > 0) & (pl.col(c) < minimo)).then(pl.lit(f"<{minimo}")).otherwise(pl.col(c).cast(pl.String)).alias(c) for c in columnas])


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def descripcion_oro() -> pl.DataFrame:
    filas = [
        ("ID_EPISODIO", "Identificador del egreso: año, línea del archivo y huella del contenido", "clave", "no es predictor", "Bronce"),
        ("ANIO_EGRESO", "Año del archivo de egresos", "clave", "no es predictor", "nombre del archivo"),
        ("SPLIT", "Conjunto: entrenamiento (2019–2022), calibracion (2023) o prueba (2024); solo por el año", "clave", "no es predictor", "ANIO_EGRESO"),
        ("COD_HOSPITAL", "Código del hospital; sirve para agrupar resultados, nunca como predictor (R2)", "clave", "no es predictor", "COD_HOSPITAL"),
        ("EDAD_ANIOS", "Edad al ingreso, en años cumplidos (vacía si es imposible)", "numérica", "permitida", "FECHA_NACIMIENTO y FECHA_INGRESO"),
        ("SEXO", "Sexo registrado (MUJER, HOMBRE o SIN_DATO)", "categórica", "permitida", "SEXO"),
        ("ES_FIN_SEMANA", "1 si el ingreso fue sábado o domingo", "binaria", "permitida (señal baja)", "FECHA_INGRESO"),
        ("TIPO_INGRESO", "Forma de ingreso (urgencia o programado)", "categórica", "condicional", "TIPO_INGRESO"),
        ("TIPO_PROCEDENCIA", "De dónde viene el paciente", "categórica", "condicional", "TIPO_PROCEDENCIA"),
        ("PROCEDENCIA_AGR", "Procedencia agrupada: URGENCIA, PROGRAMADO o DERIVADO_OTRO_HOSPITAL (pendiente de revisión clínica)", "categórica", "condicional", "TIPO_PROCEDENCIA"),
        ("CIE10_3C", "Diagnóstico principal en 3 caracteres (los poco frecuentes: RARO)", "categórica", "permitida con reserva", "DIAGNOSTICO1"),
        ("GRUPO_CLINICO", "Capítulo CIE-10 del diagnóstico principal", "categórica", "permitida con reserva", "DIAGNOSTICO1 y catálogo CIE-10"),
    ]
    nombres = elixhauser.cargar().nombres_es
    for i in elixhauser.IDS:
        filas.append((i, f"Elixhauser: {nombres[i]} (solo diagnósticos secundarios)", "binaria", "permitida con reserva", "DIAGNOSTICO2 a DIAGNOSTICO35"))
    filas += [
        ("EN_COHORTE_D", "El egreso pertenece a la cohorte de mortalidad (vacía en 2024)", "marca", "no es predictor", "cohortes"),
        ("EN_COHORTE_E", "El egreso pertenece a la cohorte de estadía (vacía en 2024)", "marca", "no es predictor", "cohortes"),
        ("EN_COHORTE_D_B", "El egreso pertenece a la cohorte de mortalidad de la opción B de D14 (sensibilidad S6; vacía en 2024)", "marca", "no es predictor", "enlaces"),
        ("MORTALIDAD_BINARIA", "1 si el paciente falleció (en la opción B, en el hospital que recibe al trasladado); archivo de desenlace aparte", "desenlace", "desenlace", "TIPOALTA"),
        ("ES_HOSP_DOMICILIARIA", "1 si el alta fue a hospitalización domiciliaria (sensibilidad S7); archivo de desenlace aparte", "desenlace", "desenlace", "TIPOALTA"),
        ("ESTANCIA_DIAS", "Días de hospitalización (fecha de alta menos fecha de ingreso); archivo de desenlace aparte", "desenlace", "desenlace", "FECHAALTA y FECHA_INGRESO"),
        ("ESTANCIA_DIAS_TOPE", "Estadía recortada en el percentil 99 de los años de entrenamiento (2019–2022); archivo de desenlace aparte", "desenlace", "desenlace", "ESTANCIA_DIAS"),
        ("N_COMORB_ELIX", "Número de categorías de Elixhauser; tabla de línea base aparte", "numérica", "solo línea base", "ELIX_01 a ELIX_31"),
        ("PUNTAJE_VAN_WALRAVEN", "Puntaje de van Walraven; tabla de línea base aparte", "numérica", "solo línea base", "ELIX_01 a ELIX_31"),
        ("N_DX_SECUNDARIOS", "Cantidad de diagnósticos secundarios informados (exhaustividad, C1); tabla de línea base aparte", "numérica", "no es predictor", "DIAGNOSTICO2 a DIAGNOSTICO35"),
        ("N_DX_SEC_10", "Lo mismo con las 10 primeras posiciones (D16); tabla de línea base aparte", "numérica", "no es predictor", "DIAGNOSTICO2 a DIAGNOSTICO11"),
        ("NIVEL_CUIDADO_INGRESO", "1 si ingresó a UCI, UTI o intermedios; vacía si falta el servicio. Fuera del modelo principal (R9/D3): solo sensibilidad S2", "binaria", "solo sensibilidad", "SERVICIOINGRESO"),
        ("DX4", "Diagnóstico principal en 4 caracteres (sensibilidad S4)", "categórica", "solo sensibilidad", "DIAGNOSTICO1"),
        ("CODIGO_DESENLACE", "I46, R57, J96, R99 o Z515 si el diagnóstico principal es un código de desenlace (S4, C2)", "categórica", "solo sensibilidad", "DIAGNOSTICO1"),
        ("ES_CODIGO_DESENLACE", "1 si CODIGO_DESENLACE no está vacío", "binaria", "solo sensibilidad", "DIAGNOSTICO1"),
        ("U07_PRINCIPAL", "1 si el diagnóstico principal es U07 (fuera de D por EX10)", "binaria", "solo sensibilidad", "DIAGNOSTICO1"),
        ("U07_CUALQUIER", "1 si hay U07 en cualquier posición (sensibilidad S11)", "binaria", "solo sensibilidad", "DIAGNOSTICO1 a DIAGNOSTICO35"),
        ("ES_TRASLADO_ENTRANTE", "1 si la procedencia es otro hospital (C3)", "binaria", "solo sensibilidad", "TIPO_PROCEDENCIA"),
    ]
    for i in elixhauser.IDS:
        filas.append((i.replace("ELIX_", "ELIX10_"), f"Elixhauser con las 10 primeras posiciones secundarias: {nombres[i]} (sensibilidad S12, D16)", "binaria", "solo sensibilidad", "DIAGNOSTICO2 a DIAGNOSTICO11"))
    return pl.DataFrame(filas, schema=["columna", "descripcion", "tipo", "estado", "origen"], orient="row")


def run(data_root: Path, capas: Path, salidas: Path, etapas: list[str], anios: list[int], proyecto: Path, lote: int | None = None) -> dict:
    u = cargar_umbrales()
    tablas = salidas / "tablas"
    tablas.mkdir(parents=True, exist_ok=True)
    roles = pl.read_csv(RUTA_ROLES)
    d_b, d_p, d_s, d_c, d_o = (capas / n for n in ("bronce", "plata", "sellado", "cohortes", "oro"))
    tiempos = []

    def paso(nombre):
        t0 = time.time()
        return lambda: tiempos.append({"etapa": nombre, "segundos": round(time.time() - t0, 1), "pico_ram_gb": round(pico_ram_gb(), 2)})

    if "bronce" in etapas:
        fin = paso("bronce")
        reps = []
        for a in anios:
            print(f"[bronce] {a}", flush=True)
            reps.append(bronce.construir_bronce(a, localizar_archivo(data_root, a), d_b, u, lote))
        fin()
    if "plata" in etapas:
        fin = paso("plata")
        for a in anios:
            print(f"[plata] {a}", flush=True)
            plata.construir_plata(a, d_b, d_p, d_s, roles, u, lote)
        fin()
    if "cohortes" in etapas:
        fin = paso("cohortes")
        for a in anios:
            print(f"[cohortes] {a}", flush=True)
            cohortes.construir_cohorte(a, d_p, d_c, u)
        print("[cohortes] enlaces (opción B de D14 y reingresos)", flush=True)
        var = enlaces.construir_enlaces(anios, d_p, d_c, u)
        if var.height:
            var.write_csv(d_c / "variante_traslados_interna.csv")
        fin()
    if "oro" in etapas:
        fin = paso("oro")
        info = oro.construir_oro(anios, d_p, d_c, d_o, proyecto / "CIE-10.csv", u)
        print("[oro] matrices", flush=True)
        m = oro.construir_matrices(anios, d_p, d_o, u, d_c)
        fin()
        escribir(texto_suprimido(info["tabla_vocabularios"], ["n_aprendizaje"], int(u["celda_minima"])), tablas / "oro_vocabularios.csv")
        (d_o / "parametros_oro.json").write_text(json.dumps({**m, "vocabularios": info["vocabularios"]}, indent=1), encoding="utf8")
    if "hospital" in etapas:
        fin = paso("hospital")
        print("[hospital] tabla hospital-año (uso interno)", flush=True)
        hospital_anio.construir(anios, d_p, d_c, d_o, u)
        fin()
    if "catalogo" in etapas:
        fin = paso("catalogo")
        cat, concil = catalogo.construir_catalogo(anios, d_p, d_c, d_o, proyecto / "Hospitales.csv", int(u["celda_minima"]), int(u["volumen_minimo"]))
        escribir(cat, tablas / "catalogo_hospitales_anio.csv")
        escribir(concil, tablas / "catalogo_conciliacion.csv")
        (tablas / "catalogo_hospitales.sql").write_text(catalogo.script_sql(cat), encoding="utf8")
        fin()
    escribir(pl.DataFrame(tiempos), tablas / "tiempos_etapas.csv") if tiempos else None
    return {"tiempos": tiempos}


def filas_rut(reportes: list[dict], celda: int) -> list[dict]:
    """Hallazgos con forma de RUT por año y columna, con supresión primaria y complementaria.

    El total de cada año es público (la Fase 2 lo publica en ``t24_reglas.csv``, regla Q17), así que si en un año una sola columna
    tiene menos de ``celda`` hallazgos, la resta la dejaría ver: se oculta también la columna con menos hallazgos de ese año («suprimido»).
    """
    filas = []
    for r in reportes:
        cel = sorted(((c, int(n)) for c, n in r["hallazgos_rut"].items() if int(n) > 0), key=lambda x: (x[1], x[0]))
        chicas = [c for c, n in cel if n < celda]
        grandes = [c for c, n in cel if n >= celda]                       # ya ordenadas de menor a mayor
        compl = {grandes[0]} if len(chicas) == 1 and grandes else set()
        for c, n in sorted(r["hallazgos_rut"].items()):
            n = int(n)
            filas.append({"anio": r["anio"], "columna": c, "n": f"<{celda}" if 0 < n < celda else ("suprimido" if c in compl else str(n))})
    return filas


def tablas_resumen(capas: Path, salidas: Path, anios: list[int]) -> None:
    """Resúmenes de Bronce, Plata, cascada y Oro a partir de los reportes de cada capa."""
    u = cargar_umbrales()
    tablas = salidas / "tablas"
    d_b, d_p, d_c, d_o = (capas / n for n in ("bronce", "plata", "cohortes", "oro"))
    rb = [json.loads((d_b / f"reporte_bronce_{a}.json").read_text(encoding="utf8")) for a in anios]
    escribir(pl.DataFrame([{k: r[k] for k in ("anio", "archivo", "sha256_origen", "bytes_origen", "lineas_datos", "filas_leidas", "filas_rechazadas", "cuadra",
                                              "columnas_origen", "columnas_bronce", "filas_repetidas_exactas")} for r in rb]).rename({"filas_rechazadas": "lineas_defectuosas_rechazadas"}), tablas / "bronce_resumen.csv")
    celda = int(u["celda_minima"])
    rut = filas_rut(rb, celda)
    escribir(pl.DataFrame(rut, schema={"anio": pl.Int64, "columna": pl.String, "n": pl.String}), tablas / "bronce_hallazgos_rut.csv")
    rp = [json.loads((d_p / f"reporte_plata_{a}.json").read_text(encoding="utf8")) for a in anios]
    escribir(pl.DataFrame([{"anio": r["anio"], "filas_bronce": r["filas_bronce"], "filas_plata": r["filas_plata"], "cuadra": r["cuadra"], "columnas_plata": r["columnas_plata"],
                            "episodios_mismo_paciente_mismas_fechas": r["episodios_mismo_paciente_mismas_fechas"]} for r in rp]), tablas / "plata_resumen.csv")
    escribir(pl.DataFrame([{"anio": r["anio"], "regla": k, "n": v} for r in rp for k, v in r["anulados"].items()]).pipe(texto_suprimido, ["n"], celda), tablas / "plata_anulados.csv")
    escribir(pl.DataFrame([{"anio": r["anio"], "columna": k, "n_faltantes": v, "prop": (v / r["filas_plata"]) if (v == 0 or v >= celda) else None} for r in rp for k, v in r["faltantes"].items()]).pipe(texto_suprimido, ["n_faltantes"], celda), tablas / "plata_faltantes.csv")
    # cascada (única cohorte: Fase 3 v1.0)
    for f in SALIDAS_OBSOLETAS:
        (tablas / f).unlink(missing_ok=True)
    casc = pl.concat([cohortes_cascada_desde_archivo(d_c, a) for a in anios])
    cuadran = {str(a): cohortes.cuadra(casc.filter(pl.col("periodo") == str(a))) for a in anios}
    escribir(cohortes.cascada_publicable(casc, celda), tablas / "cascada_fase3.csv")
    res = [a for a in anios if a in ANIOS_RESULTADO]
    total = periodo_total(casc, res)
    comp = cohortes.comparar_con_referencia(pl.concat([casc, total], how="vertical_relaxed"), DIR_CONFIG / "cifras_referencia_fase2_v1.csv")
    comp = comp.filter(pl.col("periodo").is_in([str(a) for a in anios] + ([total["periodo"][0]] if total.height else [])))
    escribir(texto_suprimido(comp, ["n_fase2", "n_fase3"], celda), tablas / "comparacion_cascada_fase2.csv")
    (tablas / "cascada_cuadra.json").write_text(json.dumps({"por_anio": cuadran, "todas_cuadran": all(cuadran.values()), "version_fase": "1.0",
                                                            "reglas": "Fase 1 v1.1 y Fase 2 v1.0 (única cohorte)"}, indent=1), encoding="utf8")
    # opción B de D14 (S6) frente a la Fase 2 v1.0
    ruta_var = d_c / "variante_traslados_interna.csv"
    if ruta_var.exists():
        var = pl.read_csv(ruta_var)
        cols_n = [c for c in var.columns if not c.startswith("mortalidad") and c != "periodo"]
        escribir(texto_suprimido(var, cols_n, celda), tablas / "variante_traslados.csv")
        ref = pl.read_csv(DIR_CONFIG / "cifras_referencia_fase2_v1_traslados.csv")
        lv = var.unpivot(index="periodo", on=cols_n, variable_name="cifra", value_name="n_fase3").with_columns(pl.col("periodo").cast(pl.String))
        lr = ref.unpivot(index="periodo", on=cols_n, variable_name="cifra", value_name="n_fase2").with_columns(pl.col("periodo").cast(pl.String))
        ct = lr.join(lv, on=["periodo", "cifra"], how="inner").with_columns((pl.col("n_fase3") - pl.col("n_fase2")).alias("diferencia"),
                                                                             (pl.col("n_fase3") == pl.col("n_fase2")).alias("coincide"))
        escribir(texto_suprimido(ct, ["n_fase2", "n_fase3"], celda), tablas / "comparacion_traslados_fase2.csv")
    # comparación de la tabla hospital-año con la Fase 2 v1.0 (sin códigos de hospital: solo cuántas celdas coinciden)
    ruta_ind = d_o / "hospital_anio_indicadores.parquet"
    if ruta_ind.exists() and RUTA_FASE2_HOSPITAL.exists():
        escribir(hospital_anio.comparar_con_fase2(pl.read_parquet(ruta_ind), RUTA_FASE2_HOSPITAL), tablas / "comparacion_hospital_fase2.csv")
    # períodos de la partición
    per = []
    for nombre, lista, pasos in (("2019-2024 (estructura)", list(anios), ["TOTAL", "EX01", "EX02", "EX03", "A", "EX04", "B", "EX05", "C"]),
                                 ("2019-2023 (desenlace)", res, ["TOTAL", "C", "EX06", "EX09", "EX10", "D", "EX07", "EX07b", "EX08", "E"]),
                                 ("2019-2022 (entrenamiento)", [a for a in anios if a in u.anios_aprendizaje], ["D", "E"]),
                                 ("2023 (calibracion)", [a for a in anios if a == u.particion["anio_calibracion"]], ["D", "E"])):
        sub = casc.filter(pl.col("periodo").is_in([str(a) for a in lista]) & pl.col("paso").is_in(pasos)).group_by("paso", "descripcion", "orden").agg(pl.col("n").sum()).sort("orden")
        per += [{"periodo": nombre, "paso": r["paso"], "descripcion": r["descripcion"], "n": r["n"]} for r in sub.iter_rows(named=True)]
    perdf = pl.DataFrame(per)
    if perdf.filter((pl.col("n") > 0) & (pl.col("n") < celda)).height:
        raise ValueError("un paso de un período tiene de 1 a 9 egresos")
    escribir(perdf, tablas / "cascada_periodos.csv")


def periodo_total(casc: pl.DataFrame, res: list[int]) -> pl.DataFrame:
    """Suma de la cascada en los años con desenlace (fila «2019-2023»), para compararla con la Fase 2 v1.0."""
    if not res:
        return casc.clear()
    sub = casc.filter(pl.col("periodo").is_in([str(a) for a in res]))
    return sub.group_by("orden", "paso", "tipo", "descripcion", "usa_desenlace", "alcance").agg(pl.col("n").sum()).with_columns(
        pl.lit(f"{res[0]}-{res[-1]}").alias("periodo"), pl.lit(None, dtype=pl.Float64).alias("prop_del_total")).select(casc.columns).sort("orden")


def cohortes_cascada_desde_archivo(d_c: Path, a: int) -> pl.DataFrame:
    """Reconstruye la cascada de un año desde el archivo de cohorte (así se puede regenerar sin recalcular)."""
    return cohortes.cascada_anio(pl.read_parquet(d_c / f"cohorte_{a}.parquet"), a)


def tablas_oro(capas: Path, salidas: Path, anios: list[int]) -> dict:
    u = cargar_umbrales()
    tablas = salidas / "tablas"
    d_o, d_p = capas / "oro", capas / "plata"
    escribir(descripcion_oro(), tablas / "diccionario_oro.csv")
    # prevalencia de Elixhauser por año (cohorte C) y mortalidad por conjunto
    prev = []
    for a in anios:
        p = pl.read_parquet(d_o / f"oro_predictores_{a}.parquet", columns=["ANIO_EGRESO", *oro.ELIX])
        row = p.select([pl.col(i).mean().alias(i) for i in oro.ELIX]).row(0)
        prev += [{"anio": a, "elix_id": i, "prevalencia": v} for i, v in zip(oro.ELIX, row)]
    escribir(pl.DataFrame(prev), tablas / "oro_elix_prevalencia_anio.csv")
    mm = pl.read_parquet(d_o / "matriz_mortalidad.parquet", columns=["ID_EPISODIO", "SPLIT", "ANIO_EGRESO"]).join(pl.read_parquet(d_o / "desenlace_mortalidad.parquet"), on="ID_EPISODIO")
    escribir(mm.group_by("SPLIT").agg(pl.len().alias("n_episodios"), pl.col("MORTALIDAD_BINARIA").sum().alias("n_fallecidos"), pl.col("MORTALIDAD_BINARIA").mean().alias("tasa_mortalidad")).sort("SPLIT"), tablas / "oro_mortalidad_conjuntos.csv")
    escribir(mm.group_by("ANIO_EGRESO").agg(pl.len().alias("n_episodios"), pl.col("MORTALIDAD_BINARIA").sum().alias("n_fallecidos"), pl.col("MORTALIDAD_BINARIA").mean().alias("tasa_mortalidad")).sort("ANIO_EGRESO"), tablas / "oro_mortalidad_anio.csv")
    ee = pl.read_parquet(d_o / "matriz_estadia.parquet", columns=["ID_EPISODIO", "SPLIT"]).join(pl.read_parquet(d_o / "desenlace_estadia.parquet"), on="ID_EPISODIO")
    escribir(ee.group_by("SPLIT").agg(pl.len().alias("n_episodios"), pl.col("ESTANCIA_DIAS").mean().alias("estancia_media"), pl.col("ESTANCIA_DIAS_TOPE").mean().alias("estancia_media_con_tope"),
                                      (pl.col("ESTANCIA_DIAS") > pl.col("ESTANCIA_DIAS_TOPE")).sum().alias("n_recortados")).sort("SPLIT"), tablas / "oro_estadia_conjuntos.csv")
    par = json.loads((d_o / "parametros_oro.json").read_text(encoding="utf8"))
    tope = int(par["tope_estancia_dias"])
    # tope recalculado de forma independiente (solo años de aprendizaje) y vocabularios sin los años posteriores
    dias = []
    for a in anios:
        if a in u.anios_aprendizaje:
            c = pl.read_parquet(capas / "cohortes" / f"cohorte_{a}.parquet", columns=["E"])
            des = pl.read_parquet(d_p / f"desenlace_{a}.parquet", columns=["ESTANCIA_DIAS"])
            dias.append(des.filter(c["E"])["ESTANCIA_DIAS"].to_numpy())
    import numpy as np
    d_ent = np.concatenate(dias)
    tope_indep = oro.percentil_estancia(d_ent, float(u["percentil_estancia"]))
    afect = int((d_ent > tope).sum())
    escribir(pl.DataFrame([{"percentil": u["percentil_estancia"], "anios_aprendizaje": "-".join(map(str, u.anios_aprendizaje)), "tope_dias": tope, "n_sobrevivientes_aprendizaje": len(d_ent), "n_recortados": afect, "prop_recortados": afect / len(d_ent),
                            "maximo_dias": int(d_ent.max())}]), tablas / "oro_estancia_percentil99.csv")
    voc_ok = True
    # vocabularios: se recalculan desde los archivos finales solo con los años de aprendizaje y se comparan con la tabla guardada
    tv = pl.read_csv(tablas / "oro_vocabularios.csv", infer_schema=False)
    conservados = {v: set(tv.filter((pl.col("variable") == v) & (pl.col("conservado") == "true"))["nivel"].to_list()) for v in oro.CATEGORICAS}
    for a in anios:
        if a in u.anios_aprendizaje:
            p = pl.read_parquet(d_o / f"oro_predictores_{a}.parquet", columns=list(oro.CATEGORICAS))
            for v in oro.CATEGORICAS:
                vistos = set(p[v].unique().to_list()) - {"RARO"}
                voc_ok = voc_ok and vistos <= conservados[v]
    (d_o / "verificacion_vocabularios.json").write_text(json.dumps({"identicos": bool(voc_ok), "tope_registrado": tope, "tope_con_entrenamiento": tope_indep}, indent=1), encoding="utf8")
    return {"tope": tope}


def determinismo(capas_a: Path, capas_b: Path) -> dict:
    iguales, total = 0, 0
    detalle = []
    for pa in sorted(capas_a.rglob("*.parquet")):
        pb = capas_b / pa.relative_to(capas_a)
        total += 1
        ok = pb.exists() and sha256(pa) == sha256(pb)
        iguales += int(ok)
        detalle.append({"archivo": str(pa.relative_to(capas_a)), "igual": ok})
    return {"archivos": total, "iguales": iguales, "detalle": detalle}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fase 3 v1.0 (enfoque revisado; única versión vigente): preparación de los datos")
    ap.add_argument("--data-root", required=True, help="carpeta con los archivos GRD_PUBLICO_<año>.txt")
    ap.add_argument("--capas", help="carpeta de las capas (por defecto <data-root>/_fase3_capas)")
    ap.add_argument("--etapas", default=",".join(ETAPAS))
    ap.add_argument("--anios", default=",".join(map(str, ANIOS)))
    ap.add_argument("--sin-pytest", action="store_true")
    ap.add_argument("--sin-determinismo", action="store_true")
    ap.add_argument("--proyecto", default=str(RAIZ_PROYECTO), help="carpeta con CIE-10.csv y Hospitales.csv")
    a = ap.parse_args(argv)
    data_root = Path(a.data_root)
    capas = Path(a.capas) if a.capas else data_root / "_fase3_capas"
    etapas = [e.strip() for e in a.etapas.split(",") if e.strip()]
    anios = [int(x) for x in a.anios.split(",")]
    t0 = time.time()
    run(data_root, capas, DIR_SALIDAS, [e for e in etapas if e != "verificacion"], anios, Path(a.proyecto))
    if "verificacion" in etapas:
        tablas_resumen(capas, DIR_SALIDAS, anios)
        tablas_oro(capas, DIR_SALIDAS, anios)
        tablas = DIR_SALIDAS / "tablas"
        if not a.sin_determinismo:
            capas2 = capas.with_name(capas.name + "_2")
            if capas2.exists():
                shutil.rmtree(capas2)
            print("[determinismo] segunda corrida completa", flush=True)
            import os
            os.environ["FASE3_REGISTRO_ACCESOS"] = str(capas2 / "registro_accesos_2.csv")
            run(data_root, capas2, capas2 / "_salidas", [e for e in ETAPAS if e != "verificacion"], anios, Path(a.proyecto))
            tablas_oro_rep = determinismo(capas, capas2)
            del os.environ["FASE3_REGISTRO_ACCESOS"]
            shutil.rmtree(capas2)
            tablas_oro_rep["pico_ram_gb"] = round(pico_ram_gb(), 2)
            (tablas / "determinismo.json").write_text(json.dumps(tablas_oro_rep, indent=1), encoding="utf8")
        if not a.sin_pytest:
            r = subprocess.run([sys.executable, "-m", "pytest", "-o", "addopts=-p no:cacheprovider", "--tb=line"], cwd=RAIZ, capture_output=True, text=True)
            ult = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""   # «53 passed in 2.1s»
            import re
            pas = int((re.search(r"(\d+) passed", ult) or [0, 0])[1]) if re.search(r"(\d+) passed", ult) else 0
            fal = int((re.search(r"(\d+) failed", ult) or [0, 0])[1]) if re.search(r"(\d+) failed", ult) else (0 if r.returncode == 0 else 1)
            (tablas / "pytest_resumen.json").write_text(json.dumps({"pasaron": pas, "fallaron": fal, "linea_final": ult}, indent=1, ensure_ascii=False), encoding="utf8")
        ver = verificacion.verificar(capas, DIR_SALIDAS, anios)
        escribir(ver, tablas / "tabla_verificacion.csv")
        print(ver)
    print(f"listo en {time.time() - t0:.0f} s; pico de RAM {pico_ram_gb():.2f} GB", flush=True)
    return 0
