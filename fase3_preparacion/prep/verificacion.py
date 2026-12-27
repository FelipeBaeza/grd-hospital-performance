"""Las nueve puertas de calidad de la Fase 3 v1.0 (P1 a P9): la Fase 3 se da por terminada solo si todas pasan."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from . import oro, privacidad, sellado
from .config import ANIO_SELLADO, ANIOS, Umbrales, cargar_umbrales


def _json(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf8"))


def columnas_indebidas(dir_oro: Path, primer_anio: int) -> list[str]:
    """Columnas prohibidas o solo de sensibilidad (como NIVEL_CUIDADO_INGRESO, R9/D3) presentes en las matrices o en los predictores de Oro."""
    cols = set()
    for f in ("matriz_mortalidad.parquet", "matriz_estadia.parquet", f"oro_predictores_{primer_anio}.parquet"):
        cols |= set(pq.ParquetFile(Path(dir_oro) / f).schema_arrow.names)
    return sorted(cols & (set(oro.PROHIBIDAS) | set(oro.SOLO_SENSIBILIDAD)))


def puerta(id_, nombre, ok, detalle):
    return {"puerta": id_, "nombre": nombre, "estado": "PASS" if ok else "FAIL", "detalle": detalle}


def verificar(capas: Path, salidas: Path, anios: list[int], u: Umbrales | None = None) -> pl.DataFrame:
    u = u or cargar_umbrales()
    capas, salidas = Path(capas), Path(salidas)
    tablas = salidas / "tablas"
    out = []
    # P1 Bronce
    rb = [_json(capas / "bronce" / f"reporte_bronce_{a}.json") for a in anios]
    total = sum(r["filas_leidas"] for r in rb)
    lineas = sum(r["lineas_datos"] for r in rb)
    ok1 = all(r["cuadra"] and r["columnas_origen"] == 129 for r in rb)
    if len(anios) == len(ANIOS):
        ok1 = ok1 and total == u.referencias["total_egresos"] and lineas == u.referencias["lineas_datos"]
    out.append(puerta("P1", "Bronce", ok1, f"filas leídas {total:,}; líneas de datos {lineas:,}; rechazadas {sum(r['filas_rechazadas'] for r in rb)}; esquema de 129 columnas en {len(rb)} archivos"))
    # P2 Plata
    rp = [_json(capas / "plata" / f"reporte_plata_{a}.json") for a in anios]
    ok2 = all(r["cuadra"] for r in rp) and (tablas / "plata_anulados.csv").exists()
    out.append(puerta("P2", "Plata", ok2, f"{sum(r['filas_plata'] for r in rp):,} filas en Plata = Bronce; tabla de valores anulados por regla y año presente"))
    # P3 Cascada: única cohorte, igual a la Fase 2 v1.0 cifra por cifra (cascada y opción B de D14)
    comp = pl.read_csv(tablas / "comparacion_cascada_fase2.csv", infer_schema=False)
    dif = comp.filter(pl.col("coincide") != "true")
    cc = _json(tablas / "cascada_cuadra.json") if (tablas / "cascada_cuadra.json").exists() else {"todas_cuadran": False}
    rt = tablas / "comparacion_traslados_fase2.csv"
    ct = pl.read_csv(rt, infer_schema=False) if rt.exists() else pl.DataFrame({"coincide": ["false"]})
    dif_t = ct.filter(pl.col("coincide") != "true").height
    ok3 = comp.height > 0 and dif.height == 0 and cc["todas_cuadran"] and dif_t == 0
    out.append(puerta("P3", "Cascada", ok3, f"cascada de la Fase 3 v1.0: {comp.height} cifras comparadas con la Fase 2 v1.0, {dif.height} distintas; "
                                              f"opción B de D14: {ct.height} cifras comparadas, {dif_t} distintas; la cascada cuadra en todos los años: "
                                              f"{'sí' if cc['todas_cuadran'] else 'no'}"))
    # P4 Oro
    cols_m = set(pq.ParquetFile(capas / "oro" / "matriz_mortalidad.parquet").schema_arrow.names) | set(pq.ParquetFile(capas / "oro" / "matriz_estadia.parquet").schema_arrow.names)
    prohibidas = columnas_indebidas(capas / "oro", anios[0])
    n_pred = len([c for c in cols_m if c in oro.PREDICTORES])
    dic = pl.read_csv(salidas / "tablas" / "diccionario_oro.csv", infer_schema=False)
    sin_fila = sorted(c for c in cols_m if c not in set(dic["columna"].to_list()))
    cols_s = set(pq.ParquetFile(capas / "oro" / "matriz_sensibilidad.parquet").schema_arrow.names)
    sin_fila += sorted(c for c in cols_s if c not in set(dic["columna"].to_list()))
    ok4 = not prohibidas and not sin_fila and n_pred == len(oro.PREDICTORES) == 39 and "NIVEL_CUIDADO_INGRESO" in cols_s
    out.append(puerta("P4", "Oro", ok4, f"predictores del modelo principal: {n_pred} (deben ser 39); variables prohibidas o solo de sensibilidad (entre ellas "
                                          f"NIVEL_CUIDADO_INGRESO) en las matrices o los predictores: {len(prohibidas)}{' ' + str(prohibidas) if prohibidas else ''}; "
                                          f"columnas sin fila en el diccionario: {len(sin_fila)}"))
    # P5 Sellado
    reg = pl.read_csv(sellado.ruta_registro(), infer_schema=False) if sellado.ruta_registro().exists() else pl.DataFrame({"evento": [], "concedido": []})
    # solo cuentan las lecturas posteriores al último sellado de esta corrida: el registro es acumulativo y guarda también la apertura única de
    # 2024 en la Fase 5 (19-10-2026), que no es una lectura de la Fase 3
    lecturas = reg.filter(pl.col("evento").is_in(["lectura_desenlace", "lectura_enmascarada_cohorte"]) & (pl.col("concedido") == "si")) if reg.height else reg
    sellos = reg.filter(pl.col("evento") == "escritura_sellada")["momento_utc"].to_list() if reg.height else []
    desde = max(sellos) if sellos else ""
    lect = lecturas.filter(pl.col("momento_utc") >= desde).height if lecturas.height else 0
    previas = lecturas.height - lect
    y24 = 0
    for f in ("desenlace_mortalidad.parquet", "desenlace_estadia.parquet", "desenlace_mortalidad_opcion_b.parquet"):
        ids = pl.read_parquet(capas / "oro" / f, columns=["ID_EPISODIO"])["ID_EPISODIO"]
        y24 += ids.str.starts_with(f"{ANIO_SELLADO}-").sum()
    ok5 = lect == 0 and y24 == 0
    out.append(puerta("P5", "Sellado", ok5, f"lecturas del desenlace de 2024 concedidas desde el sellado de esta corrida: {lect} (anteriores, de otras fases: {previas}); episodios de 2024 en los archivos de desenlace: {y24}"))
    # P6 Privacidad
    ocultos = tuple(["registro_accesos.csv", "pytest_resumen.json"])
    hall = privacidad.escanear_carpeta(salidas, int(u["celda_minima"]), excluir_archivos=ocultos)
    sin_fecha_nac = "FECHA_NACIMIENTO" not in cols_m and "FECHA_NACIMIENTO" not in set(pq.ParquetFile(capas / "oro" / "oro_predictores_2023.parquet").schema_arrow.names)
    ok6 = not hall and sin_fecha_nac
    out.append(puerta("P6", "Privacidad", ok6, f"archivos de salida con RUT, fechas completas o celdas de 1 a 9 casos: {len(hall)}; fecha de nacimiento ausente en Oro: {'sí' if sin_fecha_nac else 'no'}"))
    # P7 Sin fuga
    par = _json(capas / "oro" / "verificacion_vocabularios.json")
    ok7 = par["identicos"] and par["tope_con_entrenamiento"] == par["tope_registrado"]
    out.append(puerta("P7", "Sin fuga de información", ok7, f"vocabularios aprendidos solo con {min(u.anios_aprendizaje)}–{max(u.anios_aprendizaje)}: {'sí' if par['identicos'] else 'no'}; tope de estadía {par['tope_registrado']} días, calculado solo con los años de aprendizaje"))
    # P8 Reproducibilidad
    py = _json(tablas / "pytest_resumen.json") if (tablas / "pytest_resumen.json").exists() else {"pasaron": 0, "fallaron": 1}
    det = _json(tablas / "determinismo.json") if (tablas / "determinismo.json").exists() else {"archivos": 0, "iguales": 0}
    ok8 = py["fallaron"] == 0 and py["pasaron"] > 0 and det["archivos"] > 0 and det["archivos"] == det["iguales"]
    out.append(puerta("P8", "Reproducibilidad", ok8, f"pruebas automáticas: {py['pasaron']} pasaron, {py['fallaron']} fallaron; {det['iguales']} de {det['archivos']} archivos idénticos (SHA-256) en dos corridas completas; pico de RAM {det.get('pico_ram_gb', 'n/d')} GB"))
    # P9 Tabla hospital-año: mismas cifras que la Fase 2 v1.0
    rh = tablas / "comparacion_hospital_fase2.csv"
    if rh.exists():
        ch = pl.read_csv(rh)
        n_c, n_d = int(ch["celdas_comparadas"].sum()), int(ch["celdas_distintas"].sum())
        ok9 = n_c > 0 and n_d == 0 and (capas / "oro" / "hospital_anio.parquet").exists()
        det9 = f"{n_c:,} celdas (hospital, año e indicador) comparadas con v1_hospital_indicador.csv de la Fase 2 v1.0; {n_d} distintas"
    else:
        ok9, det9 = False, "no se encontró la tabla hospital-año o v1_hospital_indicador.csv de la Fase 2 v1.0 (correr antes la Fase 2 v1.0)"
    out.append(puerta("P9", "Tabla hospital-año", ok9, det9))
    return pl.DataFrame(out)
