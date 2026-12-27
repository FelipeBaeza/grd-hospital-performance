"""Las ocho puertas de calidad de la Fase 4 v1.1 (G1 a G8). Cada una se recalcula desde lo que quedó escrito, no desde lo que se recuerda."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from . import eleccion, indicador, privacidad
from .candidatos import AMPLIADA, SIMPLE
from .config import RAIZ, sha256_archivo
from .datos import PREDICTORES, PROHIBIDAS, SOSPECHOSAS, SPLITS_PERMITIDOS, predictores_del_diccionario

TAREAS = ("mortalidad", "estadia")
PERDIDA = {"mortalidad": "log_loss", "estadia": "devianza_poisson"}
LLAMADAS_SELLADAS = re.compile(r"leer_desenlace|marca_cohorte_d_2024|FASE3_AUTORIZA|sello_cripto|desenlace_2024|anio_prueba\b(?!\s*=)")
COLUMNAS_IDENTIFICADORAS = {"COD_HOSPITAL", "cod_hospital", "h", "hospital", "ID_EPISODIO", "ID_PACIENTE_NUM"}
EXCLUIR_PRIVACIDAD = ("pytest_resumen.json", "contrato_entrada.csv")


def _j(r: Path):
    return json.loads(Path(r).read_text(encoding="utf8"))


def _p(id_: str, nombre: str, ok: bool, detalle: str) -> dict:
    return {"puerta": id_, "nombre": nombre, "estado": "PASS" if ok else "FAIL", "detalle": detalle}


def codigo_que_toca_2024(raiz: Path = RAIZ) -> list[str]:
    """Archivos de código de la Fase 4 que llaman al cortafuegos de 2024 de la Fase 3 (se excluye este módulo, que define el patrón)."""
    archivos = list((raiz / "modelado").glob("*.py")) + list(raiz.glob("*.py"))
    return [f.name for f in archivos if f.name != "verificacion.py" and LLAMADAS_SELLADAS.search(f.read_text(encoding="utf8"))]


def columnas_identificadoras(salidas: Path) -> list[str]:
    malas = []
    for ruta in sorted(Path(salidas).rglob("*.csv")):
        cab = set(pd.read_csv(ruta, nrows=0).columns)
        if cab & COLUMNAS_IDENTIFICADORAS:
            malas.append(ruta.name)
    return malas


def verificar(trabajo: Path, salidas: Path, reglas, modelos: Path, registro_fase3: Path) -> pd.DataFrame:
    tablas = salidas / "tablas"
    out = []
    c = _j(trabajo / "contrato.json")

    # G1 Entrada íntegra (34 predictores, filas completas y mortalidad principal sin HD)
    filas_ok = all(c["matrices"][t]["filas"] == c["filas_esperadas"][t] for t in TAREAS)
    mort_p_ok = c["matrices"]["mortalidad"].get("filas_principal") == c["filas_esperadas"].get("mortalidad_principal")
    necesarias = {"matriz_mortalidad", "matriz_estadia", "desenlace_mortalidad", "desenlace_estadia"}
    huellas_ok = necesarias <= set(c["huellas"]) and all(len(v) == 64 for v in c["huellas"].values())
    pred_ok = len(PREDICTORES) == reglas.contrato["n_predictores"] == c["n_predictores"]
    out.append(_p(
        "G1",
        "Entrada íntegra",
        filas_ok and mort_p_ok and huellas_ok and pred_ok and c["fase3_puertas_pass"],
        f"Fase 3 v1.0 con P1 a P9 en PASS: {'sí' if c['fase3_puertas_pass'] else 'no'}; filas mortalidad {c['matrices']['mortalidad']['filas']:,} "
        f"(sin HD {c['matrices']['mortalidad'].get('filas_principal', 0):,}, esperado {c['filas_esperadas'].get('mortalidad_principal', 0):,}) "
        f"y estadía {c['matrices']['estadia']['filas']:,} (esperado {c['filas_esperadas']['estadia']:,}); "
        f"{len(c['huellas'])} huellas SHA-256 de entrada; {len(PREDICTORES)} predictores",
    ))

    # G2 2024 sin leer en esta fase; registro de accesos completo
    antes = c["registro_accesos"]
    existe = registro_fase3.exists()
    despues = sha256_archivo(registro_fase3) if existe else "no existe"
    sin_cambio = existe and antes["sha256"] == despues
    hasta_2023 = all(max(c["matrices"][t]["anios"]) <= reglas.particion["anio_calibracion"] and set(c["matrices"][t]["splits"]) <= SPLITS_PERMITIDOS for t in TAREAS)
    toca = codigo_que_toca_2024()
    out.append(_p(
        "G2",
        "2024 sin leer en la Fase 4",
        sin_cambio and hasta_2023 and not toca,
        f"registro de accesos de la Fase 3 presente y sin cambios durante la Fase 4: {'sí' if sin_cambio else 'no'}; años en las matrices: "
        f"{min(min(c['matrices'][t]['anios']) for t in TAREAS)}–{max(max(c['matrices'][t]['anios']) for t in TAREAS)}; código que llame al "
        f"cortafuegos de 2024: {len(toca)}; aperturas previas de 2024 que el registro conserva: {antes['aperturas_2024_previas']} "
        "(exposición previa que la Fase 5 declara)",
    ))

    # G3 Lista blanca e integridad (34 predictores sin sospechosas)
    perm = set(predictores_del_diccionario()) - set(SOSPECHOSAS)
    lista_ok = set(PREDICTORES) <= perm
    proh = []
    for t in TAREAS:
        proh += _j(trabajo / f"integridad_{t}.json")["prohibidas_en_contribuciones"]
    h = pd.DataFrame(_j(trabajo / "integridad_hospital.json")["resultados"])
    h_ok = len(h) == 3 and "34 predictores" in set(h["modelo_auxiliar"])
    g34 = h.loc[h["modelo_auxiliar"] == "34 predictores", "ganancia_bits"]
    gsc = h.loc[h["modelo_auxiliar"] == "sin condicionales", "ganancia_bits"]
    out.append(_p(
        "G3",
        "Lista blanca e integridad",
        lista_ok and not proh and h_ok and not (set(PREDICTORES) & set(PROHIBIDAS)),
        f"{len(PREDICTORES)} predictores (sin las 5 sospechosas), todos permitidos o condicionales: {'sí' if lista_ok else 'no'}; "
        f"variables prohibidas en las contribuciones: {len(proh)}; información sobre el hospital más allá de edad y sexo: "
        f"{float(g34.iloc[0]) if len(g34) else float('nan'):.3f} bits por egreso con las condicionales y "
        f"{float(gsc.iloc[0]) if len(gsc) else float('nan'):.3f} sin ellas (se informa; sin umbral registrado)",
    ))

    # G4 Comparación justa: mismos pliegues y mismas filas para simple y ampliada (más constante)
    ok4, det4 = True, []
    for t in TAREAS:
        simple, ampliada = SIMPLE[t], AMPLIADA[t]
        pl_ = pd.read_csv(tablas / f"comparacion_pliegues_{t}.csv")
        tres = {"constante", simple, ampliada}
        for k in ("1", "2"):
            sub = pl_[pl_["pliegue"].str.startswith(k)]
            ok4 &= (set(sub["candidato"]) == tres) and (sub["n"].nunique() == 1)
        c23 = pd.read_csv(tablas / f"comparacion_2023_{t}.csv")
        ok4 &= c23["n"].nunique() == 1 and tres <= set(c23["candidato"])
        det4.append(f"{t}: mismos pliegues (2021 y 2022) y mismas {int(c23['n'].iloc[0]):,} filas de 2023 para constante, {simple} y {ampliada}")
    out.append(_p("G4", "Comparación justa", ok4, "; ".join(det4)))

    # G5 Elección declarada: misma huella de reglas y la regla, aplicada de nuevo desde lo escrito, da el mismo ganador
    ok5, det5 = reglas.huella() == c["huella_reglas"], []
    for t in TAREAS:
        e = _j(trabajo / f"eleccion_{t}.json")
        simple, ampliada = e["simple"], e["ampliada"]
        ts = pd.read_parquet(trabajo / "hospitales" / f"hospital_2023_{t}_{simple}.parquet")
        ta = pd.read_parquet(trabajo / "hospitales" / f"hospital_2023_{t}_{ampliada}.parquet")
        conc = indicador.concordancia(ts, ta)
        pl_ = pd.read_csv(tablas / f"comparacion_pliegues_{t}.csv")
        clave_p = PERDIDA[t]
        ps = float(pl_.loc[pl_["candidato"] == simple, clave_p].mean())
        pa = float(pl_.loc[pl_["candidato"] == ampliada, clave_p].mean())
        rep = eleccion.aplicar_regla(simple, ampliada, conc, ps, pa, reglas.eleccion)
        ok5 &= (
            rep["estado"] == "elegido"
            and rep["ganador"] == e["regla"]["ganador"]
            and abs(conc["kappa"] - e["concordancia"]["kappa"]) < 1e-12
        )
        det5.append(f"{t}: {e['regla']['ganador']} ({e['regla']['motivo']})")
    out.append(_p("G5", "Elección declarada", ok5, "reglas con la misma huella que al inicio; la regla única v1.1, aplicada de nuevo desde lo escrito, da el mismo ganador: " + "; ".join(det5)))

    # G6 Calibración en 2023, fuera de muestra
    ok6, det6 = True, []
    for t in TAREAS:
        k = _j(trabajo / f"calibracion_{t}.json")
        m = k["metricas_fuera_de_muestra"]
        ok6 &= k["cumple_oe"] and k["cumple_pendiente"]
        det6.append(f"{t} ({k['modelo']}, {k['metodo']}): O/E {m['oe_global']:.3f}" + (f", pendiente {m['pendiente']:.3f}" if t == "mortalidad" else ""))
    out.append(_p(
        "G6",
        "Calibración en 2023",
        ok6,
        f"recalibrada fuera de muestra por 5 bloques de tiempo; O/E entre {reglas.eleccion['v4_min']} y {reglas.eleccion['v4_max']} "
        f"y pendiente entre {reglas.umbrales['pendiente_min']} y {reglas.umbrales['pendiente_max']}: " + "; ".join(det6),
    ))

    # G7 Reproducibilidad
    r = _j(trabajo / "reproducibilidad.json")
    dif = max(max(v["max_dif_entrenamientos"], v["max_dif_recarga"], v["max_dif_prediccion_calibrada"]) for v in r.values())
    py = _j(trabajo / "pytest_resumen.json") if (trabajo / "pytest_resumen.json").exists() else {"pasaron": 0, "fallaron": 1}
    tiempos = pd.read_csv(tablas / "tiempos_etapas_fase4.csv")
    ram = float(tiempos["pico_ram_gb"].max())
    completa = not c.get("fase4_muestra")
    out.append(_p(
        "G7",
        "Reproducibilidad",
        dif <= 1e-9 and py["fallaron"] == 0 and py["pasaron"] > 0 and completa,
        f"dos entrenamientos y una recarga dan predicciones idénticas (diferencia máxima {dif:.1e}); pruebas: {py['pasaron']} pasaron, "
        f"{py['fallaron']} fallaron; corrida con todos los datos (sin FASE4_MUESTRA): {'sí' if completa else 'no'}; pico de memoria {ram:.2f} GB",
    ))

    # G8 Congelamiento y privacidad (incluye factores_pares.json en el manifiesto)
    man = _j(modelos / "manifiesto.json")
    ok8, n_arch = man["huella_reglas"] == reglas.huella(), 0
    tiene_fp = "pares" in man["archivos"] and "factores_pares" in man["archivos"]["pares"] and (modelos / "factores_pares.json").exists()
    ok8 &= tiene_fp
    for d in man["archivos"].values():
        for x in d.values():
            n_arch += 1
            ok8 &= sha256_archivo(modelos / x["ruta"]) == x["sha256"]
    fichas = all((modelos / t / "ficha_modelo.md").exists() for t in TAREAS)
    hall = privacidad.escanear_carpeta(salidas, reglas.umbrales["celda_minima"], excluir_archivos=EXCLUIR_PRIVACIDAD)
    ident = columnas_identificadoras(salidas)
    out.append(_p(
        "G8",
        "Congelamiento y privacidad",
        ok8 and fichas and not hall and not ident,
        f"{n_arch} archivos congelados con huella SHA-256 verificada (incluye factores_pares.json: {'sí' if tiene_fp else 'no'}); "
        f"fichas de modelo: {'sí' if fichas else 'no'}; archivos de salida con RUT, fechas completas o celdas de 1 a 9 casos: {len(hall)}; "
        f"tablas de salida con códigos de hospital o de egreso: {len(ident)}",
    ))
    return pd.DataFrame(out)
