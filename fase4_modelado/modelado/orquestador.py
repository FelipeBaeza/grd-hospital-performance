"""Orquesta la Fase 4 v1.1 (única versión vigente; v1.0 archivada en archivo/fase4_v1.0).

Etapas, en orden (se pueden correr por tramos con ``--etapas``; cada etapa retoma lo que ya está hecho):

  contrato        G1: Fase 3 v1.0 en PASS, cohorte coincide (2.472.702 / 2.389.326 sin HD en mortalidad; 2.167.748 en estadía),
                  34 predictores, huellas de entradas, reglas y registro de accesos. Rechaza carpetas de trabajo con otra huella de reglas.
  pliegues        Dos pliegues hacia adelante (2019–20 → 2021, 2019–21 → 2022) para simple, ampliada y constante (LightGBM no).
                  Guarda cada ajuste y el modelo del pliegue 2 (sirve para V3 en 2022). Escribe ``combinaciones_{tarea}.csv``.
  finales         Modelos simple y ampliada entrenados con 2019–2022; predicción cruda de 2023 y, con el pliegue 2 guardado, de 2022.
  eleccion        2023 recalibrado fuera de muestra (5 bloques: ``curva_riesgo_edad`` en mortalidad, ``curva_media`` en estadía),
                  O/E por hospital, concordancia, V4 informativo para ambas versiones, y regla única v1.1 (si no son equivalentes,
                  estado ``consultar`` y se detiene con mensaje claro).
  calibracion     Del modelo elegido: deciles, grupos de pares, O/E nacional por año (DF4-2), V3 (2022 → 2023) y coherencia clínica.
  sensibilidades  Variantes del TOML (simple, lightgbm con hiperparámetros v1.0, hospitalizacion_domiciliaria con tabla anónima
                  H01..., con_sospechosas, sin_comorbilidades, S2–S6, S11, S12) y tabla de subgrupos del anexo ``subgrupos_2023_{tarea}.csv``.
  integridad      ¿Se adivina el hospital con los 34 predictores? (bits sobre edad y sexo); contribuciones por variable.
  congelar        Modelo elegido + recalibrador ajustado con todo 2023 + ``factores_pares.json``, manifiesto con SHA-256, fichas;
                  dos entrenamientos y una recarga para verificar reproducibilidad exacta.
  verificacion    Puertas G1 a G8.

Lo que tiene códigos de hospital o filas por egreso queda en la carpeta de trabajo (uso interno). ``salidas`` solo recibe agregados.
El desenlace de 2024 no se lee en esta fase.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl

from . import calibracion, congelar, eleccion, indicador, integridad, pares, privacidad, sensibilidades
from .candidatos import AMPLIADA, SIMPLE, Modelo, entrenar
from .config import DIR_MODELOS, DIR_SALIDAS, RAIZ, RUTA_LIGHTGBM_V10, TABLAS_FASE3, cargar_reglas, sha256_archivo
from .datos import (
    ELIX,
    PREDICTORES,
    PROHIBIDAS,
    cargar_matriz,
    descripciones_diccionario,
    fechas_ingreso,
    grupos_de_pares,
    huellas_entrada,
)
from .metricas import metricas_estadia, metricas_mortalidad
from .validacion import mascaras_finales, pliegues

ETAPAS = ("contrato", "pliegues", "finales", "eleccion", "calibracion", "sensibilidades", "integridad", "congelar", "verificacion")
TAREAS = ("mortalidad", "estadia")
REGISTRO_FASE3 = TABLAS_FASE3 / "registro_accesos.csv"
PERDIDA = {"mortalidad": "log_loss", "estadia": "devianza_poisson"}
Z_95 = 1.959963984540054

BINS_EDAD = [17, 29, 39, 49, 59, 69, 79, 89, 250]
ETIQUETAS_EDAD = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89", "90+"]
ORDEN_GRUPOS_RIESGO = ["1 a 3", "4", "5", "6", "7", "8", "9", "10"]
ORDEN_MITAD_RIESGO = ["menor", "mayor"]
ORDEN_NCOM = ["0", "1", "2", "3", "4 o más"]


# --------------------------------------------------------------------------------------------- utilidades
def pico_ram_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def jw(ruta: Path, obj) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_a_json), encoding="utf8")


def _a_json(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, pd.DataFrame):
        return x.to_dict("records")
    return str(x)


def jr(ruta: Path):
    return json.loads(Path(ruta).read_text(encoding="utf8"))


def csv(df: pd.DataFrame, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=False)


def met(tarea: str, y, p, ref=None) -> dict:
    return metricas_mortalidad(y, p, ref) if tarea == "mortalidad" else metricas_estadia(y, p)


def tipos(tarea: str) -> tuple[str, str]:
    return SIMPLE[tarea], AMPLIADA[tarea]


def _incluir_hd_principal(tarea: str, reglas) -> bool:
    if tarea == "mortalidad":
        return not bool(reglas.cohorte.get("excluir_hd_mortalidad", True))
    return False


def _params_candidato(tarea: str, tipo: str, reglas) -> dict:
    m = reglas.modelos
    if tipo == "logistica_simple":
        return {"C": float(m["c_logistica"])}
    if tipo == "logistica_ampliada":
        return {
            "C": float(m["c_logistica"]),
            "combinaciones": [list(p) for p in reglas.combinaciones["mortalidad"]],
            "frecuencia_minima": int(m["frecuencia_minima_combinacion"]),
        }
    if tipo == "poisson_simple":
        return {"alpha": float(m["alpha_poisson"])}
    if tipo == "poisson_ampliada":
        return {
            "alpha": float(m["alpha_poisson"]),
            "combinaciones": [list(p) for p in reglas.combinaciones["estadia"]],
            "frecuencia_minima": int(m["frecuencia_minima_combinacion"]),
        }
    raise ValueError(f"candidato no lineal o desconocido: {tipo}")


def _config_lightgbm(tarea: str) -> dict:
    return jr(RUTA_LIGHTGBM_V10)[tarea]


def a_establecimientos(conc: dict) -> dict:
    """En las tablas de ``salidas`` los conteos de hospitales se llaman «establecimientos»: no son conteos de personas (DT04 se aplica a personas)."""
    nombres = {"hospitales": "establecimientos", "n_elegibles": "establecimientos_elegibles"}
    return {nombres.get(k, k): v for k, v in conc.items()}


def concordancia_extendida(base: pd.DataFrame, otra: pd.DataFrame) -> dict:
    """Concordancia de ``indicador.concordancia`` más ``n_dif_005`` y ``n_dif_010`` (establecimientos con |ΔO/E| > 0,05 y > 0,10)."""
    c = indicador.concordancia(base, otra)
    mm = base[["h", "oe"]].merge(otra[["h", "oe"]], on="h", suffixes=("_b", "_o"))
    dif = np.abs(mm["oe_b"].to_numpy(float) - mm["oe_o"].to_numpy(float)) if len(mm) else np.array([], dtype=float)
    return {
        **c,
        "n_dif_005": int((dif > 0.05).sum()) if len(dif) else 0,
        "n_dif_010": int((dif > 0.10).sum()) if len(dif) else 0,
    }


def grupos_para_salidas(g: pd.DataFrame, minimo: int) -> pd.DataFrame:
    """O/E por grupo de pares para ``salidas``: sin grupos de menos de ``minimo`` egresos (DT04)."""
    return g[g["n_egresos"] >= minimo].rename(columns={"hospitales": "establecimientos"}).reset_index(drop=True)


def _registro_accesos() -> dict:
    if not REGISTRO_FASE3.exists():
        return {"existe": False, "sha256": "no existe", "filas": 0, "aperturas_2024_previas": 0}
    r = pd.read_csv(REGISTRO_FASE3)
    ap = int(((r["evento"] == "lectura_desenlace") & (r["anio"].astype(str) == "2024") & (r["concedido"].astype(str) == "si")).sum())
    return {"existe": True, "sha256": sha256_archivo(REGISTRO_FASE3), "filas": int(len(r)), "aperturas_2024_previas": ap}


def _verificar_huella_trabajo(trabajo: Path, reglas) -> None:
    """Se detiene sin escribir nada si ``trabajo`` ya contiene un contrato generado con otra huella de reglas."""
    ruta = trabajo / "contrato.json"
    if ruta.exists():
        prev = jr(ruta)
        if prev.get("huella_reglas") != reglas.huella():
            raise SystemExit(
                f"[contrato] la carpeta de trabajo {trabajo} ya contiene un contrato con otra huella de reglas "
                f"({prev.get('huella_reglas')} != {reglas.huella()}). Deteniendo sin escribir; usa una carpeta limpia."
            )


def _limpiar_nombre_clinico(var: str, desc: str) -> str:
    if var.startswith("ELIX_"):
        s = re.sub(r"^Elixhauser:\s*", "", desc)
        s = re.sub(r"\s*\(solo diagnósticos secundarios\)\s*$", "", s)
        return s.strip()
    return desc.strip()


def _escribir_tabla_combinaciones(tarea: str, reglas, salidas: Path) -> None:
    descs = descripciones_diccionario()
    filas = []
    for i, par in enumerate(reglas.combinaciones[tarea], start=1):
        v1, v2 = str(par[0]), str(par[1])
        n1 = _limpiar_nombre_clinico(v1, descs.get(v1, v1))
        n2 = _limpiar_nombre_clinico(v2, descs.get(v2, v2))
        filas.append({
            "orden": i,
            "tarea": tarea,
            "variable_1": v1,
            "nombre_clinico_1": n1,
            "variable_2": v2,
            "nombre_clinico_2": n2,
            "combinacion": f"{v1} x {v2}",
        })
    csv(pd.DataFrame(filas), salidas / "tablas" / f"combinaciones_{tarea}.csv")


def _ncom_26(df: pd.DataFrame) -> np.ndarray:
    cols_e = [c for c in ELIX if c in df.columns]
    return np.clip(df[cols_e].to_numpy(dtype=np.int16).sum(axis=1), 0, 4).astype(np.int8)


def _fila_oe_subgrupo(tarea: str, obs: float, esp: float, disp: float = 1.0) -> dict[str, float]:
    oe = float(obs / esp) if esp > 0 else float("nan")
    if tarea == "mortalidad":
        lo, hi = indicador.ic_poisson(np.array([obs], dtype=np.float64), np.array([esp], dtype=np.float64))
        inf, sup = float(lo[0]), float(hi[0])
    else:
        se = float(np.sqrt(max(disp, 1.0) / max(esp, indicador.EPS))) if esp > 0 else float("nan")
        inf = float(max(0.0, oe - Z_95 * se)) if np.isfinite(se) else float("nan")
        sup = float(oe + Z_95 * se) if np.isfinite(se) else float("nan")
    return {
        "observadas": float(obs),
        "esperadas": float(esp),
        "oe": oe,
        "ic95_inf": inf,
        "ic95_sup": sup,
    }


def _construir_subgrupos_2023(
    tarea: str,
    modelos_preds: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]],
    y: np.ndarray,
    edad: np.ndarray,
    ncom: np.ndarray,
    minimo: int = 10,
) -> pd.DataFrame:
    """Tabla del anexo ``subgrupos_2023_{tarea}.csv`` para principal, simple y lightgbm × momento × dimensión."""
    y = np.asarray(y, dtype=np.float64)
    edad_lbl = pd.cut(np.asarray(edad, dtype=np.float64), BINS_EDAD, labels=ETIQUETAS_EDAD).astype(str).to_numpy()
    nco = pd.Series(ncom).astype(int).astype(str).replace("4", "4 o más").to_numpy()

    partes: list[pd.DataFrame] = []
    for rol, nom_mod, p_cruda, p_antes, p_despues in modelos_preds:
        p_cruda = np.asarray(p_cruda, dtype=np.float64)
        p_antes = np.asarray(p_antes, dtype=np.float64)
        p_despues = np.asarray(p_despues, dtype=np.float64)
        dec = pd.qcut(pd.Series(p_cruda).rank(method="first"), 10, labels=False).to_numpy() + 1
        rg = np.where(dec <= 3, "1 a 3", dec.astype(str))
        mitad = np.where(dec <= 5, "menor", "mayor")

        momentos = [
            ("cruda", p_cruda, indicador.dispersion(tarea, y, p_cruda)),
            ("antes_ajuste_nacional", p_antes, indicador.dispersion(tarea, y, p_antes)),
            ("despues_ajuste_nacional", p_despues, indicador.dispersion(tarea, y, p_despues)),
        ]
        dims = [
            ("grupo de riesgo", rg, ORDEN_GRUPOS_RIESGO),
            ("mitad de riesgo", mitad, ORDEN_MITAD_RIESGO),
            ("edad", edad_lbl, ETIQUETAS_EDAD),
            ("comorbilidades (de 26)", nco, ORDEN_NCOM),
        ]
        for nom_mom, vec, disp in momentos:
            for nom_dim, arr_g, orden in dims:
                presentes = set(pd.unique(arr_g))
                filas_d = []
                for k in orden:
                    if k not in presentes:
                        continue
                    m = arr_g == k
                    n_g = int(m.sum())
                    if n_g < minimo:
                        continue
                    filas_d.append({
                        "rol": rol,
                        "modelo": nom_mod,
                        "momento": nom_mom,
                        "dimension": nom_dim,
                        "grupo": k,
                        "egresos": n_g,
                        **_fila_oe_subgrupo(tarea, float(y[m].sum()), float(vec[m].sum()), disp),
                    })
                if filas_d:
                    t_dim = pd.DataFrame(filas_d)
                    t_dim, _ = privacidad.suprimir_tabla_conteos(t_dim, "observadas", ("oe", "ic95_inf", "ic95_sup"), minimo)
                    partes.append(t_dim)
    return pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()


# --------------------------------------------------------------------------------------------- 1. contrato
def etapa_contrato(capas: Path, trabajo: Path, salidas: Path, reglas, avisar=print) -> None:
    _verificar_huella_trabajo(trabajo, reglas)
    avisar("[contrato] comprobando las entradas de la Fase 3 v1.0 para la Fase 4 v1.1")
    huellas = huellas_entrada(capas)
    filas = {}
    for t in TAREAS:
        df = pl.read_parquet(capas / "oro" / f"matriz_{t}.parquet", columns=["ID_EPISODIO", "ANIO_EGRESO", "SPLIT"])
        info_t = {"filas": df.height, "anios": sorted(df["ANIO_EGRESO"].unique().to_list()), "splits": sorted(df["SPLIT"].unique().to_list())}
        if t == "mortalidad" and reglas.cohorte.get("excluir_hd_mortalidad", True):
            dm = pl.read_parquet(capas / "oro" / "desenlace_mortalidad.parquet")
            if "ES_HOSP_DOMICILIARIA" in dm.columns:
                n_sin_hd = (
                    df.select(["ID_EPISODIO"])
                    .join(dm.select(["ID_EPISODIO", "ES_HOSP_DOMICILIARIA"]), on="ID_EPISODIO", how="inner")
                    .filter(pl.col("ES_HOSP_DOMICILIARIA").fill_null(0).cast(pl.Int8) != 1)
                    .height
                )
            else:
                n_sin_hd = df.height
            info_t["filas_principal"] = int(n_sin_hd)
        else:
            info_t["filas_principal"] = int(df.height)
        filas[t] = info_t

    f3 = TABLAS_FASE3 / "tabla_verificacion.csv"
    fase3 = pd.read_csv(f3) if f3.exists() else pd.DataFrame(columns=["puerta", "estado"])
    puertas = {f"P{i}" for i in range(1, 10)}
    fase3_ok = puertas <= set(fase3["puerta"]) and bool((fase3["estado"] == "PASS").all())
    esperado = {
        "mortalidad": int(reglas.contrato["filas_mortalidad"]),
        "estadia": int(reglas.contrato["filas_estadia"]),
        "mortalidad_principal": int(reglas.contrato["filas_mortalidad_principal"]),
    }
    muestra = os.environ.get("FASE4_MUESTRA")
    c = {
        "huellas": huellas,
        "matrices": filas,
        "filas_esperadas": esperado,
        "fase3_puertas_pass": fase3_ok,
        "fase3_puertas": fase3[["puerta", "estado"]].to_dict("records"),
        "registro_accesos": _registro_accesos(),
        "huella_reglas": reglas.huella(),
        "n_predictores": len(PREDICTORES),
        "fase4_muestra": muestra,
    }
    jw(trabajo / "contrato.json", c)
    csv(pd.DataFrame([{"archivo": k, "sha256": v} for k, v in huellas.items()]), salidas / "tablas" / "contrato_entrada.csv")
    no_coincide = [t for t in TAREAS if filas[t]["filas"] != esperado[t]]
    mort_p_mal = (filas["mortalidad"]["filas_principal"] != esperado["mortalidad_principal"])
    if not fase3_ok:
        raise SystemExit("[contrato] la tabla de verificación de la Fase 3 no tiene P1 a P9 en PASS: corre primero la Fase 3 v1.0")
    if (no_coincide or mort_p_mal) and not muestra:
        raise SystemExit(
            f"[contrato] la cohorte no coincide con la Fase 3 v1.0: mortalidad={filas['mortalidad']['filas']} "
            f"(principal sin HD={filas['mortalidad']['filas_principal']}, esperado={esperado['mortalidad_principal']}), "
            f"estadia={filas['estadia']['filas']} (esperado={esperado['estadia']})"
        )
    avisar(
        f"[contrato] filas: mortalidad {filas['mortalidad']['filas']:,} (sin HD: {filas['mortalidad']['filas_principal']:,}), "
        f"estadía {filas['estadia']['filas']:,}; predictores: {len(PREDICTORES)}; "
        f"aperturas previas de 2024 registradas: {c['registro_accesos']['aperturas_2024_previas']}"
    )


# --------------------------------------------------------------------------------------------- 2. pliegues
def _ruta_modelo(trabajo: Path, tarea: str, tipo: str, sufijo: str = "") -> Path:
    return trabajo / "finales" / f"{tarea}_{tipo}{sufijo}.joblib"


def _pliegues_constante(tarea: str, df: pd.DataFrame, reglas) -> list[dict]:
    mets = []
    for tr, va in pliegues(df, reglas):
        ref = float(df.loc[tr, "y"].mean())
        y = df.loc[va, "y"].to_numpy(dtype=np.float64)
        mets.append(met(tarea, y, np.full(len(y), ref, dtype=np.float64), ref))
    return mets


def etapa_pliegues(capas: Path, trabajo: Path, salidas: Path, reglas, tareas, avisar=print) -> None:
    semilla = reglas.semilla["maestra"]
    n_hilos = int(reglas.modelos["n_hilos"])
    for tarea in tareas:
        _escribir_tabla_combinaciones(tarea, reglas, salidas)
        df = cargar_matriz(capas, tarea, incluir_hd=_incluir_hd_principal(tarea, reglas))
        simple, ampliada = tipos(tarea)
        avisar(f"[pliegues] {tarea}: {len(df):,} filas ({simple} y {ampliada})")
        folds = pliegues(df, reglas)
        cons = _pliegues_constante(tarea, df, reglas)
        res_pliegues: dict[str, list[dict]] = {"constante": cons}

        for tipo in (simple, ampliada):
            params = _params_candidato(tarea, tipo, reglas)
            mets_tipo = []
            for k, (tr, va) in enumerate(folds):
                anio_val = 2021 if k == 0 else 2022
                ruta_p = trabajo / "pliegues" / f"{tarea}_{tipo}_pliegue{k + 1}.json"
                ruta_m2 = _ruta_modelo(trabajo, tarea, tipo, "_pliegue2")
                necesita_m2 = (k == 1) and (not ruta_m2.exists())
                if ruta_p.exists() and not necesita_m2:
                    mets_tipo.append(jr(ruta_p)["metricas"])
                    continue
                avisar(f"[pliegues] {tarea}/{tipo} pliegue {k + 1} ({anio_val}): entrenando con {int(tr.sum()):,} filas")
                train, valid = df[tr], df[va]
                m = entrenar(tipo, tarea, train, params, semilla + k, n_hilos=n_hilos)
                pred_v = m.predecir(valid)
                mm = met(tarea, valid["y"].to_numpy(float), pred_v, float(train["y"].mean()))
                jw(ruta_p, {
                    "tarea": tarea,
                    "tipo": tipo,
                    "pliegue": k + 1,
                    "anio_validacion": anio_val,
                    "n_entrenamiento": int(tr.sum()),
                    "n_validacion": int(va.sum()),
                    "params": params,
                    "extra": m.extra,
                    "metricas": mm,
                })
                if k == 1:
                    ruta_m2.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(m, ruta_m2)
                mets_tipo.append(mm)
                del m, train, valid, pred_v
                gc.collect()
            res_pliegues[tipo] = mets_tipo

        clave_p = PERDIDA[tarea]
        medias = {
            nom: float(np.mean([m_[clave_p] for m_ in lista]))
            for nom, lista in res_pliegues.items()
        }
        jw(trabajo / f"pliegues_{tarea}.json", {
            "tarea": tarea,
            "metrica_perdida": clave_p,
            "simple": simple,
            "ampliada": ampliada,
            "perdida_media_2021_2022": medias,
            "pliegues": res_pliegues,
        })
        filas = []
        for nom in ("constante", simple, ampliada):
            for k, mm in enumerate(res_pliegues[nom]):
                filas.append({"candidato": nom, "pliegue": f"{k + 1} ({'2021' if k == 0 else '2022'})", **mm})
        csv(pd.DataFrame(filas), salidas / "tablas" / f"comparacion_pliegues_{tarea}.csv")
        del df
        gc.collect()


# --------------------------------------------------------------------------------------------- 3. finales
def etapa_finales(capas: Path, trabajo: Path, salidas: Path, reglas, tareas, avisar=print) -> None:
    p, semilla = reglas.particion, reglas.semilla["maestra"]
    n_hilos = int(reglas.modelos["n_hilos"])
    for tarea in tareas:
        df = cargar_matriz(capas, tarea, incluir_hd=_incluir_hd_principal(tarea, reglas))
        ent, cal = mascaras_finales(df, reglas)
        tr = df[ent]
        c = df[cal].reset_index(drop=True)
        anio = df["ANIO_EGRESO"].to_numpy()
        f2_ent, f2_val = np.isin(anio, p["pliegue2_entrenamiento"]), anio == p["pliegue2_validacion"]
        d22 = df[f2_val].reset_index(drop=True)

        pred = pd.DataFrame({
            "ID_EPISODIO": c["ID_EPISODIO"].to_numpy(),
            "COD_HOSPITAL": c["COD_HOSPITAL"].astype(str).to_numpy(),
            "y": c["y"].to_numpy(float),
            "EDAD_ANIOS": c["EDAD_ANIOS"].to_numpy(float),
            "NCOM": _ncom_26(c),
        })
        pred["bloque"] = calibracion.bloques_temporales(
            fechas_ingreso(capas, c["ID_EPISODIO"].to_numpy(), p["anio_calibracion"]),
            reglas.recalibracion["bloques"],
        )
        pred["pred_constante"] = float(tr["y"].mean())
        pred22 = pd.DataFrame({"COD_HOSPITAL": d22["COD_HOSPITAL"].astype(str).to_numpy(), "y": d22["y"].to_numpy(float)})

        for tipo in tipos(tarea):
            params = _params_candidato(tarea, tipo, reglas)
            ruta = _ruta_modelo(trabajo, tarea, tipo)
            if ruta.exists():
                m = joblib.load(ruta)
            else:
                avisar(f"[finales] {tarea}/{tipo}: entrenando con 2019–2022 ({int(ent.sum()):,} filas)")
                m = entrenar(tipo, tarea, tr, params, semilla, n_hilos=n_hilos)
                ruta.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(m, ruta)
            pred[f"pred_{tipo}"] = m.predecir(c)
            del m
            gc.collect()

            ruta22 = _ruta_modelo(trabajo, tarea, tipo, "_pliegue2")
            if ruta22.exists():
                m22 = joblib.load(ruta22)
            else:
                avisar(f"[finales] {tarea}/{tipo}: entrenando modelo del pliegue 2 (2019–2021) para V3")
                m22 = entrenar(tipo, tarea, df[f2_ent], params, semilla + 1, n_hilos=n_hilos)
                ruta22.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(m22, ruta22)
            pred22[f"pred_{tipo}"] = m22.predecir(d22)
            del m22
            gc.collect()

        pred.to_parquet(trabajo / f"pred_2023_{tarea}.parquet", index=False)
        pred22.to_parquet(trabajo / f"pred_2022_{tarea}.parquet", index=False)
        del df, tr, c, d22
        gc.collect()


# --------------------------------------------------------------------------------------------- 4. elección (v1.1)
def esperado_indicador(y: np.ndarray, oof: np.ndarray, reglas) -> tuple[np.ndarray, float]:
    """DF4-2: el esperado del año se reescala para que el O/E nacional sea 1."""
    if reglas.recalibracion["reescalado_anual"]:
        return indicador.reescalar(y, oof)
    return np.asarray(oof, float), 1.0


def etapa_eleccion(capas: Path, trabajo: Path, salidas: Path, reglas, tareas, avisar=print) -> None:
    pares_h = grupos_de_pares(capas)
    ind, el = reglas.indicador, reglas.eleccion
    for tarea in tareas:
        simple, ampliada = tipos(tarea)
        metodo = reglas.recalibracion[tarea]
        clase_rec = calibracion.clase_metodo(tarea, metodo)
        pred = pd.read_parquet(trabajo / f"pred_2023_{tarea}.parquet")
        pl_json = jr(trabajo / f"pliegues_{tarea}.json")

        y = pred["y"].to_numpy(float)
        h = pred["COD_HOSPITAL"].astype(str).to_numpy()
        bloques = pred["bloque"].to_numpy()
        edad = pred["EDAD_ANIOS"].to_numpy(float)

        oof, tablas_h, filas_comp = {}, {}, []
        filas_comp.append({"candidato": "constante", "prediccion": "sin calibrar", "metodo_elegido": False, **met(tarea, y, pred["pred_constante"].to_numpy())})
        for tipo in (simple, ampliada):
            p_raw = pred[f"pred_{tipo}"].to_numpy(float)
            oof[tipo] = calibracion.fuera_de_muestra(p_raw, y, bloques, clase_rec, edad=edad)
            filas_comp.append({"candidato": tipo, "prediccion": "sin calibrar", "metodo_elegido": False, **met(tarea, y, p_raw)})
            filas_comp.append({"candidato": tipo, "prediccion": f"recalibrada fuera de muestra ({metodo})", "metodo_elegido": True, **met(tarea, y, oof[tipo])})
            e, f = esperado_indicador(y, oof[tipo], reglas)
            tabla, resumen = indicador.tabla_hospital(h, y, e, tarea, ind, pares_h)
            (trabajo / "hospitales").mkdir(parents=True, exist_ok=True)
            tabla.to_parquet(trabajo / "hospitales" / f"hospital_2023_{tarea}_{tipo}.parquet", index=False)
            if resumen["n_elegibles"] == 0:
                raise SystemExit(f"[eleccion] {tarea}/{tipo}: ningún hospital entra al embudo; revisar cruce con grupos de pares")
            tablas_h[tipo] = {"tabla": tabla, "resumen": {**resumen, "factor_reescalado": f}}
            pred[f"oof_{tipo}"] = oof[tipo]
            pred[f"esperado_{tipo}"] = e
        pred.to_parquet(trabajo / f"oof_2023_{tarea}.parquet", index=False)

        conc = concordancia_extendida(tablas_h[simple]["tabla"], tablas_h[ampliada]["tabla"])
        grupos_s = indicador.oe_por_grupo(h, y, pred[f"esperado_{simple}"].to_numpy(float), pares_h)
        grupos_a = indicador.oe_por_grupo(h, y, pred[f"esperado_{ampliada}"].to_numpy(float), pares_h)
        v4_s = eleccion.cumple_v4(grupos_s, ind["grupos_embudo"], el["v4_min"], el["v4_max"])
        v4_a = eleccion.cumple_v4(grupos_a, ind["grupos_embudo"], el["v4_min"], el["v4_max"])

        avisar(f"[eleccion] {tarea}: remuestreo de hospitales ({el['replicas_bootstrap']} réplicas)")
        boot = indicador.bootstrap_hospitales(tarea, y, h, {simple: oof[simple], ampliada: oof[ampliada]}, el["replicas_bootstrap"], el["semilla_bootstrap"])
        boot.to_parquet(trabajo / f"bootstrap_2023_{tarea}.parquet", index=False)

        p_med_s = float(pl_json["perdida_media_2021_2022"][simple])
        p_med_a = float(pl_json["perdida_media_2021_2022"][ampliada])
        regla = eleccion.aplicar_regla(simple, ampliada, conc, p_med_s, p_med_a, el)

        jw(trabajo / f"eleccion_{tarea}.json", {
            "simple": simple,
            "ampliada": ampliada,
            "metodo_recalibracion": metodo,
            "metodos_recalibracion": {simple: metodo, ampliada: metodo},
            "concordancia": conc,
            "v4_simple": v4_s,
            "v4_ampliada": v4_a,
            "oe_grupos_simple": grupos_s,
            "oe_grupos_ampliada": grupos_a,
            "perdida_media_2021_2022": {simple: p_med_s, ampliada: p_med_a},
            "regla": regla,
            "resumen_embudo": {k: v["resumen"] for k, v in tablas_h.items()},
        })

        icb = []
        for tipo in (simple, ampliada):
            b = boot[boot["modelo"] == tipo]
            for k in [col for col in b.columns if col not in ("replica", "modelo")]:
                lo, hi = indicador.ic(b[k])
                icb.append({"candidato": tipo, "metrica": k, "ic95_inf": lo, "ic95_sup": hi})
        csv(pd.DataFrame(filas_comp), salidas / "tablas" / f"comparacion_2023_{tarea}.csv")
        csv(pd.DataFrame(icb), salidas / "tablas" / f"comparacion_2023_ic_hospitales_{tarea}.csv")

        for suf, gdf in (("simple", grupos_s), ("ampliada", grupos_a)):
            g_pub = grupos_para_salidas(gdf, reglas.umbrales["celda_minima"])
            g_pub, _ = privacidad.suprimir_tabla_conteos(g_pub, "observado", ("oe",), reglas.umbrales["celda_minima"])
            csv(g_pub, salidas / "tablas" / f"oe_grupos_pares_{suf}_2023_{tarea}.csv")

        filas_el = [
            {"paso": 1, "criterio": f"kappa de las zonas ({simple} frente a {ampliada})", "valor": conc.get("kappa"), "umbral": f">= {el['kappa_min']}",
             "cumple": conc.get("kappa", np.nan) >= el["kappa_min"]},
            {"paso": 1, "criterio": "Spearman del O/E por hospital", "valor": conc.get("rho"), "umbral": f">= {el['rho_min']}",
             "cumple": conc.get("rho", np.nan) >= el["rho_min"]},
            {"paso": 1, "criterio": "establecimientos que cambian de zona", "valor": conc.get("cambian_zona"), "umbral": f"<= {el['max_cambios_zona']}",
             "cumple": conc.get("cambian_zona", 10 ** 6) <= el["max_cambios_zona"]},
            {"paso": 2, "criterio": f"pérdida media 2021–2022 ({PERDIDA[tarea]}): {simple} vs {ampliada}",
             "valor": f"{p_med_s:.6f} vs {p_med_a:.6f}", "umbral": "menor gana si son equivalentes", "cumple": regla["equivalente"]},
            {"paso": "informativo", "criterio": f"V4 {simple} (no decide)",
             "valor": ", ".join(f"{o:.3f}" for o in grupos_s[grupos_s["grupo_pares"].isin(ind["grupos_embudo"])]["oe"]),
             "umbral": f"entre {el['v4_min']} y {el['v4_max']}", "cumple": v4_s},
            {"paso": "informativo", "criterio": f"V4 {ampliada} (no decide)",
             "valor": ", ".join(f"{o:.3f}" for o in grupos_a[grupos_a["grupo_pares"].isin(ind["grupos_embudo"])]["oe"]),
             "umbral": f"entre {el['v4_min']} y {el['v4_max']}", "cumple": v4_a},
            {"paso": "resultado", "criterio": "estado / modelo elegido",
             "valor": regla["ganador"] if regla["estado"] == "elegido" else "consultar", "umbral": regla["motivo"], "cumple": regla["estado"] == "elegido"},
        ]
        csv(pd.DataFrame(filas_el), salidas / "tablas" / f"eleccion_{tarea}.csv")
        csv(
            pd.DataFrame([{"candidato": t, **a_establecimientos(v["resumen"]), "metodo_recalibracion": metodo} for t, v in tablas_h.items()]),
            salidas / "tablas" / f"embudo_resumen_2023_{tarea}.csv",
        )

        if regla["estado"] == "consultar":
            raise SystemExit(
                f"[eleccion] {tarea}: estado='consultar' — {regla['motivo']}. "
                f"Diagnóstico guardado en {trabajo / f'eleccion_{tarea}.json'} y {salidas / 'tablas' / f'eleccion_{tarea}.csv'}."
            )
        avisar(f"[eleccion] {tarea}: gana {regla['ganador']} — {regla['motivo']}")


def ganador(trabajo: Path, tarea: str) -> str:
    el = jr(trabajo / f"eleccion_{tarea}.json")
    g = el["regla"].get("ganador")
    if not g:
        raise SystemExit(f"[eleccion] {tarea} está en estado '{el['regla'].get('estado')}'; no hay ganador automático")
    return str(g)


# --------------------------------------------------------------------------------------------- 5. calibración del elegido
def etapa_calibracion(capas: Path, trabajo: Path, salidas: Path, reglas, tareas, avisar=print) -> None:
    pares_h = grupos_de_pares(capas)
    u, ind = reglas.umbrales, reglas.indicador
    for tarea in tareas:
        g = ganador(trabajo, tarea)
        metodo = reglas.recalibracion[tarea]
        oof = pd.read_parquet(trabajo / f"oof_2023_{tarea}.parquet")
        y, p = oof["y"].to_numpy(float), oof[f"oof_{g}"].to_numpy(float)
        h = oof["COD_HOSPITAL"].astype(str).to_numpy()
        m = met(tarea, y, p)

        dec_pub, _ = privacidad.suprimir_tabla_conteos(indicador.tabla_deciles(y, p), "observado", ("razon_oe",), u["celda_minima"])
        csv(dec_pub, salidas / "tablas" / f"calibracion_deciles_2023_{tarea}.csv")
        e = oof[f"esperado_{g}"].to_numpy(float)
        gp_pub, _ = privacidad.suprimir_tabla_conteos(
            grupos_para_salidas(indicador.oe_por_grupo(h, y, e, pares_h), u["celda_minima"]), "observado", ("oe",), u["celda_minima"]
        )
        csv(gp_pub, salidas / "tablas" / f"oe_grupos_pares_2023_{tarea}.csv")

        df = cargar_matriz(capas, tarea, incluir_hd=_incluir_hd_principal(tarea, reglas))
        modelo: Modelo = joblib.load(_ruta_modelo(trabajo, tarea, g))
        cruda = modelo.predecir(df)
        anios = []
        for a in sorted(df["ANIO_EGRESO"].unique()):
            k = df["ANIO_EGRESO"].to_numpy() == a
            anios.append({
                "anio": int(a),
                "uso": "entrenamiento (dentro de muestra)" if a in reglas.particion["anios_entrenamiento"] else "calibración (fuera de muestra)",
                "n_egresos": int(k.sum()),
                "observado": float(df.loc[k, "y"].sum()),
                "esperado_sin_recalibrar": float(cruda[k].sum()),
                "oe_sin_recalibrar": float(df.loc[k, "y"].sum() / cruda[k].sum()),
            })
        anios.append({
            "anio": reglas.particion["anio_calibracion"],
            "uso": f"calibración, recalibrada fuera de muestra ({metodo})",
            "n_egresos": int(len(y)),
            "observado": float(y.sum()),
            "esperado_sin_recalibrar": float(p.sum()),
            "oe_sin_recalibrar": float(y.sum() / p.sum()),
        })
        csv(pd.DataFrame(anios), salidas / "tablas" / f"oe_nacional_anio_{tarea}.csv")

        c23 = df[df["ANIO_EGRESO"] == reglas.particion["anio_calibracion"]].reset_index(drop=True)
        if not np.array_equal(c23["ID_EPISODIO"].to_numpy(), oof["ID_EPISODIO"].to_numpy()):
            raise RuntimeError("el orden de las filas de 2023 cambió entre etapas")
        for nombre, t_coh in integridad.coherencia(c23, p, u["celda_minima"]).items():
            t_pub, _ = privacidad.suprimir_tabla_conteos(t_coh, "observado", ("razon_oe",), u["celda_minima"])
            csv(t_pub, salidas / "tablas" / f"coherencia_{nombre}_2023_{tarea}.csv")
        del df, c23, cruda
        gc.collect()

        # V3: 2022 (modelo del pliegue 2, fuera de muestra, reescalado) frente a 2023
        p22 = pd.read_parquet(trabajo / f"pred_2022_{tarea}.parquet")
        e22, _ = esperado_indicador(p22["y"].to_numpy(float), p22[f"pred_{g}"].to_numpy(float), reglas)
        t22, _ = indicador.tabla_hospital(p22["COD_HOSPITAL"].astype(str).to_numpy(), p22["y"].to_numpy(float), e22, tarea, ind, pares_h)
        t23 = pd.read_parquet(trabajo / "hospitales" / f"hospital_2023_{tarea}_{g}.parquet")
        v3 = indicador.concordancia(t22, t23)
        cumple_pend = tarea != "mortalidad" or (u["pendiente_min"] <= m["pendiente"] <= u["pendiente_max"])
        cumple_oe = reglas.eleccion["v4_min"] <= m["oe_global"] <= reglas.eleccion["v4_max"]
        jw(trabajo / f"calibracion_{tarea}.json", {
            "modelo": g,
            "metodo": metodo,
            "metricas_fuera_de_muestra": m,
            "cumple_pendiente": cumple_pend,
            "cumple_oe": cumple_oe,
            "v3": v3,
        })
        csv(pd.DataFrame([{"modelo": g, "metodo": metodo, **m, "cumple_pendiente": cumple_pend, "cumple_oe_global": cumple_oe}]),
            salidas / "tablas" / f"calibracion_2023_{tarea}.csv")
        csv(pd.DataFrame([{"criterio": "V3", "descripcion": "Spearman del O/E por hospital entre 2022 y 2023", **a_establecimientos(v3), "umbral": u["v3_rho_min"],
                           "cumple": v3.get("rho", np.nan) >= u["v3_rho_min"]}]), salidas / "tablas" / f"v3_estabilidad_anual_{tarea}.csv")
        avisar(f"[calibracion] {tarea}/{g}: O/E {m['oe_global']:.3f}" + (f", pendiente {m['pendiente']:.3f}" if tarea == "mortalidad" else "") +
               f"; V3 rho {v3.get('rho', float('nan')):.3f}")


# --------------------------------------------------------------------------------------------- 6. sensibilidades y anexo
def _indicador_variante(tarea: str, df_cal: pd.DataFrame, pred_cruda: np.ndarray, metodo: str, capas: Path, reglas, pares_h: pd.DataFrame):
    anio_cal = reglas.particion["anio_calibracion"]
    y = df_cal["y"].to_numpy(float)
    edad = df_cal["EDAD_ANIOS"].to_numpy(float)
    bloques = calibracion.bloques_temporales(fechas_ingreso(capas, df_cal["ID_EPISODIO"].to_numpy(), anio_cal), reglas.recalibracion["bloques"])
    oof = calibracion.fuera_de_muestra(pred_cruda, y, bloques, calibracion.clase_metodo(tarea, metodo), edad=edad)
    e, _ = esperado_indicador(y, oof, reglas)
    tabla, resumen = indicador.tabla_hospital(df_cal["COD_HOSPITAL"].astype(str).to_numpy(), y, e, tarea, reglas.indicador, pares_h)
    return tabla, resumen, met(tarea, y, oof), oof, e


def _mapa_anonimo_hd(trabajo: Path, t_hd: pd.DataFrame, c23_hd: pd.DataFrame) -> pd.DataFrame:
    """Numeración estable H01..H62 ordenada por egresos 2023 con HD descendente (desempate por código h), igual que ronda 5/8.
    Se persiste en ``trabajo/hospitales/mapa_anonimo_hd.parquet`` para que mortalidad y estadía compartan los mismos códigos H01..H62."""
    ruta_mapa = trabajo / "hospitales" / "mapa_anonimo_hd.parquet"
    if ruta_mapa.exists():
        return pd.read_parquet(ruta_mapa)
    egr = c23_hd.groupby(c23_hd["COD_HOSPITAL"].astype(str)).size().rename("egresos_2023_ref").reset_index().rename(columns={"COD_HOSPITAL": "h"})
    m = t_hd[["h"]].astype(str).drop_duplicates().merge(egr, on="h", how="left")
    m["egresos_2023_ref"] = m["egresos_2023_ref"].fillna(0).astype(int)
    m = m.sort_values(["egresos_2023_ref", "h"], ascending=[False, True]).reset_index(drop=True)
    m["establecimiento"] = [f"H{i + 1:02d}" for i in range(len(m))]
    ruta_mapa.parent.mkdir(parents=True, exist_ok=True)
    m[["h", "establecimiento"]].to_parquet(ruta_mapa, index=False)
    return m[["h", "establecimiento"]]


def _escribir_tabla_hd_anonima(
    tarea: str,
    trabajo: Path,
    salidas: Path,
    t_sin_hd: pd.DataFrame,
    t_con_hd: pd.DataFrame,
    c23_con_hd: pd.DataFrame,
) -> None:
    mapa = _mapa_anonimo_hd(trabajo, t_con_hd, c23_con_hd)
    hd_h = (
        c23_con_hd.assign(
            h=c23_con_hd["COD_HOSPITAL"].astype(str),
            es_hd=(c23_con_hd["ES_HOSP_DOMICILIARIA"].fillna(0).astype(int) == 1),
        )
        .groupby("h", as_index=False)
        .agg(pct_hd=("es_hd", lambda s: float(s.mean() * 100.0)))
    )
    tab = (
        mapa.merge(
            t_sin_hd[["h", "grupo_pares", "oe", "zona", "zona3"]].rename(
                columns={"oe": "oe_sin_hd", "zona": "zona_sin_hd", "zona3": "zona3_sin_hd"}
            ),
            on="h",
            how="inner",
        )
        .merge(
            t_con_hd[["h", "oe", "zona", "zona3"]].rename(
                columns={"oe": "oe_con_hd", "zona": "zona_con_hd", "zona3": "zona3_con_hd"}
            ),
            on="h",
            how="inner",
        )
        .merge(hd_h, on="h", how="left")
    )
    tab["pct_hd"] = tab["pct_hd"].fillna(0.0).round(2)
    tab["delta_oe_despues_ajuste_nacional"] = tab["oe_con_hd"] - tab["oe_sin_hd"]
    tab["cambia_zona"] = tab["zona3_sin_hd"] != tab["zona3_con_hd"]
    tab = tab.sort_values("establecimiento").reset_index(drop=True)
    tab.to_parquet(trabajo / "hospitales" / f"hospitales_hd_con_codigo_{tarea}.parquet", index=False)

    cols_pub = [
        "establecimiento",
        "grupo_pares",
        "oe_sin_hd",
        "zona_sin_hd",
        "oe_con_hd",
        "zona_con_hd",
        "delta_oe_despues_ajuste_nacional",
        "cambia_zona",
        "pct_hd",
    ]
    csv(tab[cols_pub], salidas / "tablas" / f"hospitales_cambian_hd_{tarea}.csv")


def etapa_sensibilidades(capas: Path, trabajo: Path, salidas: Path, reglas, tareas, avisar=print, solo: list[str] | None = None) -> None:
    pares_h = grupos_de_pares(capas)
    u, semilla = reglas.umbrales, reglas.semilla["maestra"]
    n_hilos = int(reglas.modelos["n_hilos"])
    anios = [*reglas.particion["anios_entrenamiento"], reglas.particion["anio_calibracion"]]
    variantes = sensibilidades.definir(reglas)

    for tarea in tareas:
        g = ganador(trabajo, tarea)
        simple, _ = tipos(tarea)
        metodo = reglas.recalibracion[tarea]
        incluir_hd_princ = _incluir_hd_principal(tarea, reglas)
        base_tabla = pd.read_parquet(trabajo / "hospitales" / f"hospital_2023_{tarea}_{g}.parquet")
        base = None
        filas = []

        for nombre, v in variantes.items():
            if not sensibilidades.aplica(v, tarea, reglas) or (solo and nombre not in solo):
                continue
            ruta = trabajo / "sensibilidades" / f"{tarea}_{nombre}.json"
            ruta_tab_hd = salidas / "tablas" / f"hospitales_cambian_hd_{tarea}.csv"
            ruta_oof_lgb = trabajo / "sensibilidades" / f"oof_2023_{tarea}_lightgbm.parquet"
            necesita_extra = (v.con_hd and not ruta_tab_hd.exists()) or (v.es_lightgbm and not ruta_oof_lgb.exists())
            if not ruta.exists() or necesita_extra:
                if v.es_simple:
                    tipo = simple
                    tabla = pd.read_parquet(trabajo / "hospitales" / f"hospital_2023_{tarea}_{simple}.parquet")
                    resumen = jr(trabajo / f"eleccion_{tarea}.json")["resumen_embudo"][simple]
                    oof_df = pd.read_parquet(trabajo / f"oof_2023_{tarea}.parquet")
                    m = met(tarea, oof_df["y"].to_numpy(float), oof_df[f"oof_{simple}"].to_numpy(float))
                    n_ent = None
                    extra_mod = {}
                elif v.es_lightgbm:
                    tipo = "lightgbm"
                    if base is None:
                        base = cargar_matriz(capas, tarea, incluir_hd=incluir_hd_princ)
                    ent = sensibilidades.mascara_entrenamiento(v, base, reglas)
                    cfg_lgb = _config_lightgbm(tarea)
                    ruta_mod = _ruta_modelo(trabajo, tarea, "lightgbm")
                    if ruta_mod.exists():
                        modelo = joblib.load(ruta_mod)
                    else:
                        avisar(f"[sensibilidades] {tarea}/lightgbm: 34 predictores, {int(ent.sum()):,} filas, {cfg_lgb['n_arboles_final']} árboles")
                        modelo = entrenar("lightgbm", tarea, base[ent], cfg_lgb["params"], semilla, n_hilos=n_hilos,
                                          n_arboles=cfg_lgb["n_arboles_final"], cols=list(PREDICTORES))
                        ruta_mod.parent.mkdir(parents=True, exist_ok=True)
                        joblib.dump(modelo, ruta_mod)
                    c = base[base["ANIO_EGRESO"].to_numpy() == reglas.particion["anio_calibracion"]].reset_index(drop=True)
                    p_cruda = modelo.predecir(c)
                    tabla, resumen, m, oof_lgb, esp_lgb = _indicador_variante(tarea, c, p_cruda, metodo, capas, reglas, pares_h)
                    ruta_oof_lgb.parent.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame({
                        "ID_EPISODIO": c["ID_EPISODIO"].to_numpy(),
                        "pred_cruda": p_cruda,
                        "oof": oof_lgb,
                        "esperado": esp_lgb,
                    }).to_parquet(ruta_oof_lgb, index=False)
                    n_ent = int(ent.sum())
                    extra_mod = {"n_arboles": modelo.n_arboles}
                    del c, modelo, p_cruda, oof_lgb, esp_lgb
                    gc.collect()
                else:
                    tipo = g
                    if base is None and not v.cohorte_opcion_b and not v.extra and not v.con_hd:
                        base = cargar_matriz(capas, tarea, incluir_hd=incluir_hd_princ)
                    df = sensibilidades.preparar(v, tarea, capas, base, anios, incluir_hd_principal=incluir_hd_princ)
                    params = _params_candidato(tarea, tipo, reglas)
                    ent = sensibilidades.mascara_entrenamiento(v, df, reglas)
                    avisar(f"[sensibilidades] {tarea}/{nombre}: {tipo}, {int(ent.sum()):,} filas de entrenamiento")
                    modelo = entrenar(tipo, tarea, df[ent], params, semilla, n_hilos=n_hilos, cols=v.cols)
                    c = df[df["ANIO_EGRESO"].to_numpy() == reglas.particion["anio_calibracion"]].reset_index(drop=True)
                    if v.con_hd:
                        c = c.sort_values("ID_EPISODIO").reset_index(drop=True)
                    tabla, resumen, m, _, _ = _indicador_variante(tarea, c, modelo.predecir(c), metodo, capas, reglas, pares_h)
                    if v.con_hd:
                        _escribir_tabla_hd_anonima(tarea, trabajo, salidas, base_tabla, tabla, c)
                    n_ent = int(ent.sum())
                    extra_mod = dict(modelo.extra)
                    del df, c, modelo
                    gc.collect()

                tabla.to_parquet(trabajo / "hospitales" / f"hospital_2023_{tarea}_{nombre}.parquet", index=False)
                conc = concordancia_extendida(base_tabla, tabla)
                jw(ruta, {
                    "variante": nombre,
                    "descripcion": v.descripcion,
                    "modelo": tipo,
                    "metodo": metodo,
                    "momento": "despues_ajuste_nacional",
                    "filas_entrenamiento": n_ent,
                    "extra_modelo": extra_mod,
                    "metricas": m,
                    "resumen": resumen,
                    "concordancia": conc,
                })

            r = jr(ruta)
            conc = r["concordancia"]
            v2 = (conc.get("kappa", np.nan) >= u["v2_kappa_min"]) and (
                np.isnan(conc.get("fraccion_siguen_marcados", np.nan)) or conc["fraccion_siguen_marcados"] >= u["v2_marcados_min"]
            )
            filas.append({
                "variante": nombre,
                "descripcion": r["descripcion"],
                "modelo": r["modelo"],
                "momento": r.get("momento", "despues_ajuste_nacional"),
                "filas_entrenamiento": r["filas_entrenamiento"],
                PERDIDA[tarea]: r["metricas"][PERDIDA[tarea]],
                "oe_global": r["metricas"]["oe_global"],
                **({"pr_auc": r["metricas"]["pr_auc"], "pendiente": r["metricas"]["pendiente"]} if tarea == "mortalidad" else {}),
                "establecimientos_fuera_95": r["resumen"]["fuera_95"],
                **{k: v for k, v in a_establecimientos(conc).items()},
                "cumple_v2": bool(v2),
            })

        t_sens = pd.DataFrame(filas)
        if len(t_sens):
            t_sens["filas_entrenamiento"] = t_sens["filas_entrenamiento"].astype("Int64")
        csv(t_sens, salidas / "tablas" / f"sensibilidades_{tarea}.csv")

        # Tabla del anexo: subgrupos_2023_{tarea}.csv (principal, simple y lightgbm × momento × dimensión)
        ruta_oof_lgb = trabajo / "sensibilidades" / f"oof_2023_{tarea}_lightgbm.parquet"
        oof_df = pd.read_parquet(trabajo / f"oof_2023_{tarea}.parquet")
        modelos_sub = [
            ("principal", g, oof_df[f"pred_{g}"].to_numpy(float), oof_df[f"oof_{g}"].to_numpy(float), oof_df[f"esperado_{g}"].to_numpy(float)),
            ("simple", simple, oof_df[f"pred_{simple}"].to_numpy(float), oof_df[f"oof_{simple}"].to_numpy(float), oof_df[f"esperado_{simple}"].to_numpy(float)),
        ]
        if ruta_oof_lgb.exists():
            lgb_df = pd.read_parquet(ruta_oof_lgb)
            if not np.array_equal(lgb_df["ID_EPISODIO"].to_numpy(), oof_df["ID_EPISODIO"].to_numpy()):
                lgb_df = oof_df[["ID_EPISODIO"]].merge(lgb_df, on="ID_EPISODIO", how="inner")
            modelos_sub.append((
                "lightgbm",
                "lightgbm",
                lgb_df["pred_cruda"].to_numpy(float),
                lgb_df["oof"].to_numpy(float),
                lgb_df["esperado"].to_numpy(float),
            ))
        df_sub = _construir_subgrupos_2023(
            tarea,
            modelos_sub,
            oof_df["y"].to_numpy(float),
            oof_df["EDAD_ANIOS"].to_numpy(float),
            oof_df["NCOM"].to_numpy(),
            minimo=u["celda_minima"],
        )
        csv(df_sub, salidas / "tablas" / f"subgrupos_2023_{tarea}.csv")
        del base, oof_df
        gc.collect()


# --------------------------------------------------------------------------------------------- 7. integridad
def etapa_integridad(capas: Path, trabajo: Path, salidas: Path, reglas, tareas, avisar=print) -> None:
    df = cargar_matriz(capas, "mortalidad", incluir_hd=_incluir_hd_principal("mortalidad", reglas))
    avisar("[integridad] ¿se puede adivinar el hospital con los 34 predictores? (log loss multiclase en 2023)")
    t = integridad.prueba_identificacion_hospital(df, reglas)
    csv(t.rename(columns={"n_hospitales": "establecimientos"}), salidas / "tablas" / "integridad_identificacion_hospital.csv")
    jw(trabajo / "integridad_hospital.json", {"resultados": t.to_dict("records")})
    del df
    gc.collect()

    for tarea in tareas:
        df = cargar_matriz(capas, tarea, incluir_hd=_incluir_hd_principal(tarea, reglas))
        ent, _ = mascaras_finales(df, reglas)
        proh = []
        lista_tipos = list(tipos(tarea))
        if _ruta_modelo(trabajo, tarea, "lightgbm").exists():
            lista_tipos.append("lightgbm")
        for tipo in lista_tipos:
            modelo = joblib.load(_ruta_modelo(trabajo, tarea, tipo))
            c = integridad.contribuciones(modelo, df[ent], reglas.integridad["muestra_contribuciones"], reglas.semilla["maestra"])
            proh += [v for v in c["variable"] if v in PROHIBIDAS]
            csv(c, salidas / "tablas" / f"contribuciones_{tarea}_{tipo}.csv")
            del modelo
            gc.collect()
        jw(trabajo / f"integridad_{tarea}.json", {"prohibidas_en_contribuciones": proh})
        del df
        gc.collect()


# --------------------------------------------------------------------------------------------- 8. congelar
def etapa_congelar(capas: Path, trabajo: Path, salidas: Path, reglas, tareas, modelos_dir: Path, avisar=print) -> None:
    semilla = reglas.semilla["maestra"]
    n_hilos = int(reglas.modelos["n_hilos"])
    contrato = jr(trabajo / "contrato.json")
    enm = pares.cargar_enmienda()
    grupos_pares = list(enm["pares"]["grupos"])
    boot_reps = int(enm["pares"].get("replicas_bootstrap", pares.BOOT_REPLICAS_DEFECTO))
    boot_sem = int(enm["pares"].get("semilla_bootstrap", pares.BOOT_SEMILLA_DEFECTO))

    archivos, extra, repro, factores_tareas = {}, {}, {}, {}
    for tarea in tareas:
        g = ganador(trabajo, tarea)
        e_json = jr(trabajo / f"eleccion_{tarea}.json")
        metodo = reglas.recalibracion[tarea]
        params = _params_candidato(tarea, g, reglas)
        m1: Modelo = joblib.load(_ruta_modelo(trabajo, tarea, g))
        df = cargar_matriz(capas, tarea, incluir_hd=_incluir_hd_principal(tarea, reglas))
        ent, cal = mascaras_finales(df, reglas)
        c = df[cal].reset_index(drop=True)
        edad_c = c["EDAD_ANIOS"].to_numpy(float)

        avisar(f"[congelar] {tarea}/{g}: segundo entrenamiento para comprobar reproducibilidad exacta")
        m2 = entrenar(g, tarea, df[ent], params, semilla, n_hilos=n_hilos)
        p1, p2 = m1.predecir(c), m2.predecir(c)
        recal = calibracion.ajustar_final(
            tarea, metodo, p1, c["y"].to_numpy(float), c["ANIO_EGRESO"].to_numpy(), reglas.particion["anio_calibracion"], edad=edad_c
        )
        carpeta = modelos_dir / tarea
        arch = congelar.guardar_modelo(m1, recal, carpeta)
        m3, r3 = joblib.load(arch["modelo_completo"]), joblib.load(arch["recalibrador"])
        p3 = m3.predecir(c)
        repro[tarea] = {
            "max_dif_entrenamientos": float(np.max(np.abs(p1 - p2))),
            "max_dif_recarga": float(np.max(np.abs(p1 - p3))),
            "max_dif_prediccion_calibrada": float(np.max(np.abs(recal.transformar(p1, edad_c) - r3.transformar(p3, edad_c)))),
        }
        cal_json = jr(trabajo / f"calibracion_{tarea}.json")
        limites = [
            "El modelo ajusta por la mezcla de pacientes registrada en el egreso; no por la gravedad al ingreso (sin signos vitales ni laboratorio).",
            "Las comorbilidades se leen de diagnósticos secundarios del mismo egreso (26 categorías de Elixhauser sin las 5 sospechosas).",
            "En mortalidad principal se excluyen los egresos a hospitalización domiciliaria (desenlace no observado); en estadía ya estaban fuera desde la Fase 3.",
            "Recalibración global con 2023; el esperado de cada año se reescala para que el O/E nacional sea 1 (DF4-2).",
            "El año 2024 no se usó en esta fase. Ya tuvo una apertura previa en octubre de 2026: la Fase 5 lo informa como "
            "evaluación fuera de muestra con exposición previa, no como prueba ciega.",
        ]
        metricas_ficha = {**cal_json["metricas_fuera_de_muestra"], "regla_de_eleccion": e_json["regla"]["motivo"]}
        (carpeta / "ficha_modelo.md").write_text(
            congelar.ficha_modelo(tarea, m1, metodo, metricas_ficha, m1.cols, limites, reglas.huella()), encoding="utf8"
        )
        arch["ficha"] = carpeta / "ficha_modelo.md"
        archivos[tarea] = arch
        extra[tarea] = {"modelo": g, "recalibrador": metodo, "n_arboles": m1.n_arboles, "params": m1.params, "extra": m1.extra,
                        "huellas_entrada": contrato["huellas"]}

        th_23 = pd.read_parquet(trabajo / "hospitales" / f"hospital_2023_{tarea}_{g}.parquet")
        factores_tareas[tarea] = {
            "modelo": g,
            "recalibrador": metodo,
            "factores": pares.factores_grupo_con_ic(th_23, grupos_pares, replicas=boot_reps, semilla=boot_sem),
        }
        del df, c, m2, m3
        gc.collect()

    ruta_fp = pares.escribir_factores_pares(modelos_dir / "factores_pares.json", factores_tareas, reglas)
    archivos["pares"] = {"factores_pares": ruta_fp}
    congelar.escribir_manifiesto(modelos_dir, reglas, archivos, extra)
    jw(trabajo / "reproducibilidad.json", repro)


# --------------------------------------------------------------------------------------------- 9. verificación
def correr_pytest(trabajo: Path) -> dict:
    r = subprocess.run([sys.executable, "-m", "pytest", "-o", "addopts=-p no:cacheprovider", "--tb=line", "-q"], cwd=RAIZ, capture_output=True, text=True)
    ult = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    pas = re.search(r"(\d+) passed", ult)
    fal = re.search(r"(\d+) failed", ult)
    res = {"pasaron": int(pas.group(1)) if pas else 0, "fallaron": int(fal.group(1)) if fal else (0 if r.returncode == 0 else 1), "linea_final": ult}
    jw(trabajo / "pytest_resumen.json", res)
    return res


def etapa_verificacion(trabajo: Path, salidas: Path, reglas, modelos_dir: Path, con_pytest: bool = True) -> pd.DataFrame:
    from .verificacion import verificar
    if con_pytest:
        correr_pytest(trabajo)
    v = verificar(trabajo, salidas, reglas, modelos_dir, REGISTRO_FASE3)
    csv(v, salidas / "tablas" / "tabla_verificacion_fase4.csv")
    return v


# --------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fase 4 v1.1 (Modelado)")
    ap.add_argument("--capas", required=True, help="carpeta con las capas de la Fase 3 v1.0 (oro/, plata/, cohortes/)")
    ap.add_argument("--trabajo", required=True, help="carpeta de trabajo, de uso interno (modelos intermedios, tablas por hospital)")
    ap.add_argument("--etapas", nargs="*", default=list(ETAPAS), choices=ETAPAS)
    ap.add_argument("--tareas", nargs="*", default=list(TAREAS), choices=TAREAS)
    ap.add_argument("--variantes", nargs="*", default=None, help="solo estas sensibilidades (por defecto, todas las registradas)")
    ap.add_argument("--reglas", default=None, help="TOML alternativo de reglas (solo para pruebas rápidas; G5 falla si la huella cambia)")
    ap.add_argument("--sin-pytest", action="store_true")
    ap.add_argument("--salidas", default=str(DIR_SALIDAS))
    ap.add_argument("--modelos", default=str(DIR_MODELOS))
    a = ap.parse_args(argv)
    capas, trabajo, salidas, modelos = Path(a.capas), Path(a.trabajo), Path(a.salidas), Path(a.modelos)
    if trabajo.resolve() == salidas.resolve() or salidas.resolve() in trabajo.resolve().parents:
        raise SystemExit("la carpeta de trabajo no puede estar dentro de salidas: lleva códigos de hospital y filas por egreso")
    reglas = cargar_reglas(a.reglas)
    # Comprobar antes de crear o escribir nada si --trabajo pertenece a otra huella de reglas
    _verificar_huella_trabajo(trabajo, reglas)
    trabajo.mkdir(parents=True, exist_ok=True)
    (trabajo / "hospitales").mkdir(exist_ok=True)

    def avisar(m: str) -> None:
        print(m, flush=True)

    t0 = time.time()
    for e in [x for x in ETAPAS if x in a.etapas]:
        ti = time.time()
        if e == "contrato":
            etapa_contrato(capas, trabajo, salidas, reglas, avisar)
        elif e == "pliegues":
            etapa_pliegues(capas, trabajo, salidas, reglas, a.tareas, avisar)
        elif e == "finales":
            etapa_finales(capas, trabajo, salidas, reglas, a.tareas, avisar)
        elif e == "eleccion":
            etapa_eleccion(capas, trabajo, salidas, reglas, a.tareas, avisar)
        elif e == "calibracion":
            etapa_calibracion(capas, trabajo, salidas, reglas, a.tareas, avisar)
        elif e == "sensibilidades":
            etapa_sensibilidades(capas, trabajo, salidas, reglas, a.tareas, avisar, a.variantes)
        elif e == "integridad":
            etapa_integridad(capas, trabajo, salidas, reglas, a.tareas, avisar)
        elif e == "congelar":
            etapa_congelar(capas, trabajo, salidas, reglas, a.tareas, modelos, avisar)
        elif e == "verificacion":
            print(etapa_verificacion(trabajo, salidas, reglas, modelos, not a.sin_pytest).to_string(index=False), flush=True)
        fila = {"etapa": e, "tareas": " ".join(a.tareas), "segundos": round(time.time() - ti, 1), "pico_ram_gb": round(pico_ram_gb(), 2)}
        tf = salidas / "tablas" / "tiempos_etapas_fase4.csv"
        prev = pd.read_csv(tf).to_dict("records") if tf.exists() else []
        csv(pd.DataFrame([x for x in prev if not (x["etapa"] == e and x.get("tareas") == fila["tareas"])] + [fila]), tf)
    print(f"listo en {time.time() - t0:.0f} s; pico de RAM {pico_ram_gb():.2f} GB", flush=True)
    return 0
