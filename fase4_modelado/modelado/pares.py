"""Lectura por grupo de pares del indicador por hospital (Enmienda E-pares, Fase 4 v1.1).

Reescala el esperado de cada hospital elegible por el factor O/E de su grupo de pares (alta y mediana complejidad) y aplica un embudo
común de Spiegelhalter con efectos aleatorios aditivos reutilizando ``modelado.indicador`` sin duplicar sus funciones.
Calcula además el intervalo de confianza del 95 % del factor de cada grupo por remuestreo de hospitales completos y guarda los factores
de 2023 en ``modelos/factores_pares.json`` para aplicarlos fijos en el año de prueba.

No reemplaza el embudo nacional oficial: ambos se conservan y reportan en paralelo.
"""
from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from . import indicador
from .config import DIR_CONFIG, VERSION_FASE

RUTA_ENMIENDA_PARES: Path = DIR_CONFIG / "enmienda_pares.toml"
EXCLUIR_ROBUSTEZ_DEFECTO: frozenset[str] = frozenset({"sin_comorbilidades"})
BOOT_REPLICAS_DEFECTO = 2000
BOOT_SEMILLA_DEFECTO = 20261213


def cargar_enmienda(ruta: Path | str | None = None) -> dict:
    """Carga la configuración declarada en ``config/enmienda_pares.toml``."""
    ruta = Path(ruta) if ruta else RUTA_ENMIENDA_PARES
    with open(ruta, "rb") as f:
        return tomllib.load(f)


def _elegibles(tabla: pd.DataFrame, grupos: list[str] | tuple[str, ...] | None = None) -> pd.DataFrame:
    df = tabla.copy()
    if "elegible" in df.columns:
        df = df[df["elegible"].astype(bool)]
    if grupos is not None and "grupo_pares" in df.columns:
        df = df[df["grupo_pares"].isin(grupos)]
    return df.reset_index(drop=True)


def factores_grupo(tabla: pd.DataFrame, grupos: list[str] | tuple[str, ...] | None = None) -> dict[str, float]:
    """Factor O/E agregado por grupo de pares sobre los hospitales elegibles del embudo."""
    el = _elegibles(tabla, grupos)
    if el.empty:
        return {}
    g = el.groupby("grupo_pares", sort=True).agg(observado=("observado", "sum"), esperado=("esperado", "sum"))
    return {str(idx): float(row["observado"] / row["esperado"]) for idx, row in g.iterrows()}


def factores_grupo_con_ic(
    tabla: pd.DataFrame,
    grupos: list[str] | tuple[str, ...] | None = None,
    replicas: int = BOOT_REPLICAS_DEFECTO,
    semilla: int = BOOT_SEMILLA_DEFECTO,
) -> dict[str, dict]:
    """Factor O/E agregado por grupo de pares con IC 95 % por remuestreo de hospitales completos dentro de cada grupo."""
    el = _elegibles(tabla, grupos)
    if el.empty:
        return {}
    out: dict[str, dict] = {}
    orden = list(grupos) if grupos is not None else sorted(el["grupo_pares"].astype(str).unique().tolist())
    for gp in orden:
        sub = el[el["grupo_pares"].astype(str) == str(gp)].sort_values("h")
        if sub.empty:
            continue
        obs = sub["observado"].to_numpy(dtype=np.float64)
        esp = sub["esperado"].to_numpy(dtype=np.float64)
        ix = np.random.default_rng(semilla).integers(0, len(sub), size=(int(replicas), len(sub)))
        boot_oe = obs[ix].sum(axis=1) / esp[ix].sum(axis=1)
        lo, hi = np.percentile(boot_oe, [2.5, 97.5])
        out[str(gp)] = {
            "factor": float(obs.sum() / esp.sum()),
            "ic95_inf": float(lo),
            "ic95_sup": float(hi),
            "establecimientos": int(len(sub)),
            "remuestreos": int(replicas),
            "semilla": int(semilla),
        }
    return out


def escribir_factores_pares(ruta: Path, tareas_info: dict, reglas) -> Path:
    """Guarda ``modelos/factores_pares.json`` con los factores de 2023 de las dos tareas para aplicarlos fijos en el año de prueba."""
    obj = {
        "version_fase": VERSION_FASE,
        "anio_calibracion": int(reglas.particion["anio_calibracion"]),
        "huella_reglas": reglas.huella(),
        "uso": "Aplicar estos factores fijos al esperado de cada grupo de pares en el año de prueba.",
        "tareas": tareas_info,
    }
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")
    return ruta


def recuperar_disp_tau2(tabla: pd.DataFrame, z_alerta: float) -> tuple[float, float]:
    """Recupera ``(disp, tau2)`` desde los límites del 95 % del embudo cuando no se dispone de las predicciones por egreso.

    Preferir ``indicador.dispersion(tarea, y, e)`` sobre ``oof_2023_{tarea}.parquet`` siempre que esté disponible.
    """
    s2 = ((tabla["lim_sup_95"].to_numpy(float) - 1.0) / float(z_alerta)) ** 2
    x = 1.0 / tabla["esperado"].to_numpy(float)
    pend, inter = np.polyfit(x, s2, 1)
    return float(max(pend, indicador.EPS)), float(max(inter, 0.0))


def _zona3(zona: pd.Series) -> np.ndarray:
    return np.where(zona.str.contains("baja"), "bajo", np.where(zona.str.contains("alta"), "sobre", "dentro"))


def embudo_pares(
    tabla: pd.DataFrame,
    disp: float,
    cfg: dict,
    tarea: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Reescala ``esperado`` por grupo de pares, recalcula tau2 con ``indicador.tau2`` y clasifica con ``indicador.clasificar``.

    Si ``tarea`` es ``None``, usa Poisson exacto cuando ``disp == 1`` (mortalidad) y el intervalo normal con dispersión en caso contrario
    (estadía), replicando exactamente ``indicador.tabla_hospital``.
    """
    grupos_cfg = cfg.get("grupos_embudo")
    el = _elegibles(tabla, grupos_cfg)
    if el.empty:
        return el.copy(), {
            "factores_grupo": {},
            "tau2_original": 0.0,
            "tau2_pares": 0.0,
            "dispersion": float(disp),
            "n_elegibles": 0,
            "fuera_95_original": 0,
            "fuera_95_pares": 0,
            "pct_fuera_95_pares": float("nan"),
        }

    obs = el["observado"].to_numpy(float)
    esp_orig = el["esperado"].to_numpy(float)
    t2_orig = indicador.tau2(obs, esp_orig, disp, cfg["winsor"])
    c_orig = indicador.clasificar(obs, esp_orig, t2_orig, cfg["z_alerta"], cfg["z_senal"], disp)
    z3_orig = el["zona3"].to_numpy(str) if "zona3" in el.columns else _zona3(c_orig["zona"])

    factores = factores_grupo(el)
    f_hosp = el["grupo_pares"].map(factores).to_numpy(float)
    esp_par = esp_orig * f_hosp

    t2_par = indicador.tau2(obs, esp_par, disp, cfg["winsor"])
    c_par = indicador.clasificar(obs, esp_par, t2_par, cfg["z_alerta"], cfg["z_senal"], disp)

    out = pd.DataFrame({"h": el["h"].astype(str)})
    if "n_egresos" in el.columns:
        out["n_egresos"] = el["n_egresos"].to_numpy()
    out["observado"] = obs
    out["esperado_original"] = esp_orig
    out["factor_grupo"] = f_hosp
    out["esperado"] = esp_par
    out["grupo_pares"] = el["grupo_pares"].astype(str).to_numpy()
    out["elegible"] = True
    out = pd.concat([out, c_par], axis=1)

    es_mortalidad = (tarea == "mortalidad") if tarea is not None else (abs(float(disp) - 1.0) < 1e-6)
    if es_mortalidad:
        out["ic_inf"], out["ic_sup"] = indicador.ic_poisson(obs, esp_par)
    else:
        s = np.sqrt(float(disp) / esp_par)
        out["ic_inf"] = np.clip(out["oe"].to_numpy(float) - 1.96 * s, 0.0, None)
        out["ic_sup"] = out["oe"].to_numpy(float) + 1.96 * s
    out["zona3"] = _zona3(out["zona"])

    fuera_orig = int(np.sum(z3_orig != "dentro"))
    fuera_par = int((out["zona3"] != "dentro").sum())
    resumen = {
        "factores_grupo": factores,
        "tau2_original": float(t2_orig),
        "tau2_pares": float(t2_par),
        "dispersion": float(disp),
        "n_elegibles": int(len(out)),
        "fuera_95_original": fuera_orig,
        "fuera_95_pares": fuera_par,
        "pct_fuera_95_original": float(fuera_orig / len(out)),
        "pct_fuera_95_pares": float(fuera_par / len(out)),
    }
    return out, resumen


def versiones_distintas(
    dir_hospitales: Path,
    tarea: str,
    principal: str,
    excluir: set[str] | frozenset[str] = EXCLUIR_ROBUSTEZ_DEFECTO,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Carga tablas por hospital de 2023 deduplicando versiones con O/E idéntico y excluyendo las pruebas de esfuerzo."""
    out: dict[str, pd.DataFrame] = {}
    duplicados: list[str] = []
    base = pd.read_parquet(dir_hospitales / f"hospital_2023_{tarea}_{principal}.parquet").copy()
    base["h"] = base["h"].astype(str)
    out["principal"] = base

    for ruta in sorted(dir_hospitales.glob(f"hospital_2023_{tarea}_*.parquet")):
        v = re.sub(rf"hospital_2023_{tarea}_|\.parquet", "", ruta.name)
        if v == principal or v in excluir:
            continue
        t = pd.read_parquet(ruta).copy()
        t["h"] = t["h"].astype(str)
        t_idx = t.set_index("h")["oe"]
        es_dup = any(
            set(t["h"]) == set(o["h"]) and np.allclose(t_idx, o.set_index("h")["oe"].reindex(t_idx.index))
            for o in out.values()
        )
        if es_dup:
            duplicados.append(v)
            continue
        out[v] = t
    return out, duplicados
