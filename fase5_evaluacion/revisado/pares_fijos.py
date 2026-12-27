"""Lectura por grupo de pares con factores FIJOS de 2023 (sin recalcularlos con 2024).

``modelado.pares.embudo_pares`` recalcula los factores de cada grupo a partir de la tabla que recibe.
En la Fase 5 (protocolo v1.0, sección 4.7) los factores de ``factores_pares.json`` deben aplicarse fijos.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ / "fase4_modelado") not in sys.path:
    sys.path.insert(0, str(RAIZ / "fase4_modelado"))

from modelado import indicador, pares  # noqa: E402


def cargar_factores_fijos(ruta: Path | str, tarea: str) -> dict[str, float]:
    """Lee ``factores_pares.json`` y devuelve ``{grupo_pares: factor}`` para la tarea pedida."""
    datos = json.loads(Path(ruta).read_text(encoding="utf8"))
    bloque = datos["tareas"][tarea]["factores"]
    return {str(gp): float(info["factor"]) for gp, info in bloque.items()}


def embudo_pares_fijos(
    tabla: pd.DataFrame,
    disp: float,
    cfg: dict,
    factores: dict[str, float],
    tarea: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Aplica factores FIJOS por grupo de pares al esperado de cada hospital elegible y clasifica en el embudo.

    No recalcula los factores a partir de ``tabla``. Reutiliza ``indicador.tau2``, ``indicador.clasificar``
    e ``indicador.ic_poisson``.
    """
    grupos_cfg = cfg.get("grupos_embudo")
    el = pares._elegibles(tabla, grupos_cfg)
    if el.empty:
        return el.copy(), {
            "factores_aplicados": dict(factores),
            "oe_grupos_antes_factor": {},
            "oe_grupos_despues_factor": {},
            "tau2_original": 0.0,
            "tau2_pares": 0.0,
            "dispersion": float(disp),
            "n_elegibles": 0,
            "fuera_95_original": 0,
            "fuera_95_pares": 0,
            "pct_fuera_95_original": float("nan"),
            "pct_fuera_95_pares": float("nan"),
        }

    grupos_presentes = set(el["grupo_pares"].astype(str).unique().tolist())
    faltantes = sorted(grupos_presentes - set(factores.keys()))
    if faltantes:
        raise ValueError(f"faltan factores fijos para los grupos de pares: {faltantes}")

    obs = el["observado"].to_numpy(float)
    esp_orig = el["esperado"].to_numpy(float)
    t2_orig = indicador.tau2(obs, esp_orig, disp, cfg["winsor"])
    c_orig = indicador.clasificar(obs, esp_orig, t2_orig, cfg["z_alerta"], cfg["z_senal"], disp)
    z3_orig = el["zona3"].to_numpy(str) if "zona3" in el.columns else pares._zona3(c_orig["zona"])

    f_hosp = el["grupo_pares"].astype(str).map(factores).to_numpy(float)
    esp_par = esp_orig * f_hosp

    t2_par = indicador.tau2(obs, esp_par, disp, cfg["winsor"])
    c_par = indicador.clasificar(obs, esp_par, t2_par, cfg["z_alerta"], cfg["z_senal"], disp)

    out = pd.DataFrame({"h": el["h"].astype(str)})
    if "n_egresos" in el.columns:
        out["n_egresos"] = el["n_egresos"].to_numpy()
    out["observado"] = obs
    out["esperado_original"] = esp_orig
    out["factor_grupo_fijo"] = f_hosp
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
    out["zona3"] = pares._zona3(out["zona"])

    g_antes = (
        out.groupby("grupo_pares", sort=True)
        .agg(observado=("observado", "sum"), esperado_original=("esperado_original", "sum"), esperado=("esperado", "sum"))
    )
    oe_antes = {str(gp): float(r["observado"] / r["esperado_original"]) for gp, r in g_antes.iterrows()}
    oe_despues = {str(gp): float(r["observado"] / r["esperado"]) for gp, r in g_antes.iterrows()}

    fuera_orig = int(np.sum(z3_orig != "dentro"))
    fuera_par = int((out["zona3"] != "dentro").sum())
    resumen = {
        "factores_aplicados": {str(gp): float(factores[str(gp)]) for gp in sorted(grupos_presentes)},
        "oe_grupos_antes_factor": oe_antes,
        "oe_grupos_despues_factor": oe_despues,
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
