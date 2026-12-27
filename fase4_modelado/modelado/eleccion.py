"""Regla única de elección entre la versión simple y la ampliada (Fase 4 v1.1, reglas_fase4.toml 3.0).

1) Las dos versiones son equivalentes para el indicador de 2023 si se cumplen las tres condiciones:
   kappa >= kappa_min (0,80), Spearman >= rho_min (0,95) y cambian de zona <= max_cambios_zona (2).
2) Si son equivalentes, se elige la que predice mejor fuera de muestra en 2021 y 2022:
   menor pérdida logarítmica media en mortalidad y menor devianza de Poisson media en estadía.
3) Si no son equivalentes, no se elige en forma automática: el estado queda en ``consultar`` y la etapa se detiene con mensaje claro.

V4 (O/E por grupo de pares) se informa para las dos versiones y no decide.
"""
from __future__ import annotations

import pandas as pd


def cumple_v4(oe_grupos: pd.DataFrame, grupos: list[str], v4_min: float, v4_max: float) -> bool:
    g = oe_grupos[oe_grupos["grupo_pares"].isin(grupos)]
    return bool(len(g)) and bool(((g["oe"] >= v4_min) & (g["oe"] <= v4_max)).all())


def aplicar_regla(
    simple: str,
    ampliada: str,
    conc: dict,
    perdida_simple: float,
    perdida_ampliada: float,
    reglas: dict,
) -> dict:
    """Aplica la regla única de elección v1.1 entre ``simple`` y ``ampliada``.

    Devuelve ``estado`` ("elegido" o "consultar"), ``ganador`` (nombre del candidato o ``None``), ``motivo``, ``equivalente``
    y las pérdidas medias 2021–2022 usadas para el desempate cuando son equivalentes.
    """
    equivalente = (
        conc.get("kappa", float("nan")) >= reglas["kappa_min"]
        and conc.get("rho", float("nan")) >= reglas["rho_min"]
        and conc.get("cambian_zona", 10 ** 6) <= reglas["max_cambios_zona"]
    )
    if not equivalente:
        return {
            "estado": "consultar",
            "ganador": None,
            "motivo": (
                "no equivalentes en 2023 (kappa, Spearman o cambios de zona fuera de umbral): "
                "no se elige automáticamente; informar y consultar"
            ),
            "equivalente": False,
            "perdida_media_simple": float(perdida_simple),
            "perdida_media_ampliada": float(perdida_ampliada),
        }
    if perdida_ampliada < perdida_simple:
        ganador = ampliada
        motivo = (
            f"equivalentes en 2023; menor pérdida media 2021–2022 para {ampliada} "
            f"({perdida_ampliada:.6f} frente a {perdida_simple:.6f})"
        )
    else:
        ganador = simple
        motivo = (
            f"equivalentes en 2023; menor o igual pérdida media 2021–2022 para {simple} "
            f"({perdida_simple:.6f} frente a {perdida_ampliada:.6f})"
        )
    return {
        "estado": "elegido",
        "ganador": ganador,
        "motivo": motivo,
        "equivalente": True,
        "perdida_media_simple": float(perdida_simple),
        "perdida_media_ampliada": float(perdida_ampliada),
    }
