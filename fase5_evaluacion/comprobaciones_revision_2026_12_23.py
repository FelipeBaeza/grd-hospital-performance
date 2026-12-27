"""Comprobaciones de los puntos 1 (edad en estadía) y 3 (menor riesgo y mediana complejidad) de la revisión del 23-12-2026. Solo 2023.

Uso: python fase5_evaluacion/comprobaciones_revision_2026_12_23.py --trabajo4 <~/tesis_trabajo/fase4_v1.1> --salida <archivo .json fuera del repositorio>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trabajo4", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args()
    r: dict = {}

    # Mortalidad: ¿el O/E bajo de mediana complejidad viene de los pacientes de menor riesgo?
    m, h = _leer(a.trabajo4, "mortalidad", "logistica_ampliada")
    m["mitad"] = np.where(m["e"].rank(method="first") <= len(m) / 2, "menor riesgo", "mayor riesgo")
    m["decil"] = pd.qcut(m["e"].rank(method="first"), 10, labels=False)
    f = m.groupby("decil")[["y", "e"]].sum()
    m["e_corr"] = m["e"] * m["decil"].map(f["y"] / f["e"])
    r["nacional_por_mitad"] = _oe(m, "mitad")
    med = m[m["grupo_pares"] == "General de mediana complejidad"]
    r["mediana_por_mitad"] = _oe(med, "mitad")
    r["mediana_oe"] = float(med["y"].sum() / med["e"].sum())
    r["mediana_oe_corrigiendo_por_decil"] = float(med["y"].sum() / med["e_corr"].sum())
    r["proporcion_menor_riesgo"] = {"nacional": float((m["mitad"] == "menor riesgo").mean()), "mediana": float((med["mitad"] == "menor riesgo").mean())}

    # Estadía: patrón por edad y su efecto en los hospitales
    s, h = _leer(a.trabajo4, "estadia", "poisson_ampliada")
    s["tramo"] = pd.cut(s["EDAD_ANIOS"], [17, 29, 39, 49, 59, 69, 79, 89, 200], labels=["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89", "90+"]).astype(str)
    f = s.groupby("tramo")[["y", "e"]].sum()
    r["estadia_oe_por_edad"] = (f["y"] / f["e"]).to_dict()
    s["e_corr"] = s["e"] * s["tramo"].map(f["y"] / f["e"])
    g = s.groupby("COD_HOSPITAL")[["y", "e", "e_corr"]].sum()
    r["estadia_max_cambio_oe_hospital"] = float((g["y"] / g["e_corr"] - g["y"] / g["e"]).abs().max())
    s["mayor"] = s["EDAD_ANIOS"] >= 70
    nac, por = float(s["mayor"].mean()), s.groupby("COD_HOSPITAL")["mayor"].mean()
    r["estadia_70_o_mas"] = {"nacional": nac, "hospitales": int(len(por)), "hospitales_1_5_veces_nacional": int((por >= 1.5 * nac).sum()),
                             "hospitales_sobre_nacional": int((por > nac).sum()), "mediana_hospitales": float(por.median()), "maximo": float(por.max())}
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    a.salida.write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps(r, indent=1, ensure_ascii=False))


def _leer(trabajo4: Path, tarea: str, modelo: str):
    h = pd.read_parquet(trabajo4 / "hospitales" / f"hospital_2023_{tarea}_{modelo}.parquet")[["h", "grupo_pares"]].astype({"h": str})
    d = pd.read_parquet(trabajo4 / f"oof_2023_{tarea}.parquet", columns=["COD_HOSPITAL", "y", "EDAD_ANIOS", f"esperado_{modelo}"])
    d = d.rename(columns={f"esperado_{modelo}": "e"}).astype({"COD_HOSPITAL": str})
    todo = d.merge(h, left_on="COD_HOSPITAL", right_on="h", how="left")
    if tarea == "estadia":
        todo = todo[todo["h"].notna()].copy()      # los 62 hospitales que se clasifican
    return todo, h


def _oe(d: pd.DataFrame, col: str) -> dict:
    g = d.groupby(col).agg(observadas=("y", "sum"), esperadas=("e", "sum"))
    g["oe"] = g["observadas"] / g["esperadas"]
    return g.round(4).to_dict("index")


if __name__ == "__main__":
    main()
