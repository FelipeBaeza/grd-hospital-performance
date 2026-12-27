"""Tablas que pidió el profesor guía el 23-12-2026 (puntos 2.1 y 2.2), con nombre de hospital. Uso interno: escribe FUERA del repositorio.

Uso: python fase5_evaluacion/tablas_revision_2026_12_23.py --trabajo <~/tesis_trabajo/fase5_v1.0/ensayo_2023> --anio 2023 --nombres Hospitales.csv --destino <carpeta>
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("trabajo", "nombres", "destino"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--anio", type=int, required=True)
    a = ap.parse_args()
    if RAIZ in a.destino.resolve().parents:
        raise SystemExit("las tablas con nombres no se escriben dentro del repositorio")
    a.destino.mkdir(parents=True, exist_ok=True)
    with open(a.nombres, encoding="utf-8-sig", newline="") as f:
        muestra = f.read(2000)
        f.seek(0)
        nombres = {r[0].strip(): r[1].strip() for r in csv.reader(f, csv.Sniffer().sniff(muestra, ",;")) if len(r) > 1}
    for tarea in ("mortalidad", "estadia"):
        d = pd.read_parquet(a.trabajo / "hospitales" / f"hospital_{a.anio}_{tarea}_principal.parquet").astype({"h": str})
        m = pd.read_csv(a.trabajo / "hospitales" / f"hospitales_marca_decision_{a.anio}_{tarea}.csv", dtype={"h": str})
        for t in (d, m):
            t.insert(0, "hospital", t["h"].map(nombres))
            assert t["hospital"].notna().all(), t.loc[t["hospital"].isna(), "h"].tolist()
        d = d.sort_values(["zona3", "oe"])
        d[["hospital", "grupo_pares", "oe", "ic_inf", "ic_sup", "zona3", "marca_decision", "motivo_marca"]].to_csv(
            a.destino / f"situacion_{a.anio}_{tarea}.csv", index=False)
        print(f"\n{tarea} {a.anio}: {d['zona3'].value_counts().reindex(['bajo', 'dentro', 'sobre'], fill_value=0).to_dict()}")
        for s, etiqueta in (("s2", "con_nivel_de_cuidado"), ("s3", "sin_tipo_ingreso_ni_procedencia")):
            c = m[m[f"cambia_{s}"]][["hospital", "oe", "zona3", f"oe_{s}", f"zona3_{s}"]]
            c.columns = ["hospital", "oe_antes", "situacion_antes", "oe_despues", "situacion_despues"]
            c.to_csv(a.destino / f"cambian_{a.anio}_{tarea}_{etiqueta}.csv", index=False)
            print(f"-- {etiqueta}: {len(c)} cambian\n{c.round(2).to_string(index=False)}")


if __name__ == "__main__":
    main()
