"""Efecto, en 2023, de los egresos con diagnóstico principal de embarazo (capítulo XV de la CIE-10) que la regla EX03 no excluye.

EX03 saca la categoría 14 del GRD, que contiene solo partos. Los abortos y las hospitalizaciones del embarazo o del posparto están en la 13.
Se quitan esos egresos de 2023 y se vuelve a clasificar cada hospital con el código de la Fase 4 v1.1. No se entrena ni se recalibra ningún
modelo: usa las predicciones de 2023 ya guardadas. No lee 2024. Criterio (V2 de la Fase 1 v1.1, fijado antes de medir): kappa de 0,60 o más y al menos dos
tercios de los hospitales marcados siguen marcados. La salida no lleva hospitales.

Uso: python medicion_embarazo_2023.py --capas <capas de la Fase 3> --trabajo <trabajo de la Fase 4 v1.1>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ.parent / "fase4_modelado"))
from modelado import indicador  # noqa: E402
from modelado.config import cargar_reglas  # noqa: E402

MODELO = {"mortalidad": "logistica_ampliada", "estadia": "poisson_ampliada"}


def medir(capas: Path, trabajo: Path) -> pd.DataFrame:
    cfg, filas = cargar_reglas().indicador, []
    for tarea, modelo in MODELO.items():
        oof = pd.read_parquet(trabajo / f"oof_2023_{tarea}.parquet")
        cap = pd.read_parquet(capas / "oro" / f"matriz_{tarea}.parquet", columns=["ID_EPISODIO", "GRUPO_CLINICO"], filters=[("ANIO_EGRESO", "==", 2023)])
        n = len(oof)
        oof = oof.merge(cap, on="ID_EPISODIO", how="left", validate="one_to_one")
        assert len(oof) == n and oof["GRUPO_CLINICO"].notna().all()
        oficial = pd.read_parquet(trabajo / "hospitales" / f"hospital_2023_{tarea}_{modelo}.parquet")
        pares = oficial[["h", "grupo_pares"]].rename(columns={"h": "COD_HOSPITAL"})

        def tabla(d):
            y = d["y"].to_numpy(float)
            e, _ = indicador.reescalar(y, d[f"oof_{modelo}"].to_numpy(float))
            return indicador.tabla_hospital(d["COD_HOSPITAL"].astype(str).to_numpy(), y, e, tarea, cfg, pares)[0]

        base = tabla(oof)
        c = base.merge(oficial, on="h", suffixes=("", "_of"))
        assert len(c) == len(oficial) == len(base) and (c["zona3"] == c["zona3_of"]).all() and np.allclose(c["oe"], c["oe_of"]), "no reproduce la clasificación oficial"
        xv = oof["GRUPO_CLINICO"] == "XV"
        otra = tabla(oof[~xv])
        r = indicador.concordancia(base, otra)
        filas.append({"indicador": tarea, "egresos_2023": n, "egresos_embarazo": int(xv.sum()),
                      **r, **{f"base_{z}": int((base["zona3"] == z).sum()) for z in ("bajo", "dentro", "sobre")},
                      **{f"sin_{z}": int((otra["zona3"] == z).sum()) for z in ("bajo", "dentro", "sobre")},
                      "cumple_v2": bool(r["kappa"] >= 0.60 and r["fraccion_siguen_marcados"] >= 2 / 3)})
    return pd.DataFrame(filas)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--capas", type=Path, required=True)
    a.add_argument("--trabajo", type=Path, required=True)
    x = a.parse_args()
    t = medir(x.capas, x.trabajo)
    t.to_csv(RAIZ / "salidas" / "tablas" / "medicion_embarazo_2023.csv", index=False)
    print(t.T.to_string())
