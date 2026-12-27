"""Congela el recalibrador de mortalidad sin términos de edad (E0), ajustado con todo 2023. No lee 2024 ni cambia la Fase 4.

Uso: python fase5_evaluacion/congelar_sin_edad.py --trabajo4 <~/tesis_trabajo/fase4_v1.1> --destino <carpeta de congelados>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ / "fase5_evaluacion"), str(RAIZ / "fase4_modelado")]

from modelado.calibracion import fuera_de_muestra  # noqa: E402
from revisado.recalibrador_sin_edad import CurvaRiesgo, CurvaRiesgoEdad  # noqa: E402


def sha(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trabajo4", type=Path, required=True)
    ap.add_argument("--destino", type=Path, required=True)
    a = ap.parse_args()
    ruta = a.destino / "recalibrador_mortalidad_sin_edad.joblib"
    if ruta.exists():
        raise SystemExit(f"ya está congelado: {ruta}")
    d = pd.read_parquet(a.trabajo4 / "oof_2023_mortalidad.parquet")
    assert len(d) == 526_994 and d["ID_EPISODIO"].is_unique
    p, y, e = (d[c].to_numpy(float) for c in ("pred_logistica_ampliada", "y", "EDAD_ANIOS"))
    # Controles: el recalibrador con edad reproduce el congelado y las cifras fuera de muestra de la v1.1.
    oficial = joblib.load(RAIZ / "fase4_modelado/modelos/mortalidad/recalibrador.joblib")
    dif = float(np.max(np.abs(CurvaRiesgoEdad().fit(p, y, e).transformar(p, e) - oficial.transformar(p, e))))
    assert dif < 1e-12, dif
    b = d["bloque"].to_numpy()
    dif_oof = float(np.max(np.abs(fuera_de_muestra(p, y, b, CurvaRiesgoEdad, e) - d["oof_logistica_ampliada"].to_numpy())))
    assert dif_oof < 1e-12, dif_oof
    oof = fuera_de_muestra(p, y, b, CurvaRiesgo, e)
    joven = {n: float(y[m].sum() / oof[m].sum()) for n, m in {"18-29": e <= 29, "30-39": (e > 29) & (e <= 39)}.items()}
    r = CurvaRiesgo().fit(p, y, e)
    assert r.convergio_
    a.destino.mkdir(parents=True, exist_ok=True)
    joblib.dump(r, ruta)
    q = joblib.load(ruta).transformar(p, e)
    assert np.array_equal(q, r.transformar(p, e))
    info = {"archivo": ruta.name, "sha256": sha(ruta), "ajustado_con": "2023 completo", "filas": len(d), "lee_2024": False,
            "oe_2023_ajuste": float(y.sum() / q.sum()), "oe_fuera_de_muestra_menores_40": joven,
            "dif_max_recalibrador_oficial": dif, "dif_max_oof_oficial": dif_oof,
            "sha256_modelo": sha(RAIZ / "fase4_modelado/modelos/mortalidad/modelo_completo.joblib")}
    (a.destino / "recalibrador_mortalidad_sin_edad.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps(info, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
