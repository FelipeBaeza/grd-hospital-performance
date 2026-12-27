"""Pruebas unitarias de la lectura por grupo de pares (Enmienda E-pares, Fase 4 v1.1)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from modelado import indicador, pares, verificacion
from modelado.config import RAIZ, cargar_reglas

CFG = {**cargar_reglas().indicador}


def _tabla_sintetica(n_alta: int = 40, n_med: int = 10, sesgo_med: float = 0.75, semilla: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    n = n_alta + n_med
    grupos = ["General de alta complejidad"] * n_alta + ["General de mediana complejidad"] * n_med
    esp = np.concatenate([rng.uniform(200.0, 600.0, n_alta), rng.uniform(120.0, 260.0, n_med)])
    efectos = np.exp(rng.normal(0.0, 0.10, n))
    efectos[n_alta:] *= sesgo_med
    obs = rng.poisson(esp * efectos).astype(float)
    return pd.DataFrame({
        "h": [f"H{i:03d}" for i in range(n)],
        "n_egresos": np.full(n, 2000),
        "observado": obs,
        "esperado": esp,
        "grupo_pares": grupos,
        "elegible": True,
        "oe": obs / esp,
    })


def test_tras_reescalado_el_oe_de_cada_grupo_es_exactamente_uno():
    t = _tabla_sintetica()
    tp, res = pares.embudo_pares(t, disp=1.0, cfg=CFG, tarea="mortalidad")
    for g, sub in tp.groupby("grupo_pares"):
        oe_g = sub["observado"].sum() / sub["esperado"].sum()
        assert abs(oe_g - 1.0) < 1e-12, f"O/E del grupo {g} = {oe_g}"
    assert set(res["factores_grupo"]) == set(CFG["grupos_embudo"])


def test_factores_grupo_con_ic_y_escritura_json(tmp_path):
    t = _tabla_sintetica()
    f1 = pares.factores_grupo_con_ic(t, CFG["grupos_embudo"], replicas=300, semilla=20261213)
    f2 = pares.factores_grupo_con_ic(t, CFG["grupos_embudo"], replicas=300, semilla=20261213)
    assert f1 == f2
    for gp in CFG["grupos_embudo"]:
        assert f1[gp]["ic95_inf"] < f1[gp]["factor"] < f1[gp]["ic95_sup"]
    ruta = pares.escribir_factores_pares(tmp_path / "factores_pares.json", {"mortalidad": {"factores": f1}}, cargar_reglas())
    obj = json.loads(ruta.read_text(encoding="utf8"))
    assert obj["version_fase"] == "1.1" and obj["anio_calibracion"] == 2023 and "mortalidad" in obj["tareas"]


def test_el_orden_dentro_de_cada_grupo_no_cambia():
    t = _tabla_sintetica()
    tp, _ = pares.embudo_pares(t, disp=1.0, cfg=CFG, tarea="mortalidad")
    m = t[["h", "grupo_pares", "oe"]].merge(tp[["h", "oe"]], on="h", suffixes=("_orig", "_par"))
    for g, sub in m.groupby("grupo_pares"):
        rho = spearmanr(sub["oe_orig"], sub["oe_par"]).statistic
        assert abs(rho - 1.0) < 1e-12, f"Orden alterado en {g}: rho={rho}"
        orden_o = sub.sort_values("oe_orig")["h"].tolist()
        orden_p = sub.sort_values("oe_par")["h"].tolist()
        assert orden_o == orden_p


def test_con_un_solo_grupo_coincide_con_el_embudo_original():
    t = _tabla_sintetica(n_alta=45, n_med=0)
    t["esperado"] = t["esperado"] * (t["observado"].sum() / t["esperado"].sum())
    t["oe"] = t["observado"] / t["esperado"]
    t2_orig = indicador.tau2(t["observado"].to_numpy(), t["esperado"].to_numpy(), 1.0, CFG["winsor"])
    c_orig = indicador.clasificar(t["observado"].to_numpy(), t["esperado"].to_numpy(), t2_orig, CFG["z_alerta"], CFG["z_senal"], 1.0)

    tp, res = pares.embudo_pares(t, disp=1.0, cfg=CFG, tarea="mortalidad")
    assert abs(res["tau2_pares"] - t2_orig) < 1e-12
    assert np.allclose(tp["oe"].to_numpy(), c_orig["oe"].to_numpy())
    assert np.allclose(tp["lim_sup_95"].to_numpy(), c_orig["lim_sup_95"].to_numpy())
    assert (tp["zona"].to_numpy() == c_orig["zona"].to_numpy()).all()


def test_hospital_mediano_peor_de_su_grupo_queda_sobre_aunque_oe_nacional_sea_menor_que_uno():
    n_alta, n_med = 50, 10
    esp = np.concatenate([np.full(n_alta, 400.0), np.full(n_med, 300.0)])
    obs_alta = np.full(n_alta, 400.0)
    obs_med = np.array([186.0] * 9 + [285.0])
    obs = np.concatenate([obs_alta, obs_med])
    esp = esp * (obs.sum() / esp.sum())
    grupos = ["General de alta complejidad"] * n_alta + ["General de mediana complejidad"] * n_med
    t = pd.DataFrame({
        "h": [f"H{i:03d}" for i in range(n_alta + n_med)],
        "n_egresos": np.full(n_alta + n_med, 3000),
        "observado": obs,
        "esperado": esp,
        "grupo_pares": grupos,
        "elegible": True,
    })
    t["oe"] = t["observado"] / t["esperado"]

    t2_o = indicador.tau2(t["observado"].to_numpy(), t["esperado"].to_numpy(), 1.0, CFG["winsor"])
    c_o = indicador.clasificar(t["observado"].to_numpy(), t["esperado"].to_numpy(), t2_o, CFG["z_alerta"], CFG["z_senal"], 1.0)
    assert t.iloc[-1]["oe"] < 1.0
    assert c_o.iloc[-1]["zona"] == "dentro de lo esperado"

    tp, _ = pares.embudo_pares(t, disp=1.0, cfg=CFG, tarea="mortalidad")
    peor = tp[tp["h"] == f"H{n_alta + n_med - 1:03d}"].iloc[0]
    assert peor["oe"] > 1.35
    assert peor["zona3"] == "sobre"


def test_ic_estadia_usa_dispersion_y_recuperar_disp_coincide():
    t = _tabla_sintetica()
    disp = 5.8
    t2_o = indicador.tau2(t["observado"].to_numpy(), t["esperado"].to_numpy(), disp, CFG["winsor"])
    c_o = indicador.clasificar(t["observado"].to_numpy(), t["esperado"].to_numpy(), t2_o, CFG["z_alerta"], CFG["z_senal"], disp)
    t_full = pd.concat([t.drop(columns=["oe"]), c_o], axis=1)
    d_rec, t2_rec = pares.recuperar_disp_tau2(t_full, CFG["z_alerta"])
    assert abs(d_rec - disp) < 1e-6 and abs(t2_rec - t2_o) < 1e-6

    tp, res = pares.embudo_pares(t, disp=disp, cfg=CFG, tarea="estadia")
    s = np.sqrt(disp / tp["esperado"].to_numpy())
    assert np.allclose(tp["ic_sup"].to_numpy(), tp["oe"].to_numpy() + 1.96 * s)
    assert np.allclose(tp["ic_inf"].to_numpy(), np.clip(tp["oe"].to_numpy() - 1.96 * s, 0.0, None))
    assert abs(res["dispersion"] - disp) < 1e-12


def test_codigo_de_pares_no_lee_nada_del_anio_sellado():
    assert verificacion.codigo_que_toca_2024() == []
    for ruta in (RAIZ / "modelado" / "pares.py", RAIZ / "run_pares.py", RAIZ / "config" / "enmienda_pares.toml"):
        txt = ruta.read_text(encoding="utf8")
        assert "2024" not in txt, f"Referencia prohibida al año sellado encontrada en {ruta.name}"
        assert verificacion.LLAMADAS_SELLADAS.search(txt) is None
