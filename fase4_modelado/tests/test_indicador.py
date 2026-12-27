"""Indicador por hospital dentro de la Fase 4: embudo, concordancia, remuestreo de hospitales, reescalado anual y deciles."""
import numpy as np
import pandas as pd

from modelado import indicador
from modelado.config import cargar_reglas

CFG = {**cargar_reglas().indicador, "min_egresos": 50, "min_esperado": 1}


def hospitales(n_hosp=40, n=400, semilla=0, extremos=(0, 1)):
    rng = np.random.default_rng(semilla)
    h = np.repeat([str(100 + i) for i in range(n_hosp)], n)
    p = rng.uniform(0.02, 0.12, len(h))
    efecto = np.ones(n_hosp)
    efecto[list(extremos)] = [2.5, 0.2]
    y = (rng.random(len(h)) < np.clip(p * np.repeat(efecto, n), 0, 1)).astype(float)
    return h, y, p


def test_un_hospital_que_muere_mucho_mas_queda_sobre_lo_esperado():
    h, y, p = hospitales()
    t, r = indicador.tabla_hospital(h, y, p, "mortalidad", CFG)
    z = dict(zip(t["h"], t["zona3"]))
    assert z["100"] == "sobre" and z["101"] == "bajo" and r["n_elegibles"] == 40
    assert (t.loc[~t["h"].isin(["100", "101"]), "zona3"] == "dentro").mean() > 0.85


def test_solo_entran_los_grupos_del_embudo_y_con_volumen():
    h, y, p = hospitales(n_hosp=6)
    pares = pd.DataFrame({"COD_HOSPITAL": [str(100 + i) for i in range(6)], "grupo_pares": ["General de alta complejidad"] * 4 + ["Instituto", "Pediátrico"]})
    t, _ = indicador.tabla_hospital(h, y, p, "mortalidad", CFG, pares)
    assert set(t["h"]) == {"100", "101", "102", "103"}
    t2, _ = indicador.tabla_hospital(h, y, p, "mortalidad", {**CFG, "min_egresos": 500}, pares)
    assert t2.empty


def test_la_varianza_entre_hospitales_crece_con_la_heterogeneidad():
    rng = np.random.default_rng(1)
    e = np.full(50, 100.0)
    homog = rng.poisson(e)
    heter = rng.poisson(e * rng.lognormal(0, 0.4, 50))
    assert indicador.tau2(heter, e) > indicador.tau2(homog, e) >= 0


def test_concordancia_de_un_modelo_consigo_mismo_es_perfecta():
    h, y, p = hospitales()
    t, _ = indicador.tabla_hospital(h, y, p, "mortalidad", CFG)
    c = indicador.concordancia(t, t)
    assert c["kappa"] == 1 and c["rho"] == 1 and c["cambian_zona"] == 0 and c["fraccion_siguen_marcados"] == 1


def test_concordancia_detecta_un_cambio_de_zona():
    h, y, p = hospitales()
    a, _ = indicador.tabla_hospital(h, y, p, "mortalidad", CFG)
    b = a.copy()
    b.loc[b["h"] == "100", "zona3"] = "dentro"
    c = indicador.concordancia(a, b)
    assert c["cambian_zona"] == 1 and c["kappa"] < 1 and c["siguen_marcados"] == c["marcados_base"] - 1


def test_reescalar_deja_el_oe_nacional_en_uno_sin_cambiar_el_orden():
    h, y, p = hospitales()
    e, f = indicador.reescalar(y, p * 1.3)
    assert abs(y.sum() / e.sum() - 1) < 1e-12 and abs(f - y.sum() / (p * 1.3).sum()) < 1e-12
    t1, _ = indicador.tabla_hospital(h, y, p * 1.3, "mortalidad", CFG)
    t2, _ = indicador.tabla_hospital(h, y, e, "mortalidad", CFG)
    assert indicador.concordancia(t1, t2)["rho"] == 1


def test_el_remuestreo_es_por_hospitales_completos_y_pareado():
    h, y, p = hospitales(n_hosp=20, n=200)
    b = indicador.bootstrap_hospitales("mortalidad", y, h, {"a": p, "b": p}, 30, 5)
    a_, b_ = b[b["modelo"] == "a"].reset_index(drop=True), b[b["modelo"] == "b"].reset_index(drop=True)
    assert len(a_) == 30 and np.allclose(a_["log_loss"], b_["log_loss"]) and np.allclose(a_["pr_auc"], b_["pr_auc"])
    assert a_["log_loss"].std() > 0
    # sin remuestreo (cada hospital una vez) el valor coincide con el de la muestra completa
    from modelado.metricas import metricas_mortalidad
    m = metricas_mortalidad(y, p)
    lo, hi = indicador.ic(a_["log_loss"])
    assert lo < m["log_loss"] < hi


def test_el_pr_auc_ponderado_coincide_con_sklearn_sin_pesos():
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(2)
    y = (rng.random(3000) < 0.1).astype(float)
    p = np.clip(rng.random(3000) * 0.3 + y * 0.2, 0, 1)
    inv = np.zeros(3000, dtype=int)
    pr, auc = indicador._auc_ponderados(y, p, inv, np.ones((1, 1)))
    assert abs(pr[0] - average_precision_score(y, p)) < 1e-9 and abs(auc[0] - roc_auc_score(y, p)) < 1e-9


def test_devianza_de_estadia_por_fila():
    y = np.array([1.0, 3.0, 2.0])
    d = indicador.perdidas_por_fila("estadia", y, y + 1e-12)["devianza_poisson"]
    assert np.all(np.abs(d) < 1e-6)


def test_deciles_reparten_los_egresos_en_partes_iguales():
    rng = np.random.default_rng(3)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(float)
    t = indicador.tabla_deciles(y, p)
    assert len(t) == 10 and (t["n"] == 100).all() and indicador.error_por_deciles(y, p) < 0.1


def test_oe_por_grupo_suma_lo_observado():
    h, y, p = hospitales(n_hosp=4, n=100)
    pares = pd.DataFrame({"COD_HOSPITAL": ["100", "101", "102", "103"], "grupo_pares": ["A", "A", "B", "B"]})
    g = indicador.oe_por_grupo(h, y, p, pares)
    assert g["observado"].sum() == y.sum() and set(g["grupo_pares"]) == {"A", "B"} and (g["hospitales"] == 2).all()
