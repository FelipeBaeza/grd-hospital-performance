"""Métricas y regla única de elección de la Fase 4 v1.1 (reglas_fase4.toml 3.0)."""
import numpy as np
import pandas as pd
import pytest

from modelado import eleccion, metricas
from modelado.config import cargar_reglas

REGLAS = cargar_reglas().eleccion


def prob(n=40000, semilla=1):
    rng = np.random.default_rng(semilla)
    z = rng.normal(-3, 1.3, n)
    p = 1 / (1 + np.exp(-z))
    return (rng.random(n) < p).astype(float), p


def test_un_modelo_bien_calibrado_da_pendiente_uno_y_oe_uno():
    y, p = prob()
    m = metricas.metricas_mortalidad(y, p)
    assert abs(m["pendiente"] - 1) < 0.08 and abs(m["oe_global"] - 1) < 0.05


def test_un_modelo_que_sobreestima_tiene_oe_menor_que_uno():
    y, p = prob()
    assert metricas.metricas_mortalidad(y, np.clip(p * 1.5, 0, 0.99))["oe_global"] < 0.75


def test_un_modelo_demasiado_extremo_tiene_pendiente_menor_que_uno():
    y, p = prob()
    z = np.log(p / (1 - p))
    assert metricas.metricas_mortalidad(y, 1 / (1 + np.exp(-(1.8 * z + 2.4))))["pendiente"] < 0.7


def test_log_loss_castiga_mala_calibracion_con_igual_pr_auc():
    y, p = prob()
    mal = np.sqrt(p)  # mismo orden (mismo PR AUC), peor calibración
    a, b = metricas.metricas_mortalidad(y, p), metricas.metricas_mortalidad(y, mal)
    assert abs(a["pr_auc"] - b["pr_auc"]) < 1e-9 and b["log_loss"] > a["log_loss"]


def test_pr_auc_de_un_azar_es_la_prevalencia():
    rng = np.random.default_rng(0)
    y = (rng.random(50000) < 0.05).astype(float)
    assert abs(metricas.metricas_mortalidad(y, rng.random(50000))["pr_auc"] - 0.05) < 0.01


def test_metricas_de_estadia():
    y = np.array([1, 2, 3, 10.0])
    m = metricas.metricas_estadia(y, y)
    assert m["devianza_poisson"] < 1e-9 and m["oe_global"] == 1


# ------------------------------------------------------------------------------------- regla única v1.1 (tres salidas)
EQUIV = {"kappa": 0.90, "rho": 0.98, "cambian_zona": 1}
NO_EQUIV = {"kappa": 0.70, "rho": 0.98, "cambian_zona": 1}


def test_equivalentes_y_ampliada_pierde_menos_gana_ampliada():
    r = eleccion.aplicar_regla("logistica_simple", "logistica_ampliada", EQUIV, 0.1270, 0.1260, REGLAS)
    assert r["estado"] == "elegido" and r["ganador"] == "logistica_ampliada" and r["equivalente"] is True


def test_equivalentes_y_simple_pierde_menos_o_igual_gana_simple():
    r1 = eleccion.aplicar_regla("poisson_simple", "poisson_ampliada", EQUIV, 4.950, 4.980, REGLAS)
    r2 = eleccion.aplicar_regla("poisson_simple", "poisson_ampliada", EQUIV, 4.950, 4.950, REGLAS)
    assert r1["estado"] == "elegido" and r1["ganador"] == "poisson_simple" and r1["equivalente"] is True
    assert r2["estado"] == "elegido" and r2["ganador"] == "poisson_simple" and r2["equivalente"] is True


def test_no_equivalentes_devuelve_estado_consultar_sin_ganador():
    r = eleccion.aplicar_regla("logistica_simple", "logistica_ampliada", NO_EQUIV, 0.1270, 0.1260, REGLAS)
    assert r["estado"] == "consultar" and r["ganador"] is None and r["equivalente"] is False


@pytest.mark.parametrize("campo,valor", [("kappa", 0.79), ("rho", 0.949), ("cambian_zona", 3)])
def test_cada_condicion_de_equivalencia_cuenta(campo, valor):
    conc = {**EQUIV, campo: valor}
    r = eleccion.aplicar_regla("logistica_simple", "logistica_ampliada", conc, 0.1270, 0.1260, REGLAS)
    assert not r["equivalente"] and r["estado"] == "consultar" and r["ganador"] is None


def test_kappa_indefinido_no_cuenta_como_equivalente():
    r = eleccion.aplicar_regla(
        "logistica_simple", "logistica_ampliada", {"kappa": float("nan"), "rho": 0.99, "cambian_zona": 0}, 0.1270, 0.1260, REGLAS
    )
    assert not r["equivalente"] and r["estado"] == "consultar"


def test_v4_exige_todos_los_grupos_del_embudo():
    g = pd.DataFrame({"grupo_pares": ["General de alta complejidad", "General de mediana complejidad", "Instituto"], "oe": [1.05, 0.95, 1.6]})
    grupos = ["General de alta complejidad", "General de mediana complejidad"]
    assert eleccion.cumple_v4(g, grupos, 0.9, 1.1)
    g.loc[1, "oe"] = 0.85
    assert not eleccion.cumple_v4(g, grupos, 0.9, 1.1)
    assert not eleccion.cumple_v4(g[g["grupo_pares"] == "Instituto"], grupos, 0.9, 1.1)


def test_las_reglas_registradas_son_las_de_v11():
    r = cargar_reglas()
    assert r.version == "3.0" and r.version_fase == "1.1"
    assert r.contrato["n_predictores"] == 34 and r.contrato["filas_mortalidad_principal"] == 2389326
    assert r.cohorte["excluir_hd_mortalidad"] is True and len(r.cohorte["sospechosas"]) == 5
    assert r.eleccion["kappa_min"] == 0.80 and r.eleccion["rho_min"] == 0.95 and r.eleccion["max_cambios_zona"] == 2
    assert r.candidatos == {
        "mortalidad": ["logistica_simple", "logistica_ampliada"],
        "estadia": ["poisson_simple", "poisson_ampliada"],
        "sensibilidad": "lightgbm",
    }
    assert len(r.combinaciones["mortalidad"]) == 10 and len(r.combinaciones["estadia"]) == 10
    assert r.recalibracion["bloques"] == 5 and r.recalibracion["mortalidad"] == "curva_riesgo_edad" and r.recalibracion["estadia"] == "curva_media"
    assert r.particion["anios_entrenamiento"] == [2019, 2020, 2021, 2022] and r.particion["anio_calibracion"] == 2023
