import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modelado import calibracion, metricas
from modelado.config import RAIZ_PROYECTO


def datos(n=60000, shift=0.6, semilla=3):
    rng = np.random.default_rng(semilla)
    z = rng.normal(-3, 1.2, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    return y, 1 / (1 + np.exp(-(z + shift)))            # el modelo sobreestima


def test_platt_corrige_el_nivel():
    y, p = datos()
    antes = metricas.metricas_mortalidad(y, p)
    r = calibracion.Platt().fit(p, y)
    despues = metricas.metricas_mortalidad(y, r.transformar(p))
    assert antes["oe_global"] < 0.85 and abs(despues["oe_global"] - 1) < 0.02 and abs(despues["pendiente"] - 1) < 0.03


def test_factor_unico_deja_oe_en_uno():
    rng = np.random.default_rng(1)
    mu = rng.uniform(2, 10, 20000)
    y = rng.poisson(mu * 0.8).astype(float)
    r = calibracion.FactorUnico().fit(mu, y)
    assert abs(y.sum() / r.transformar(mu).sum() - 1) < 1e-9


def test_el_recalibrador_exige_filas_de_2023():
    y, p = datos(1000)
    edad = np.full(1000, 50.0)
    with pytest.raises(calibracion.FueraDeAnio):
        calibracion.ajustar_final("mortalidad", "platt", p, y, np.array([2022] * 500 + [2023] * 500), 2023)
    r = calibracion.ajustar_final("mortalidad", "platt", p, y, np.full(1000, 2023), 2023)
    assert isinstance(r, calibracion.Platt)
    r_e1 = calibracion.ajustar_final("mortalidad", "curva_riesgo_edad", p, y, np.full(1000, 2023), 2023, edad=edad)
    assert isinstance(r_e1, calibracion.CurvaRiesgoEdad)


def test_los_bloques_son_contiguos_en_el_tiempo_y_del_mismo_tamano():
    fechas = pd.Series(pd.date_range("2023-01-01", periods=1000, freq="D").to_numpy()[np.random.default_rng(0).permutation(1000)])
    b = calibracion.bloques_temporales(fechas, 5)
    assert sorted(np.bincount(b)) == [200] * 5
    for k in range(4):
        assert fechas[b == k].max() < fechas[b == k + 1].min()


def test_la_validacion_cruzada_nunca_ajusta_con_el_bloque_que_predice():
    y, p = datos(20000)
    bloques = calibracion.bloques_temporales(pd.Series(np.arange(len(y))), 5)

    class Espia(calibracion.Platt):
        vistos = []

        def fit(self, p_, y_):
            Espia.vistos.append(len(p_))
            return super().fit(p_, y_)
    oof = calibracion.fuera_de_muestra(p, y, bloques, Espia)
    assert Espia.vistos == [16000] * 5 and len(oof) == 20000 and np.isfinite(oof).all()


def test_se_prefiere_el_metodo_simple_si_hay_empate():
    y, p = datos(30000)
    bloques = calibracion.bloques_temporales(pd.Series(np.arange(len(y))), 5)
    r = calibracion.comparar_metodos("mortalidad", p, y, bloques, empate=0.5)
    assert r["elegido"] == "platt" and set(r["metricas"]) == {"sin_calibrar", "platt", "isotonica"}
    assert r["metricas"]["platt"]["brier"] < r["metricas"]["sin_calibrar"]["brier"]


def test_la_isotonica_gana_si_la_forma_no_es_logistica():
    rng = np.random.default_rng(5)
    p = rng.uniform(0.001, 0.4, 80000)
    y = (rng.random(80000) < np.where(p < 0.2, 0.01, 0.5)).astype(float)
    bloques = calibracion.bloques_temporales(pd.Series(np.arange(len(y))), 5)
    assert calibracion.comparar_metodos("mortalidad", p, y, bloques, empate=0.005)["elegido"] == "isotonica"


def test_las_cifras_de_2023_no_dan_oe_uno_por_construccion():
    """Observación 3: recalibrando dentro de muestra el O/E es 1 exacto; fuera de muestra, por bloques, no."""
    y, p = datos(30000)
    dentro = calibracion.FactorUnico().fit(p, y).transformar(p)
    bloques = calibracion.bloques_temporales(pd.Series(np.arange(len(y))), 5)
    fuera = calibracion.fuera_de_muestra(p, y, bloques, calibracion.FactorUnico)
    assert abs(y.sum() / dentro.sum() - 1) < 1e-12 and abs(y.sum() / fuera.sum() - 1) > 1e-6


def test_recalibradores_v11_solo_reciben_prediccion_y_edad_nunca_hospital():
    for cls in (calibracion.CurvaRiesgoEdad, calibracion.CurvaMedia):
        sig_fit = set(inspect.signature(cls.fit).parameters) - {"self"}
        sig_tr = set(inspect.signature(cls.transformar).parameters) - {"self"}
        assert sig_fit <= {"p", "mu", "y", "edad"}
        assert sig_tr <= {"p", "mu", "edad"}
        assert not ({"hospital", "h", "COD_HOSPITAL"} & (sig_fit | sig_tr))
    y, p = datos(1000)
    with pytest.raises(ValueError):
        calibracion.CurvaRiesgoEdad().fit(p, y)
    with pytest.raises(TypeError):
        calibracion.CurvaRiesgoEdad().fit(p, y, edad=np.full(1000, 50.0), hospital=np.full(1000, "101"))


def test_curva_riesgo_edad_y_curva_media_igualan_al_exploratorio():
    exp_dir = RAIZ_PROYECTO / "fase4_exploratorio" / "logistica_mejorada"
    if not (exp_dir / "ronda8" / "prueba8.py").exists() or not (exp_dir / "ronda6" / "prueba6.py").exists():
        pytest.skip("fase4_exploratorio no disponible")
    for d in (exp_dir / "ronda8", exp_dir / "ronda7", exp_dir / "ronda6"):
        if str(d) not in sys.path:
            sys.path.append(str(d))
    prueba8 = pytest.importorskip("prueba8")
    prueba6 = pytest.importorskip("prueba6")

    # E1 (CurvaRiesgoEdad) vs prueba8.E1SplineRiesgoEdadJoven
    rng = np.random.default_rng(77)
    n = 6000
    edad = rng.integers(18, 95, n).astype(np.float64)
    z = -2.4 + 0.02 * (edad - 50) + rng.normal(0, 1.0, n)
    p = 1.0 / (1.0 + np.exp(-z))
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(z + 0.5 * (edad <= 29) + 0.3 * ((edad >= 30) & (edad <= 39)))))).astype(np.float64)
    bloques = np.arange(n) % 5

    oof_v11 = calibracion.fuera_de_muestra(p, y, bloques, calibracion.CurvaRiesgoEdad, edad=edad)
    oof_exp, _ = prueba8.fuera_de_muestra_edad(p, y, edad, bloques, prueba8.E1SplineRiesgoEdadJoven)
    assert np.max(np.abs(oof_v11 - oof_exp)) == 0.0

    # R2 (CurvaMedia) vs prueba6.R2CurvaPoisson
    mu = np.exp(1.2 + 0.01 * (edad - 50) + rng.normal(0, 0.3, n))
    y_est = rng.poisson(np.clip(mu * 0.92, 0.2, 53.0)).clip(1, 53).astype(np.float64)
    oof_est_v11 = calibracion.fuera_de_muestra(mu, y_est, bloques, calibracion.CurvaMedia)
    oof_est_exp = calibracion.fuera_de_muestra(mu, y_est, bloques, prueba6.R2CurvaPoisson)
    assert np.max(np.abs(oof_est_v11 - oof_est_exp)) == 0.0
