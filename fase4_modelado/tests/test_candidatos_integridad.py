import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from modelado import candidatos, congelar, integridad, pares, privacidad, verificacion
from modelado.candidatos import entrenar
from modelado.config import RAIZ_PROYECTO, cargar_reglas, sha256_archivo
from modelado.datos import CONDICIONALES, ELIX, PREDICTORES, PREDICTORES_FASE1
from tests.sintetico import hacer_df

PARAMS_LGBM = {"learning_rate": 0.1, "subsample": 0.8, "colsample": 0.8, "reg_alpha": 0.0, "reg_lambda": 0.0, "num_leaves": 15, "min_child_samples": 20}


def partir(df):
    return df[df["ANIO_EGRESO"] <= 2022], df[df["ANIO_EGRESO"] == 2023]


def test_mortalidad_los_candidatos_dan_probabilidades():
    r = cargar_reglas()
    tr, ca = partir(hacer_df(6000))
    casos = [
        ("constante", {}),
        ("logistica_simple", {"C": 1.0}),
        ("logistica_ampliada", {"C": 1.0, "combinaciones": r.combinaciones["mortalidad"], "frecuencia_minima": 10}),
        ("lightgbm", PARAMS_LGBM),
    ]
    for tipo, params in casos:
        m = entrenar(tipo, "mortalidad", tr, params, 1, 2, n_arboles=30)
        p = m.predecir(ca)
        assert p.shape == (len(ca),) and (p >= 0).all() and (p <= 1).all(), tipo
        if tipo in candidatos.TIPOS_LINEALES:
            assert m.extra["convergio"] is True and m.extra["n_iter"] >= 1


def test_estadia_los_candidatos_dan_promedios_positivos():
    r = cargar_reglas()
    tr, ca = partir(hacer_df(6000, tarea="estadia"))
    casos = [
        ("poisson_simple", {"alpha": 1e-4}),
        ("poisson_ampliada", {"alpha": 1e-4, "combinaciones": r.combinaciones["estadia"], "frecuencia_minima": 10}),
        ("lightgbm", {**PARAMS_LGBM, "objetivo": "tweedie", "potencia": 1.5}),
        ("lightgbm", {**PARAMS_LGBM, "objetivo": "poisson", "potencia": None}),
    ]
    for tipo, params in casos:
        m = entrenar(tipo, "estadia", tr, params, 1, 2, n_arboles=30)
        p = m.predecir(ca)
        assert p.shape == (len(ca),) and (p > 0).all() and np.isfinite(p).all(), (tipo, params)
        if tipo in candidatos.TIPOS_LINEALES:
            assert m.extra["convergio"] is True and m.extra["n_iter"] >= 1


def test_codificadores_portados_tienen_igualdad_numerica_exacta_con_exploratorio():
    exp_dir = RAIZ_PROYECTO / "fase4_exploratorio" / "logistica_mejorada"
    if not (exp_dir / "ronda7" / "base3.py").exists() or not (exp_dir / "ronda6" / "prueba6.py").exists():
        pytest.skip("fase4_exploratorio no disponible")
    for d in (exp_dir / "ronda7", exp_dir / "ronda6"):
        if str(d) not in sys.path:
            sys.path.append(str(d))
    base3 = pytest.importorskip("base3")
    prueba6 = pytest.importorskip("prueba6")

    r = cargar_reglas()
    df_m = hacer_df(5000, semilla=91, tarea="mortalidad")
    df_m["NCOM"] = np.clip(df_m[ELIX].to_numpy(dtype=np.int16).sum(axis=1), 0, 4).astype(np.int8)
    tr_m, ca_m = partir(df_m)
    colsm = [*PREDICTORES, "NCOM"]
    pares_m = [tuple(p) for p in r.combinaciones["mortalidad"]]

    # 1. logistica_simple == base3 L2s (matriz CSR y predicciones)
    cod_exp_l2 = base3.CodificadorLogisticaS1(PREDICTORES, spec="L2s")
    cod_v11_l2 = candidatos.CodificadorLineal(PREDICTORES, incluir_base_ampliada=True, pares_extra=None)
    x_exp_tr = cod_exp_l2.fit_transform(tr_m[colsm])
    x_v11_tr = cod_v11_l2.fit_transform(tr_m[PREDICTORES])
    assert x_exp_tr.shape == x_v11_tr.shape and x_v11_tr.dtype == np.float64
    assert (x_exp_tr - x_v11_tr).nnz == 0
    assert (cod_exp_l2.transform(ca_m[colsm]) - cod_v11_l2.transform(ca_m[PREDICTORES])).nnz == 0
    pred_exp_l2, *_ = base3.ajustar_y_predecir_lineal(PREDICTORES, colsm, "L2s", 1.0, tr_m, ca_m, "test L2s")
    pred_v11_l2 = entrenar("logistica_simple", "mortalidad", tr_m, {"C": 1.0}, 1).predecir(ca_m)
    assert np.max(np.abs(pred_exp_l2 - pred_v11_l2)) == 0.0

    # 2. logistica_ampliada == base3 L5s_K10 (matriz CSR y predicciones)
    cod_exp_l5 = base3.CodificadorLogisticaS1(PREDICTORES, spec="L5s", pares_extra=pares_m)
    cod_v11_l5 = candidatos.CodificadorLineal(PREDICTORES, incluir_base_ampliada=True, pares_extra=pares_m, frecuencia_minima=200)
    x_exp_tr5 = cod_exp_l5.fit_transform(tr_m[colsm])
    x_v11_tr5 = cod_v11_l5.fit_transform(tr_m[PREDICTORES])
    assert x_exp_tr5.shape == x_v11_tr5.shape and (x_exp_tr5 - x_v11_tr5).nnz == 0
    assert (cod_exp_l5.transform(ca_m[colsm]) - cod_v11_l5.transform(ca_m[PREDICTORES])).nnz == 0
    pred_exp_l5, *_ = base3.ajustar_y_predecir_lineal(PREDICTORES, colsm, "L5s", 1.0, tr_m, ca_m, "test L5s", pares_extra=pares_m)
    pred_v11_l5 = entrenar(
        "logistica_ampliada", "mortalidad", tr_m, {"C": 1.0, "combinaciones": pares_m, "frecuencia_minima": 200}, 1
    ).predecir(ca_m)
    assert np.max(np.abs(pred_exp_l5 - pred_v11_l5)) == 0.0

    # 3. poisson_simple == prueba6 P0s (matriz CSR y predicciones)
    df_e = hacer_df(5000, semilla=92, tarea="estadia")
    df_e["NCOM"] = np.clip(df_e[ELIX].to_numpy(dtype=np.int16).sum(axis=1), 0, 4).astype(np.int8)
    tr_e, ca_e = partir(df_e)
    pares_e = [tuple(p) for p in r.combinaciones["estadia"]]

    cod_exp_p0 = prueba6.CodificadorEstadia(PREDICTORES, spec="P0s")
    cod_v11_p0 = candidatos.CodificadorLineal(PREDICTORES, incluir_base_ampliada=False)
    assert (cod_exp_p0.fit_transform(tr_e[colsm]) - cod_v11_p0.fit_transform(tr_e[PREDICTORES])).nnz == 0
    assert (cod_exp_p0.transform(ca_e[colsm]) - cod_v11_p0.transform(ca_e[PREDICTORES])).nnz == 0
    pred_exp_p0, *_ = prueba6.ajustar_y_predecir_poisson(PREDICTORES, colsm, "P0s", 1e-4, tr_e, ca_e, "test P0s")
    pred_v11_p0 = entrenar("poisson_simple", "estadia", tr_e, {"alpha": 1e-4}, 1).predecir(ca_e)
    assert np.max(np.abs(pred_exp_p0 - pred_v11_p0)) == 0.0

    # 4. poisson_ampliada == prueba6 P5s_K10 (matriz CSR y predicciones)
    cod_exp_p5 = prueba6.CodificadorEstadia(PREDICTORES, spec="P5s", pares_extra=pares_e)
    cod_v11_p5 = candidatos.CodificadorLineal(PREDICTORES, incluir_base_ampliada=True, pares_extra=pares_e, frecuencia_minima=200)
    assert (cod_exp_p5.fit_transform(tr_e[colsm]) - cod_v11_p5.fit_transform(tr_e[PREDICTORES])).nnz == 0
    assert (cod_exp_p5.transform(ca_e[colsm]) - cod_v11_p5.transform(ca_e[PREDICTORES])).nnz == 0
    pred_exp_p5, *_ = prueba6.ajustar_y_predecir_poisson(PREDICTORES, colsm, "P5s", 1e-4, tr_e, ca_e, "test P5s", pares_extra=pares_e)
    pred_v11_p5 = entrenar(
        "poisson_ampliada", "estadia", tr_e, {"alpha": 1e-4, "combinaciones": pares_e, "frecuencia_minima": 200}, 1
    ).predecir(ca_e)
    assert np.max(np.abs(pred_exp_p5 - pred_v11_p5)) == 0.0


def test_combinaciones_y_terminos_se_omiten_al_quitar_columnas_y_quedan_en_extra():
    r = cargar_reglas()
    tr, ca = partir(hacer_df(4000, semilla=93))
    pares_m = [tuple(p) for p in r.combinaciones["mortalidad"]]

    # Sin comorbilidades: se omiten NCOM, NCOM x TIPO_INGRESO y los 5 pares que usan ELIX_*
    cols_sin_elix = [c for c in PREDICTORES if c not in ELIX]
    m1 = entrenar("logistica_ampliada", "mortalidad", tr, {"C": 1.0, "combinaciones": pares_m, "frecuencia_minima": 10}, 1, cols=cols_sin_elix)
    assert "NCOM" in m1.extra["terminos_omitidos"]
    assert "NCOM x TIPO_INGRESO" in m1.extra["terminos_omitidos"]
    assert len(m1.extra["combinaciones_omitidas"]) == 5
    assert len(m1.extra["combinaciones_usadas"]) == 5
    assert np.isfinite(m1.predecir(ca)).all()

    # Sin condicionales: se omiten términos con TIPO_INGRESO/TIPO_PROCEDENCIA/PROCEDENCIA_AGR, pero EDAD_ANIOS x GRUPO_CLINICO sigue activo
    cols_sin_cond = [c for c in PREDICTORES if c not in CONDICIONALES]
    m2 = entrenar("logistica_ampliada", "mortalidad", tr, {"C": 1.0, "combinaciones": pares_m, "frecuencia_minima": 10}, 1, cols=cols_sin_cond)
    assert "EDAD_ANIOS x TIPO_INGRESO" in m2.extra["terminos_omitidos"]
    assert ["EDAD_ANIOS", "GRUPO_CLINICO"] in m2.extra["combinaciones_usadas"]
    assert ["GRUPO_CLINICO", "TIPO_INGRESO"] in m2.extra["combinaciones_omitidas"]
    assert np.isfinite(m2.predecir(ca)).all()


def test_modelo_guardado_con_joblib_predice_por_si_solo(tmp_path):
    r = cargar_reglas()
    tr, ca = partir(hacer_df(4000, semilla=94))
    for tipo, tarea, params in (
        ("logistica_simple", "mortalidad", {"C": 1.0}),
        ("logistica_ampliada", "mortalidad", {"C": 1.0, "combinaciones": r.combinaciones["mortalidad"], "frecuencia_minima": 10}),
    ):
        m = entrenar(tipo, tarea, tr, params, 1)
        ruta = tmp_path / f"{tipo}.joblib"
        joblib.dump(m, ruta)
        rec = joblib.load(ruta)
        assert np.max(np.abs(m.predecir(ca) - rec.predecir(ca))) == 0.0


def test_error_si_modelo_lineal_no_converge(monkeypatch):
    from sklearn.linear_model import LogisticRegression as _LR

    monkeypatch.setattr(candidatos, "LogisticRegression", lambda **kw: _LR(**{**kw, "max_iter": 1}))
    df = hacer_df(2000, semilla=95)
    with pytest.raises(candidatos.ConvergenciaError):
        entrenar("logistica_simple", "mortalidad", df, {"C": 1.0}, 1)


def test_xgboost_ya_no_es_candidato():
    with pytest.raises(ValueError):
        entrenar("xgboost", "mortalidad", hacer_df(200), PARAMS_LGBM, 1)


def test_un_modelo_bien_entrenado_supera_a_la_prevalencia():
    from modelado.metricas import metricas_mortalidad

    tr, ca = partir(hacer_df(20000))
    m = entrenar("lightgbm", "mortalidad", tr, PARAMS_LGBM, 1, 2, n_arboles=60)
    assert metricas_mortalidad(ca["y"], m.predecir(ca))["auc"] > 0.65


def test_la_deteccion_temprana_devuelve_el_numero_de_arboles():
    df = hacer_df(8000)
    tr, va = df[df["ANIO_EGRESO"] <= 2021], df[df["ANIO_EGRESO"] == 2022]
    m = entrenar("lightgbm", "mortalidad", tr, PARAMS_LGBM, 1, 2, validacion=va, rondas=10, max_arboles=200)
    assert 1 <= m.n_arboles <= 200


def test_el_entrenamiento_es_determinista():
    tr, ca = partir(hacer_df(6000))
    for tipo, params in (("lightgbm", PARAMS_LGBM), ("logistica_simple", {"C": 1.0})):
        a = entrenar(tipo, "mortalidad", tr, params, 7, 2, n_arboles=40).predecir(ca)
        b = entrenar(tipo, "mortalidad", tr, params, 7, 2, n_arboles=40).predecir(ca)
        assert np.max(np.abs(a - b)) == 0, tipo


def test_semillas_distintas_cambian_lightgbm_con_submuestreo():
    tr, ca = partir(hacer_df(6000))
    a = entrenar("lightgbm", "mortalidad", tr, PARAMS_LGBM, 1, 2, n_arboles=40).predecir(ca)
    b = entrenar("lightgbm", "mortalidad", tr, PARAMS_LGBM, 2, 2, n_arboles=40).predecir(ca)
    assert np.max(np.abs(a - b)) > 0


def test_el_preprocesamiento_lineal_aprende_solo_del_entrenamiento():
    df = hacer_df(3000)
    tr = df[df["ANIO_EGRESO"] <= 2022].copy()
    nuevo = df[df["ANIO_EGRESO"] == 2023].copy()
    nuevo["CIE10_3C"] = pd.Categorical(["Z99"] * len(nuevo))
    pre = candidatos.preproceso_lineal(PREDICTORES).fit(tr[PREDICTORES])
    a, b = pre.transform(tr[PREDICTORES]), pre.transform(nuevo[PREDICTORES])
    assert a.shape[1] == b.shape[1]
    nombres = pre.get_feature_names_out()
    cols_cie = [i for i, n in enumerate(nombres) if "CIE10_3C" in n]
    assert b[:, cols_cie].sum() == 0 and not any("Z99" in n for n in nombres)


def test_los_modelos_lineales_aceptan_nivel_de_cuidado_con_faltantes_y_39_predictores():
    r = cargar_reglas()
    df = hacer_df(3000)
    df["NIVEL_CUIDADO_INGRESO"] = df["NIVEL_CUIDADO_INGRESO"].astype(float)
    df.loc[df.index[:200], "NIVEL_CUIDADO_INGRESO"] = np.nan
    cols_s2 = [*PREDICTORES, "NIVEL_CUIDADO_INGRESO"]
    p1 = entrenar("logistica_ampliada", "mortalidad", df, {"C": 1.0, "combinaciones": r.combinaciones["mortalidad"], "frecuencia_minima": 10}, 1, cols=cols_s2).predecir(df)
    p2 = entrenar("logistica_ampliada", "mortalidad", df, {"C": 1.0, "combinaciones": r.combinaciones["mortalidad"], "frecuencia_minima": 10}, 1, cols=PREDICTORES_FASE1).predecir(df)
    assert np.isfinite(p1).all() and np.isfinite(p2).all()


def test_un_modelo_no_ve_hospital_ni_anio():
    m = entrenar("logistica_simple", "mortalidad", hacer_df(3000), {"C": 1.0}, 1)
    usadas = set(m.objeto["pre"].feature_names_in_)
    assert usadas == set(PREDICTORES) and "COD_HOSPITAL" not in usadas and "ANIO_EGRESO" not in usadas


def test_la_identificacion_del_hospital_se_detecta_si_una_condicional_lo_delata():
    r = cargar_reglas()
    r.integridad = {**r.integridad, "muestra_entrenamiento": 3000, "muestra_evaluacion": 1500, "iteraciones": 15}
    r.modelos = {**r.modelos, "n_hilos": 2}
    df = hacer_df(6000)
    df["TIPO_PROCEDENCIA"] = pd.Categorical(df["COD_HOSPITAL"].map({"101": "A", "102": "B", "103": "C", "104": "D"}))
    t = integridad.prueba_identificacion_hospital(df, r).set_index("modelo_auxiliar")
    assert t.loc["34 predictores", "ganancia_bits"] > 1.5
    assert abs(t.loc["sin condicionales", "ganancia_bits"]) < 0.2
    assert t.loc["sin condicionales", "predictores_usados"] == 34 - len(CONDICIONALES) and t.loc["solo edad y sexo", "ganancia_bits"] == 0


def test_coherencia_no_publica_celdas_pequenas():
    df = hacer_df(2000)
    df["EDAD_ANIOS"] = df["EDAD_ANIOS"].clip(upper=89)
    df.loc[df.index[:5], "EDAD_ANIOS"] = 95
    t = integridad.coherencia(df, np.full(len(df), 0.1))
    assert "90+" not in set(t["edad"]["grupo"].astype(str)) and (t["edad"]["n"] >= 10).all()


def test_contribuciones_de_lineales_y_arbol_suman_uno():
    r = cargar_reglas()
    df = hacer_df(6000)
    casos = [
        ("logistica_simple", {"C": 1.0}),
        ("logistica_ampliada", {"C": 1.0, "combinaciones": r.combinaciones["mortalidad"], "frecuencia_minima": 10}),
        ("lightgbm", PARAMS_LGBM),
    ]
    for tipo, params in casos:
        m = entrenar(tipo, "mortalidad", df, params, 1, 2, n_arboles=30)
        t = integridad.contribuciones(m, df, 2000, 1)
        assert abs(t["proporcion"].sum() - 1) < 1e-6 and set(t["variable"]) <= set(PREDICTORES), tipo
        assert t.iloc[0]["variable"] in ("EDAD_ANIOS", "ELIX_01"), tipo


def test_el_manifiesto_guarda_huellas_y_factores_pares_verificables(tmp_path):
    r = cargar_reglas()
    df = hacer_df(3000)
    m = entrenar("logistica_simple", "mortalidad", df, {"C": 1.0}, 1, 2)
    from modelado.calibracion import CurvaRiesgoEdad

    edad = df["EDAD_ANIOS"].to_numpy(float)
    rec = CurvaRiesgoEdad().fit(m.predecir(df), df["y"].to_numpy(), edad=edad)
    arch = congelar.guardar_modelo(m, rec, tmp_path / "mortalidad")
    fp = pares.escribir_factores_pares(tmp_path / "factores_pares.json", {"mortalidad": {"modelo": "logistica_simple", "factores": {}}}, r)
    man = congelar.escribir_manifiesto(tmp_path, r, {"mortalidad": arch, "pares": {"factores_pares": fp}}, {})
    d = json.loads(man.read_text())
    assert "xgboost" not in d["versiones"] and "optuna" not in d["versiones"] and d["version_fase"] == "1.1"
    for grupo in d["archivos"].values():
        for x in grupo.values():
            assert sha256_archivo(tmp_path / x["ruta"]) == x["sha256"]
    assert np.max(np.abs(joblib.load(arch["modelo_completo"]).predecir(df) - m.predecir(df))) == 0


def test_el_codigo_de_la_fase_4_no_llama_al_cortafuegos_de_2024():
    assert verificacion.codigo_que_toca_2024() == []


def test_el_detector_de_codigo_que_toca_2024_funciona(tmp_path):
    (tmp_path / "modelado").mkdir()
    (tmp_path / "modelado" / "malo.py").write_text("from prep.sellado import leer_desenlace\n", encoding="utf8")
    (tmp_path / "modelado" / "bueno.py").write_text("x = 1\n", encoding="utf8")
    assert verificacion.codigo_que_toca_2024(tmp_path) == ["malo.py"]


def test_la_privacidad_de_las_salidas_se_escanea(tmp_path):
    (tmp_path / "a.csv").write_text("n,x\n5,1\n500,2\n", encoding="utf8")
    (tmp_path / "b.md").write_text("12.345.678-9 y 2023-04-05", encoding="utf8")
    h = {x["archivo"]: x for x in privacidad.escanear_carpeta(tmp_path)}
    assert h["a.csv"]["celdas_pequenas"] == 1 and h["b.md"]["rut"] == 1 and h["b.md"]["fechas"] == 1


def test_privacidad_detecta_floats_enteros_observado_y_fuga_derivada(tmp_path):
    (tmp_path / "deciles.csv").write_text(
        "decil,n,observado,esperado,razon_oe\n1,55282,2.0,1.5,1.333\n2,55282,4.0,7.2,0.555\n3,55282,9.0,18.9,0.476\n4,55281,21.0,48.3,0.435\n",
        encoding="utf8",
    )
    (tmp_path / "otras.csv").write_text("muertes,fallecidos,egresos\n0.0,3.0,500\n10.0,0,7.0\n", encoding="utf8")
    (tmp_path / "derivada.csv").write_text("decil,n,observado,esperado,razon_oe\n1,55282,,1.5,1.333\n", encoding="utf8")
    (tmp_path / "sub.csv").write_text("egresos,observadas,esperadas,oe\n100,4,5.0,0.8\n", encoding="utf8")
    h = {x["archivo"]: x for x in privacidad.escanear_carpeta(tmp_path)}
    assert h["deciles.csv"]["celdas_pequenas"] == 3
    assert h["otras.csv"]["celdas_pequenas"] == 2
    assert h["derivada.csv"]["celdas_pequenas"] == 1
    assert h["sub.csv"]["celdas_pequenas"] == 1


def test_suprimir_tabla_conteos_primaria_complementaria_y_dependientes(tmp_path):
    d1 = pd.DataFrame({"decil": [1, 2, 3, 4], "n": [50000] * 4, "observado": [2.0, 4.0, 9.0, 21.0], "esperado": [1.5, 7.2, 18.9, 48.3], "razon_oe": [1.3, 0.5, 0.4, 0.4]})
    p1, s1 = privacidad.suprimir_tabla_conteos(d1)
    assert s1 == {"primarias": 3, "complementarias": 0}
    assert p1["observado"].isna().tolist() == [True, True, True, False]
    assert p1["razon_oe"].isna().tolist() == [True, True, True, False]
    p1.to_csv(tmp_path / "d1.csv", index=False)

    d2 = pd.DataFrame({"decil": [1, 2, 3], "n": [50000] * 3, "observado": [5.0, 21.0, 100.0], "esperado": [4.0, 20.0, 95.0], "razon_oe": [1.25, 1.05, 1.05]})
    p2, s2 = privacidad.suprimir_tabla_conteos(d2)
    assert s2 == {"primarias": 1, "complementarias": 1}
    assert p2["observado"].isna().tolist() == [True, True, False]
    assert p2["razon_oe"].isna().tolist() == [True, True, False]
    p2.to_csv(tmp_path / "d2.csv", index=False)

    d3 = pd.DataFrame({"decil": [1, 2, 3, 4], "n": [50000] * 4, "observado": [2.0, 4.0, 15.0, 80.0], "esperado": [2.0, 5.0, 14.0, 79.0], "razon_oe": [1.0, 0.8, 1.07, 1.01]})
    p3, s3 = privacidad.suprimir_tabla_conteos(d3)
    assert s3 == {"primarias": 2, "complementarias": 1}
    assert p3["observado"].isna().tolist() == [True, True, True, False]
    p3.to_csv(tmp_path / "d3.csv", index=False)

    assert privacidad.escanear_carpeta(tmp_path) == []


def test_identificacion_hospital_no_explota_log_loss_con_deriva_y_muchas_clases():
    rng = np.random.default_rng(20261213)
    n_h = 50
    df = hacer_df(15000, semilla=20261213)
    pesos = rng.dirichlet(np.ones(n_h) * 0.5)
    hosp = rng.choice(n_h, size=len(df), p=pesos)
    df["COD_HOSPITAL"] = [f"{100 + k}" for k in hosp]
    es_2023 = (df["ANIO_EGRESO"] == 2023).to_numpy()
    tp = np.empty(len(df), dtype=int)
    for k in range(n_h):
        m_tr = (hosp == k) & (~es_2023)
        m_ca = (hosp == k) & es_2023
        lvls_tr = [(k + 1) % 12, (k + 2) % 12, (k + 3) % 12]
        lvls_ca = [(k + 4) % 12, (k + 5) % 12, (k + 6) % 12] if k % 4 == 0 else lvls_tr
        tp[m_tr] = rng.choice(lvls_tr, int(m_tr.sum()), p=[0.7, 0.25, 0.05])
        tp[m_ca] = rng.choice(lvls_ca, int(m_ca.sum()), p=[0.7, 0.25, 0.05])
    df["TIPO_PROCEDENCIA"] = pd.Categorical([f"P{v}" for v in tp])
    r = cargar_reglas()
    r.integridad = {**r.integridad, "muestra_entrenamiento": 12000, "muestra_evaluacion": 3000, "iteraciones": 60}
    r.modelos = {**r.modelos, "n_hilos": 2}
    t = integridad.prueba_identificacion_hospital(df, r).set_index("modelo_auxiliar")
    assert t.loc["34 predictores", "ganancia_bits"] > 0.5
    assert t.loc["34 predictores", "log_loss_multiclase"] < t.loc["solo edad y sexo", "log_loss_multiclase"]
    assert t.loc["34 predictores", "exactitud_top1"] > t.loc["solo edad y sexo", "exactitud_top1"]


def test_las_salidas_con_codigos_de_hospital_se_detectan(tmp_path):
    (tmp_path / "t").mkdir()
    pd.DataFrame({"h": ["101"], "oe": [1.0]}).to_csv(tmp_path / "t" / "malo.csv", index=False)
    pd.DataFrame({"establecimientos": [12], "oe": [1.0]}).to_csv(tmp_path / "t" / "bueno.csv", index=False)
    assert verificacion.columnas_identificadoras(tmp_path) == ["malo.csv"]
