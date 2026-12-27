import numpy as np
import pandas as pd
import polars as pl
import pytest

from modelado import datos, validacion
from modelado.config import cargar_reglas
from tests.sintetico import escribir_capas, escribir_capas_completas, hacer_df


def test_los_34_predictores_y_los_39_de_fase1_mantienen_orden_y_excluyen_sospechosas():
    r = cargar_reglas()
    assert len(datos.PREDICTORES_FASE1) == 39
    assert len(datos.PREDICTORES) == 34 == r.contrato["n_predictores"]
    assert set(datos.PREDICTORES_FASE1) == set(datos.predictores_del_diccionario())
    assert [c for c in datos.PREDICTORES_FASE1 if c not in r.cohorte["sospechosas"]] == datos.PREDICTORES
    assert not (set(datos.PREDICTORES) & set(datos.SOSPECHOSAS))
    assert "NIVEL_CUIDADO_INGRESO" not in datos.PREDICTORES and "NIVEL_CUIDADO_INGRESO" in datos.columnas_de_sensibilidad()


def test_las_columnas_de_sensibilidad_y_sospechosas_solo_pasan_en_una_variante():
    with pytest.raises(datos.DatoProhibido):
        datos.verificar_lista_blanca([*datos.PREDICTORES, "NIVEL_CUIDADO_INGRESO"])
    with pytest.raises(datos.DatoProhibido):
        datos.verificar_lista_blanca(datos.PREDICTORES_FASE1)
    datos.verificar_lista_blanca([*datos.PREDICTORES, "NIVEL_CUIDADO_INGRESO"], sensibilidad=True)
    datos.verificar_lista_blanca(datos.PREDICTORES_FASE1, sensibilidad=True)
    with pytest.raises(datos.DatoProhibido):
        datos.verificar_lista_blanca([*datos.PREDICTORES, "COD_HOSPITAL"], sensibilidad=True)


def test_lista_blanca_rechaza_hospital_y_desenlace():
    for prohibida in ("COD_HOSPITAL", "ANIO_EGRESO", "MORTALIDAD_BINARIA", "ESTANCIA_DIAS", "N_COMORB_ELIX", "PUNTAJE_VAN_WALRAVEN"):
        with pytest.raises(datos.DatoProhibido):
            datos.verificar_lista_blanca(datos.PREDICTORES + [prohibida])


def test_las_columnas_que_ve_un_modelo_no_incluyen_claves_ni_sospechosas():
    df = hacer_df(200)
    assert list(datos.X(df).columns) == datos.PREDICTORES
    assert not set(datos.PROHIBIDAS) & set(datos.X(df).columns)
    assert not set(datos.SOSPECHOSAS) & set(datos.X(df).columns)


def test_una_matriz_con_2024_se_rechaza(tmp_path):
    df = hacer_df(300, anios=(2019, 2024))
    df["SPLIT"] = np.where(df["ANIO_EGRESO"] == 2024, "prueba", "entrenamiento")
    escribir_capas(tmp_path, df)
    with pytest.raises(datos.DatoProhibido):
        datos.cargar_matriz(tmp_path, "mortalidad")


def test_hd_queda_fuera_de_la_carga_principal_de_mortalidad_y_puede_mantenerse(tmp_path):
    df = hacer_df(400, semilla=11)
    hd = np.zeros(len(df), dtype=bool)
    hd[:50] = True
    escribir_capas(tmp_path, df, "mortalidad", hd=hd)

    sin_hd = datos.cargar_matriz(tmp_path, "mortalidad")
    con_hd = datos.cargar_matriz(tmp_path, "mortalidad", extra=["ES_HOSP_DOMICILIARIA"], incluir_hd=True)
    assert len(sin_hd) == 350 and "ES_HOSP_DOMICILIARIA" not in sin_hd.columns
    assert len(con_hd) == 400 and int(con_hd["ES_HOSP_DOMICILIARIA"].sum()) == 50
    assert set(sin_hd["ID_EPISODIO"]).isdisjoint(set(df.iloc[:50]["ID_EPISODIO"]))


def test_estadia_con_hd_agrega_filas_filtra_estancia_y_une_categorias(tmp_path):
    filas = escribir_capas_completas(tmp_path, n=3000, n_hosp=6, semilla=12)
    base = datos.cargar_matriz(tmp_path, "estadia")
    con_hd = datos.cargar_matriz_estadia_con_hd(tmp_path, extra=["ES_HOSP_DOMICILIARIA"])

    assert len(base) == filas["estadia"]
    assert len(con_hd) > len(base)
    assert not con_hd["ID_EPISODIO"].duplicated().any()
    assert con_hd["ANIO_EGRESO"].max() <= 2023
    assert con_hd["y"].min() >= 1.0 and con_hd["y"].max() <= 53.0
    assert int((con_hd["ES_HOSP_DOMICILIARIA"] == 1).sum()) == len(con_hd) - len(base)
    for c in datos.CATEGORICAS:
        assert isinstance(con_hd[c].dtype, pd.CategoricalDtype)


def test_opcion_b_excluye_hd_y_trata_nulos_como_cero(tmp_path):
    escribir_capas_completas(tmp_path, n=2000, n_hosp=6, semilla=13)
    anios = [2019, 2020, 2021, 2022, 2023]
    sin_hd = datos.cargar_matriz_opcion_b(tmp_path, anios, incluir_hd=False)
    con_hd = datos.cargar_matriz_opcion_b(tmp_path, anios, incluir_hd=True)
    assert len(sin_hd) < len(con_hd)
    # Quitar una fila de desenlace_mortalidad para verificar que nulo = 0 (se conserva)
    dm = pl.read_parquet(tmp_path / "oro" / "desenlace_mortalidad.parquet")
    primera_no_hd = dm.filter(~pl.col("ES_HOSP_DOMICILIARIA"))["ID_EPISODIO"][0]
    dm.filter(pl.col("ID_EPISODIO") != primera_no_hd).write_parquet(tmp_path / "oro" / "desenlace_mortalidad.parquet")
    sin_hd2 = datos.cargar_matriz_opcion_b(tmp_path, anios, incluir_hd=False)
    assert primera_no_hd in set(sin_hd2["ID_EPISODIO"]) and len(sin_hd2) == len(sin_hd)


def test_el_desenlace_incompleto_se_detecta(tmp_path):
    df = hacer_df(100)
    escribir_capas(tmp_path, df)
    pl.DataFrame({"ID_EPISODIO": df["ID_EPISODIO"].tolist()[:50], "MORTALIDAD_BINARIA": df["y"].tolist()[:50]}).write_parquet(
        tmp_path / "oro" / "desenlace_mortalidad.parquet"
    )
    with pytest.raises(ValueError):
        datos.cargar_matriz(tmp_path, "mortalidad")


def test_los_pliegues_siempre_validan_en_un_anio_posterior():
    df = hacer_df(3000)
    r = cargar_reglas()
    for tr, va in validacion.pliegues(df, r):
        assert df.loc[tr, "ANIO_EGRESO"].max() < df.loc[va, "ANIO_EGRESO"].min()
        assert not (tr & va).any()
        assert df.loc[tr | va, "ANIO_EGRESO"].max() <= 2022


def test_un_pliegue_con_fuga_temporal_o_con_2023_se_rechaza():
    with pytest.raises(ValueError):
        validacion.comprobar_pliegue([2019, 2021], 2021, [2019, 2020, 2021, 2022])
    with pytest.raises(ValueError):
        validacion.comprobar_pliegue([2019, 2020, 2021, 2022], 2023, [2019, 2020, 2021, 2022])


def test_mascaras_finales_separan_entrenamiento_y_calibracion():
    df = hacer_df(2000)
    tr, ca = validacion.mascaras_finales(df, cargar_reglas())
    assert df.loc[tr, "ANIO_EGRESO"].max() == 2022 and set(df.loc[ca, "ANIO_EGRESO"]) == {2023}


def test_submuestra_es_determinista():
    a, b = datos.submuestra(1000, 0.3, 5), datos.submuestra(1000, 0.3, 5)
    assert (a == b).all() and 200 < a.sum() < 400 and datos.submuestra(10, 1.0, 1).all()


def test_canario_copia_del_desenlace_no_entra_al_modelo():
    """Una columna igual al desenlace con nombre inocente no pasa la lista blanca ni llega al modelo."""
    from modelado.candidatos import entrenar

    with pytest.raises(datos.DatoProhibido):
        datos.verificar_lista_blanca(datos.PREDICTORES + ["MARCA_ADMINISTRATIVA"])
    df = hacer_df(3000, semilla=4)
    df["MARCA_ADMINISTRATIVA"] = df["y"]
    params = {"learning_rate": 0.1, "num_leaves": 15, "min_child_samples": 20, "colsample": 1.0, "subsample": 1.0, "reg_alpha": 0.0, "reg_lambda": 0.0}
    m = entrenar("lightgbm", "mortalidad", df, params, 0, 1, n_arboles=30)
    limpio = entrenar("lightgbm", "mortalidad", df.drop(columns="MARCA_ADMINISTRATIVA"), params, 0, 1, n_arboles=30)
    assert "MARCA_ADMINISTRATIVA" not in m.objeto.booster_.feature_name()
    assert np.max(np.abs(m.predecir(df) - limpio.predecir(df))) == 0


def test_los_bloques_de_2023_toleran_fechas_faltantes():
    from modelado import calibracion

    f = np.array(["2023-01-05", None, "2023-03-01", "2023-02-01", "2023-12-01"], dtype="datetime64[D]")
    b = calibracion.bloques_temporales(f, 5)
    assert sorted(b.tolist()) == [0, 1, 2, 3, 4] and b[1] == 4
