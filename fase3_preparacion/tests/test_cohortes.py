"""Cohortes de la Fase 3 v1.0 (Fase 1 v1.1 y Fase 2 v1.0): única cohorte, numeración de la Fase 2 v1.0."""
import polars as pl
import pytest

from prep import cohortes, elixhauser
from prep.config import cargar_umbrales

HD = "HOSPITALIZACIÓN DOMICILIARIA"


def base(**cols):
    n = max(len(v) for v in cols.values())
    d = {"MDC": ["04"] * n, "GRD_ESTADO": ["agrupable"] * n, "EDAD_ANIOS": [60] * n, "TIPO_ACTIVIDAD": ["HOSPITALIZACIÓN"] * n,
         "U07_PRINCIPAL": [False] * n, "ROL": ["NO_EVENTO"] * n, "ROL_ESTANCIA": ["INCLUIDO"] * n, "ESTANCIA_DIAS": [5] * n, "DUP_Q15": [False] * n}
    d.update(cols)
    return pl.DataFrame(d, schema_overrides={"EDAD_ANIOS": pl.Int32, "ESTANCIA_DIAS": pl.Int32})


def marcado(**cols):
    return cohortes.marcar(base(**cols))


def test_exclusiones_de_la_cohorte_dura_con_todo_el_mdc14():
    m = marcado(MDC=["04", "15", "14", "14", "99"], GRD_ESTADO=["agrupable", "agrupable", "agrupable", "agrupable", "mdc_99"])
    assert m["A"].to_list() == [True, False, False, False, False]
    assert m["EX01"].to_list() == [False, False, False, False, True]
    assert m["EX02"].to_list() == [False, True, False, False, False]
    assert m["EX03"].to_list() == [False, False, True, True, False]       # todo el MDC 14, con o sin comorbilidad


def test_solo_adultos_y_edad_desconocida_sale():
    assert marcado(EDAD_ANIOS=[17, 18, None, 40])["B"].to_list() == [False, True, False, True]


def test_solo_hospitalizacion():
    assert marcado(TIPO_ACTIVIDAD=["HOSPITALIZACIÓN", "CONSULTA", "(sin dato)"])["C"].to_list() == [True, False, False]


def test_d_excluye_salientes_sin_desenlace_repetidas_y_u07_principal():
    m = marcado(ROL=["NO_EVENTO", "EVENTO", "CENSURADO", "SIN_DATO", "NO_EVENTO", "EVENTO", "CENSURADO"],
                DUP_Q15=[False, False, False, False, True, False, True], U07_PRINCIPAL=[False, False, False, False, True, True, True])
    assert m["D"].to_list() == [True, True, False, False, False, False, False]
    assert m["EX06"].to_list() == [False, False, True, True, False, False, True]     # sin desenlace conocido: EX06 aunque sea repetida o U07
    assert m["EX09"].to_list() == [False, False, False, False, True, False, False]   # repetida con U07 cuenta una sola vez, en EX09
    assert m["EX10"].to_list() == [False, False, False, False, False, True, False]


def test_hospitalizacion_domiciliaria_es_viva_en_d_y_sale_de_e():
    m = marcado(ROL=["NO_EVENTO", "NO_EVENTO", "EVENTO"], ROL_ESTANCIA=["INCLUIDO", "EXCLUIDO", "EXCLUIDO"])
    assert m["D"].to_list() == [True, True, True]
    assert m["EX07b"].to_list() == [False, True, False] and m["EX07"].to_list() == [False, False, True]
    assert m["E"].to_list() == [True, False, False]


def test_cohorte_de_estadia_solo_sobrevivientes_con_estadia_positiva():
    m = marcado(ROL=["NO_EVENTO", "EVENTO", "NO_EVENTO", "NO_EVENTO"], ESTANCIA_DIAS=[3, 3, 0, None])
    assert m["E"].to_list() == [True, False, False, False]
    assert m["EX08"].to_list() == [False, False, True, True]


def test_la_cascada_cuadra_y_suma_el_total():
    b = base(MDC=["04", "15", "14", "04", "04", "04", "04", "04", "04", "04", "04"],
             EDAD_ANIOS=[60, 60, 60, 10, 60, 60, 60, 60, 60, 60, 60], TIPO_ACTIVIDAD=["HOSPITALIZACIÓN"] * 4 + ["CONSULTA"] + ["HOSPITALIZACIÓN"] * 6,
             ROL=["NO_EVENTO"] * 5 + ["CENSURADO", "EVENTO", "NO_EVENTO", "NO_EVENTO", "NO_EVENTO", "NO_EVENTO"],
             ROL_ESTANCIA=["INCLUIDO"] * 8 + ["EXCLUIDO", "INCLUIDO", "INCLUIDO"], ESTANCIA_DIAS=[5] * 7 + [0, 5, 5, 5],
             DUP_Q15=[False] * 9 + [True, False], U07_PRINCIPAL=[False] * 10 + [True])
    c = cohortes.cascada_anio(cohortes.marcar(b), 2020)
    v = dict(zip(c["paso"], c["n"]))
    assert cohortes.cuadra(c) and v["TOTAL"] == 11 and v["EX02"] == 1 and v["EX03"] == 1 and v["A"] == 9 and v["B"] == 8 and v["C"] == 7
    assert (v["EX06"], v["EX09"], v["EX10"], v["D"]) == (1, 1, 1, 4)
    assert (v["EX07"], v["EX07b"], v["EX08"], v["E"]) == (1, 1, 1, 1)
    assert c["paso"].to_list() == [p for p, *_ in cohortes.PASOS]


def test_sin_desenlace_la_cascada_llega_solo_hasta_C():
    b = base(MDC=["04", "04"]).drop("ROL", "ROL_ESTANCIA", "ESTANCIA_DIAS", "DUP_Q15")
    c = cohortes.cascada_anio(cohortes.marcar(b), 2024)
    assert "D" not in set(c["paso"]) and "E" not in set(c["paso"]) and cohortes.cuadra(c)


def test_con_desenlace_faltan_columnas():
    with pytest.raises(ValueError, match="ROL_ESTANCIA"):
        cohortes.marcar(base(MDC=["04"]).drop("ROL_ESTANCIA"))


def test_la_cascada_publicable_suma_las_repetidas_a_ex06_y_no_deja_celdas_pequenas():
    b = base(ROL=["CENSURADO"] * 20 + ["NO_EVENTO"] * 40, DUP_Q15=[False] * 20 + [True] * 3 + [False] * 37, U07_PRINCIPAL=[False] * 45 + [True] * 15)
    pub = cohortes.cascada_publicable(cohortes.cascada_anio(cohortes.marcar(b), 2021))
    v = dict(zip(pub["paso"], pub["n"]))
    assert "EX09" not in v and v["EX06"] == 23 and v["EX10"] == 15
    assert pub.filter((pl.col("n") > 0) & (pl.col("n") < 10)).height == 0


def test_supresion_complementaria_en_un_tramo():
    b = base(ROL=["NO_EVENTO"] * 60, ESTANCIA_DIAS=[0] * 4 + [5] * 56, ROL_ESTANCIA=["INCLUIDO"] * 40 + ["EXCLUIDO"] * 20)
    pub = cohortes.cascada_publicable(cohortes.cascada_anio(cohortes.marcar(b), 2021))
    v = dict(zip(pub["paso"], pub["n"]))
    assert v["EX08"] is None and v["EX07b"] is None and v["E"] == 36     # EX07 = 0 no sirve de complemento


def test_comparacion_con_la_fase_2_detecta_diferencias(tmp_path):
    c = cohortes.cascada_anio(cohortes.marcar(base(MDC=["04", "04"])), 2020)
    ref = c.select("periodo", "paso", pl.col("n")).with_columns(pl.when(pl.col("paso") == "A").then(pl.col("n") + 1).otherwise(pl.col("n")).alias("n"))
    ruta = tmp_path / "ref.csv"
    ref.write_csv(ruta)
    d = cohortes.comparar_con_referencia(c, ruta)
    assert d.filter(~pl.col("coincide"))["paso"].to_list() == ["A"]


def test_la_configuracion_describe_la_unica_cohorte():
    u = cargar_umbrales()
    cohortes.comprobar_config(u)
    u.cohorte["excluir_u07_principal"] = False
    with pytest.raises(ValueError, match="excluir_u07_principal"):
        cohortes.comprobar_config(u)


def test_u07_principal_solo_mira_el_diagnostico_principal():
    d = pl.DataFrame({"dx": ["U071", "U07", "J189", None, "U109"]})
    assert d.select(cohortes.u07_principal(pl.col("dx")))["dx"].to_list() == [True, True, False, False, False]


def test_comorbilidad_de_obstetricos_usa_solo_diagnosticos_secundarios(tmp_path):
    # un parto (MDC 14) con insuficiencia cardíaca como diagnóstico SECUNDARIO tiene comorbilidad; con ella solo como principal no
    e = elixhauser.cargar()
    from prep import esquema
    dx = pl.DataFrame({c: ["", ""] for c in esquema.DIAG}).with_columns(pl.Series("DIAGNOSTICO2", ["I500", ""]), pl.Series("DIAGNOSTICO1", ["O800", "I500"]))
    flags = elixhauser.calcular_flags(dx, esquema.DIAG_SEC, e)
    assert flags["N_COMORB_ELIX"].to_list() == [1, 0]


# ------------------------------------------------------------------ catálogo DEIS (plan 1.3)
def test_reglas_del_tipo_de_establecimiento():
    import pytest
    import catalogo_deis as cd
    assert cd.tipo("110110", "Instituto Traumatológico Dr. Teodoro Gebauer", "Alta Complejidad")[0] == "instituto monográfico"
    assert cd.tipo("112102", "Hospital de Niños Dr. Luis Calvo Mackenna", "Alta Complejidad")[0] == "pediátrico"
    assert cd.tipo("113130", "Hospital Dr. Exequiel González Cortés", "Alta Complejidad")[0] == "pediátrico"
    assert cd.tipo("116110", "Hospital San José (Parral)", "Mediana Complejidad")[0] == "general de mediana complejidad"
    with pytest.raises(ValueError):
        cd.tipo("999999", "Hospital X", "No Aplica")


def test_el_catalogo_publicado_sale_de_la_fuente_deis():
    import pandas as pd
    import catalogo_deis as cd
    nuevo = cd.construir()
    guardado = pd.read_csv(cd.DESTINO, dtype={"cod_hospital": str})
    pd.testing.assert_frame_equal(nuevo.reset_index(drop=True), guardado, check_dtype=False)
    assert len(guardado) == 72 and set(guardado.loc[guardado["tipo"] == "instituto monográfico", "cod_hospital"]) == {"110110", "112103", "112104"}
