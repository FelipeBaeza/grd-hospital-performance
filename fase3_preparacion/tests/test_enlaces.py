"""Enlaces de la Fase 3 v1.0 (opción B de D14, salientes, entrantes y reingreso), con las definiciones de la Fase 2 v1.0."""
import datetime as dt

import polars as pl

from prep import enlaces
from prep.config import cargar_umbrales

D = dt.date
ANIOS = [2019, 2020, 2021, 2022, 2023]


def ep(filas):
    """filas: dict con pac, hosp, ing, alta, rol y marcas opcionales."""
    u = cargar_umbrales()
    reg = []
    out = []
    for i, f in enumerate(filas):
        anio = f["alta"].year if f.get("alta") else f["ing"].year
        out.append({"idx": i, "ID_EPISODIO": f"{anio}-{i}", "anio": anio, "fila": i, "reg": enlaces.regimen_de(anio, u),
                    "C": f.get("C", True), "D": f.get("D", f.get("rol") in ("EVENTO", "NO_EVENTO") and f.get("C", True)),
                    "DUP_Q15": f.get("dup", False), "U07_PRINCIPAL": f.get("u07", False), "ROL": f.get("rol", "NO_EVENTO"),
                    "deriv": f.get("deriv", False), "entrante": f.get("entrante", False), "hosp": f.get("hospitalizacion", True),
                    "urgencia": f.get("urgencia", False), "ID_PACIENTE_NUM": f["pac"], "FECHA_INGRESO": f["ing"], "FECHAALTA": f.get("alta"),
                    "COD_HOSPITAL": f["hosp"]})
    return pl.DataFrame(out, schema_overrides={"idx": pl.UInt32, "fila": pl.UInt32, "reg": pl.Int32, "anio": pl.Int32, "ID_PACIENTE_NUM": pl.Int64})


def calc(filas):
    return enlaces.calcular(ep(filas), cargar_umbrales(), ANIOS)


def test_saliente_toma_el_desenlace_del_hospital_que_recibe_y_el_entrante_sale_de_b():
    e = calc([
        {"pac": 1, "hosp": "H1", "ing": D(2021, 3, 1), "alta": D(2021, 3, 10), "rol": "CENSURADO", "deriv": True},
        {"pac": 1, "hosp": "H2", "ing": D(2021, 3, 10), "alta": D(2021, 3, 20), "rol": "EVENTO", "entrante": True},
    ])
    assert e["SALIENTE_ENLAZADO"].to_list() == [True, False] and e["ROL_DESTINO"].to_list()[0] == "EVENTO"
    assert e["ENTRANTE_ENLAZADO"].to_list() == [False, True]
    assert e["D"].to_list() == [False, True] and e["D_OPCION_B"].to_list() == [True, False]
    assert e["EVENTO_OPCION_B"].to_list()[0] is True


def test_no_se_enlaza_entre_regimenes_en_el_mismo_hospital_ni_fuera_de_la_ventana():
    e = calc([
        {"pac": 2, "hosp": "H1", "ing": D(2020, 12, 1), "alta": D(2020, 12, 20), "rol": "CENSURADO", "deriv": True},
        {"pac": 2, "hosp": "H2", "ing": D(2021, 1, 5), "alta": D(2021, 1, 9), "rol": "NO_EVENTO", "entrante": True},
        {"pac": 3, "hosp": "H1", "ing": D(2021, 4, 20), "alta": D(2021, 5, 1), "rol": "CENSURADO", "deriv": True},
        {"pac": 3, "hosp": "H1", "ing": D(2021, 5, 3), "alta": D(2021, 5, 9), "rol": "NO_EVENTO"},
        {"pac": 3, "hosp": "H3", "ing": D(2021, 6, 15), "alta": D(2021, 6, 19), "rol": "NO_EVENTO"},
    ])
    assert not any(e["SALIENTE_ENLAZADO"].to_list()) and not any(e["ENTRANTE_ENLAZADO"].to_list())
    assert e["D_OPCION_B"].to_list() == e["D"].to_list()


def test_empate_de_destinos_gana_el_de_menor_fila():
    e = calc([
        {"pac": 4, "hosp": "H1", "ing": D(2022, 1, 1), "alta": D(2022, 1, 5), "rol": "CENSURADO", "deriv": True},
        {"pac": 4, "hosp": "H2", "ing": D(2022, 1, 7), "alta": D(2022, 1, 9), "rol": "NO_EVENTO"},
        {"pac": 4, "hosp": "H3", "ing": D(2022, 1, 7), "alta": D(2022, 1, 8), "rol": "EVENTO"},
    ])
    assert e["ROL_DESTINO"].to_list()[0] == "NO_EVENTO" and e["EVENTO_OPCION_B"].to_list()[0] is False


def test_saliente_repetido_o_con_u07_no_entra_a_la_opcion_b():
    e = calc([
        {"pac": 6, "hosp": "H1", "ing": D(2022, 3, 1), "alta": D(2022, 3, 5), "rol": "CENSURADO", "deriv": True, "dup": True},
        {"pac": 7, "hosp": "H1", "ing": D(2022, 3, 1), "alta": D(2022, 3, 5), "rol": "CENSURADO", "deriv": True, "u07": True},
        {"pac": 6, "hosp": "H2", "ing": D(2022, 3, 6), "alta": D(2022, 3, 9), "rol": "NO_EVENTO"},
        {"pac": 7, "hosp": "H2", "ing": D(2022, 3, 6), "alta": D(2022, 3, 9), "rol": "NO_EVENTO"},
    ])
    assert e["SALIENTE_ENLAZADO"].to_list()[:2] == [True, True] and e["D_OPCION_B"].to_list()[:2] == [False, False]


def test_reingreso_de_urgencia_desde_el_dia_siguiente_y_elegibilidad():
    e = calc([
        {"pac": 5, "hosp": "H1", "ing": D(2022, 1, 20), "alta": D(2022, 2, 1), "rol": "NO_EVENTO"},
        {"pac": 5, "hosp": "H2", "ing": D(2022, 2, 20), "alta": D(2022, 2, 25), "rol": "NO_EVENTO", "urgencia": True},
        {"pac": 8, "hosp": "H1", "ing": D(2023, 12, 1), "alta": D(2023, 12, 15), "rol": "NO_EVENTO"},
        {"pac": 9, "hosp": "H1", "ing": D(2022, 5, 1), "alta": D(2022, 5, 3), "rol": "NO_EVENTO"},
        {"pac": 9, "hosp": "H1", "ing": D(2022, 5, 3), "alta": D(2022, 5, 4), "rol": "NO_EVENTO", "urgencia": True},   # mismo día: no cuenta
    ])
    assert e["REINGRESO_URGENCIA_30"].to_list() == [True, False, False, False, False]
    assert e["REINGRESO_ELEGIBLE"].to_list() == [True, True, False, True, True]     # el alta de diciembre de 2023 no alcanza 30 días


def test_tabla_de_la_variante_cuadra():
    e = calc([
        {"pac": 1, "hosp": "H1", "ing": D(2021, 3, 1), "alta": D(2021, 3, 10), "rol": "CENSURADO", "deriv": True},
        {"pac": 1, "hosp": "H2", "ing": D(2021, 3, 10), "alta": D(2021, 3, 20), "rol": "EVENTO", "entrante": True},
        {"pac": 2, "hosp": "H2", "ing": D(2021, 4, 1), "alta": D(2021, 4, 3), "rol": "NO_EVENTO"},
    ])
    t = enlaces.tabla_variante(e, ANIOS).filter(pl.col("periodo") == "2019-2023").row(0, named=True)
    assert (t["n_d_opcion_a"], t["entrantes_enlazados"], t["salientes_enlazados_con_desenlace"], t["n_d_opcion_b"]) == (2, 1, 1, 2)
    assert t["n_d_opcion_b"] == t["n_d_opcion_a"] - t["entrantes_enlazados"] + t["salientes_enlazados_con_desenlace"]
    assert (t["fallecidos_opcion_a"], t["fallecidos_opcion_b"]) == (1, 1)
