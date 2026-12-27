"""Fase 2 v1.0 (enfoque revisado): cohorte nueva, enlaces, reingresos, índice de codificación, protección y cortafuegos.

Usa datos sintéticos y tablas hechas a mano. No contiene datos de pacientes reales.
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from eda import fase2_v1 as v1
from eda import privacidad
from eda.contexto import Contexto
from sintetico import HOSP_PEDIATRICO, HOSPITALES, crear_fuente_sintetica

PARES = pl.DataFrame({
    "hospital": HOSPITALES,
    "grupo": ["General de alta complejidad"] * 3 + ["General de mediana complejidad"] * 3 + ["Pediátrico"],
    "primer_anio_grd": [2019] * 6 + [2023],
}).with_columns(pl.col("primer_anio_grd").cast(pl.Int32))
ANIOS_RES = [2019, 2020, 2021, 2022, 2023]


@pytest.fixture(scope="module")
def corrida(tmp_path_factory):
    raiz = tmp_path_factory.mktemp("fase2_v1")
    fuente = crear_fuente_sintetica(raiz / "datos", n=3000, semilla=41)
    ctx = Contexto.crear("extracto", fuente=fuente, dir_salida_base=raiz / "salidas")
    original = v1.VOLUMEN_MINIMO
    v1.VOLUMEN_MINIMO = 100  # los hospitales sintéticos tienen unos 300 egresos por año
    try:
        out = v1.ejecutar(ctx, pares=PARES)
    finally:
        v1.VOLUMEN_MINIMO = original
    ctx.escribir_registros()
    return ctx, out


def _tabla(ctx, nombre):
    return pl.read_csv(ctx.dir_tablas / nombre, infer_schema_length=None)


# ------------------------------------------------------------------------------------------------------------------------- corrida
def test_escribe_todas_las_tablas(corrida):
    ctx, _ = corrida
    for t in ("v1_cascada", "v1_mortalidad_anio", "v1_variante_traslados", "v1_enlace_destino", "v1_reingreso", "v1_codigos_desenlace", "v1_u07",
              "v1_hospital_indicador", "v1_distribucion", "v1_estabilidad", "v1_codificacion", "v1_ensayo_lectura", "v1_persistencia", "v1_volumen"):
        assert (ctx.dir_tablas / f"{t}.csv").is_file(), t


def test_ninguna_salida_publica_celdas_de_1_a_9_ni_fechas(corrida):
    ctx, _ = corrida
    esc = privacidad.escanear_salidas(ctx.dir_salida, ctx.indice_tablas(), ctx.celda_minima)
    assert privacidad.total_violaciones(esc) == 0, esc.filter(pl.col("n_violaciones") > 0)


def test_el_desenlace_de_2024_no_se_lee(corrida):
    ctx, _ = corrida
    reg = ctx.cortafuegos.registro()
    a2024 = reg.filter(pl.col("anio") == 2024)
    assert a2024.height > 0 and set(a2024["proposito"].to_list()) == {"estructura"}
    assert (reg["decision"] != "BLOQUEADO").all() and set(reg["tarea"].to_list()) == {v1.TAREA}


def test_la_cascada_cuadra_paso_a_paso(corrida):
    ctx, _ = corrida
    t = _tabla(ctx, "v1_cascada.csv")
    for p in t["periodo"].unique().to_list():
        n = {r["paso"]: r["n"] for r in t.filter(pl.col("periodo") == p).iter_rows(named=True)}
        if any(v is None for v in n.values()):
            continue
        for desde, pasos, hasta in v1.GRUPOS_CASCADA:
            assert n[desde] - sum(n[x] for x in pasos) == n[hasta], (p, desde, hasta)


def test_la_mortalidad_de_d_cuadra_con_la_cascada(corrida):
    ctx, _ = corrida
    m = _tabla(ctx, "v1_mortalidad_anio.csv")
    t = _tabla(ctx, "v1_cascada.csv")
    for r in m.iter_rows(named=True):
        d = t.filter((pl.col("periodo") == str(r["anio"])) & (pl.col("paso") == "D"))["n"][0]
        e7 = t.filter((pl.col("periodo") == str(r["anio"])) & (pl.col("paso") == "EX07"))["n"][0]
        assert r["n_d"] == d and r["n_fallecidos"] == e7


def test_la_tabla_por_hospital_no_tiene_una_sola_celda_oculta_por_grupo(corrida):
    ctx, _ = corrida
    h = _tabla(ctx, "v1_hospital_indicador.csv")
    g = h.group_by("anio", "indicador").agg(pl.col("numerador").is_null().sum().alias("ocultas"), pl.len().alias("n"))
    assert g.filter((pl.col("ocultas") == 1) & (pl.col("n") > 1)).is_empty()


def test_el_ensayo_cuenta_hospitales_de_los_dos_esquemas(corrida):
    ctx, _ = corrida
    e = _tabla(ctx, "v1_ensayo_lectura.csv")
    assert set(e["esquema"].unique().to_list()) == {"v1.0 (todos los generales)", "v1.1 (por nivel de complejidad)"}
    assert (e["hospitales_marcados"] <= e["hospitales_en_zona"]).all()
    assert (e["de_mediana_sobre_umbral"] <= e["hospitales_sobre_umbral"]).all()


# ------------------------------------------------------------------------------------------------------------------- reglas a mano
def _base(**cols):
    n = len(next(iter(cols.values())))
    defecto = {"ex01": [False] * n, "mdc": ["04"] * n, "edad": [60] * n, "actividad": ["HOSPITALIZACIÓN"] * n, "cat3": ["J18"] * n, "dx4": ["J189"] * n,
               "codigo_alta": ["DOMICILIO"] * n, "rol": ["NO_EVENTO"] * n, "estancia": [5] * n, "q15_sobrante": [False] * n}
    return pl.DataFrame(defecto | cols)


def test_marcar_v1_cuenta_la_hospitalizacion_domiciliaria_como_viva_y_saca_todo_el_mdc_14():
    b = _base(codigo_alta=["HOSP_DOMICILIARIA", "DERIV_HOSP_RED", "DOMICILIO", "DOMICILIO", "FALLECIDO", "DOMICILIO"],
              rol=["CENSURADO", "CENSURADO", "NO_EVENTO", "NO_EVENTO", "EVENTO", "NO_EVENTO"],
              mdc=["04", "04", "14", "04", "04", "04"], cat3=["J18", "J18", "O80", "U07", "I46", "J18"], dx4=["J189", "J189", "O800", "U071", "I469", "J189"],
              q15_sobrante=[False, False, False, False, False, True])
    m = v1.marcar_v1(b, 18, True)
    assert m["vD"].to_list() == [True, False, False, False, True, False]   # HD dentro; saliente fuera; MDC 14 fuera; U07 fuera; Q15 fuera
    assert m["v_ex03"].to_list()[2] and m["v_ex06"].to_list()[1] and m["v_ex10"].to_list()[3] and m["v_ex09"].to_list()[5]
    assert m["vE"].to_list() == [False] * 6  # HD sale de estadía, el fallecido también
    assert m["v_ex07b"].to_list()[0] and m["desenlace"].to_list()[4]


def test_codigos_de_desenlace_distinguen_z51_5_de_z51_1():
    b = _base(cat3=["Z51", "Z51", "R57", "J96", "R99", "I46"], dx4=["Z515", "Z511", "R570", "J960", "R99", "I460"])
    m = v1.marcar_v1(b, 18, False)
    assert m["desenlace"].to_list() == [True, False, True, True, True, True]


def test_complementar_oculta_una_segunda_celda():
    df = pl.DataFrame({"g": ["a"] * 4 + ["b"] * 3, "n": [5, 40, 30, 100, 50, 60, 70], "t": [0.1] * 7})
    out = v1.complementar_por_grupo(df, ["g"], "n", 10, ["t"])
    a = out.filter(pl.col("g") == "a")
    assert a["n"].is_null().sum() == 2 and a["n"].to_list()[2] is None and a["t"].is_null().sum() == 2
    assert out.filter(pl.col("g") == "b")["n"].null_count() == 0


def _ep(filas):
    return pl.DataFrame(filas).with_row_index("idx").with_columns(pl.col("anio").cast(pl.Int32))


def test_enlace_de_salientes_respeta_ventana_regimen_y_hospital():
    d = dt.date
    ep = _ep({
        "anio": [2021, 2021, 2021, 2020, 2021, 2023],
        "id_num": [1, 1, 2, 3, 3, 4],
        "hospital": ["A", "B", "A", "A", "B", "A"],
        "ing": [d(2021, 3, 1), d(2021, 3, 10), d(2021, 5, 1), d(2020, 12, 1), d(2021, 1, 2), d(2023, 12, 20)],
        "alta": [d(2021, 3, 10), d(2021, 3, 20), d(2021, 5, 3), d(2020, 12, 20), d(2021, 1, 9), d(2023, 12, 22)],
        "vC": [True] * 6,
        "deriv": [True, False, True, True, False, True],
        "codigo_alta": ["DERIV_HOSP_RED", "FALLECIDO", "DERIV_HOSP_SERVICIO", "DERIV_HOSP_RED", "DOMICILIO", "DERIV_HOSP_RED"],
        "rol_v1": ["CENSURADO", "EVENTO", "CENSURADO", "CENSURADO", "NO_EVENTO", "CENSURADO"],
    })
    s = v1.enlazar_salientes(ep, ANIOS_RES).sort("idx")
    assert s["enlazado"].to_list() == [True, False, False, False]   # paciente 3 cruza el quiebre 2020-2021: no se enlaza
    assert s["rol_dest"].cast(pl.String).to_list()[0] == "EVENTO"
    assert s["elegible"].to_list() == [True, True, False, False]   # 2020-12-20 + 30 > fin del régimen 2019-2020; 2023-12-22 + 30 > 2023-12-31


def test_reingreso_cuenta_ventana_y_urgencia():
    d = dt.date
    ep = _ep({
        "anio": [2022, 2022, 2022, 2022],
        "id_num": [7, 7, 8, 8],
        "hospital": ["A", "B", "A", "A"],
        "ing": [d(2022, 1, 1), d(2022, 1, 20), d(2022, 2, 1), d(2022, 4, 1)],
        "alta": [d(2022, 1, 5), d(2022, 1, 25), d(2022, 2, 3), d(2022, 4, 3)],
        "vD": [True, True, True, True],
        "rol_v1": ["NO_EVENTO"] * 4,
        "actividad": ["HOSPITALIZACIÓN"] * 4,
        "urgencia": [False, True, False, False],
    })
    r = v1.reingresos(ep, ANIOS_RES).sort("idx")
    assert r["reingreso"].to_list() == [True, False, False, False]
    assert r["reingreso_urgencia"].to_list() == [True, False, False, False]


def test_indice_de_codificacion_vale_uno_con_codificacion_igual_y_sube_con_mas_diagnosticos():
    cc = pl.DataFrame({"anio": [2022] * 4, "hospital": ["A", "A", "B", "B"], "cat3": ["J18"] * 4, "edad": [70] * 4, "sexo": ["MUJER"] * 4,
                       "n_dx": [2, 2, 6, 6]})
    ci = v1.indice_codificacion(cc).sort("hospital")
    assert ci["obs"].to_list() == [4, 12] and ci["esp"].to_list() == [8.0, 8.0]
    igual = v1.indice_codificacion(cc.with_columns(pl.lit(3).alias("n_dx")))
    assert (igual["obs"] / igual["esp"]).to_list() == [1.0, 1.0]


def test_poisson_ic_contiene_el_valor_observado():
    import numpy as np

    lo, hi = v1.poisson_ic(np.array([20, 0]), np.array([20.0, 5.0]))
    assert lo[0] < 1 < hi[0] and lo[1] == 0 and hi[1] > 0
