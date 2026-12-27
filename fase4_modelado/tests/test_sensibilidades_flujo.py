"""Sensibilidades y flujo completo de la Fase 4 v1.1 sobre datos sintéticos: contrato -> verificación (G1–G8), pares y figuras."""
import json

import numpy as np
import pandas as pd
import pytest

import generar_figuras
import run_pares
from modelado import eleccion, orquestador, sensibilidades
from modelado.config import cargar_reglas
from modelado.datos import ELIX, PREDICTORES, PREDICTORES_FASE1, cargar_matriz
from tests.sintetico import escribir_capas_completas, lightgbm_rapido, reglas_rapidas


@pytest.fixture(scope="module")
def capas(tmp_path_factory):
    d = tmp_path_factory.mktemp("capas")
    filas = escribir_capas_completas(d)
    return d, filas


def test_estan_las_doce_variantes_registradas_en_v11():
    r = cargar_reglas()
    v = sensibilidades.definir(r)
    assert list(v) == r.sensibilidades["variantes"] and len(v) == 12
    assert not sensibilidades.aplica(v["S6_opcion_b"], "estadia", r) and sensibilidades.aplica(v["S6_opcion_b"], "mortalidad", r)
    assert not set(ELIX) & set(v["sin_comorbilidades"].cols) and len(v["sin_comorbilidades"].cols) == 34 - 26
    assert v["con_sospechosas"].cols == PREDICTORES_FASE1 and len(v["con_sospechosas"].cols) == 39
    assert "NIVEL_CUIDADO_INGRESO" in v["S2_con_nivel_cuidado"].cols and v["S5_sin_pandemia"].anios_entrenamiento == [2019, 2022]


def test_cada_variante_prepara_su_matriz(capas):
    d, _ = capas
    r = cargar_reglas()
    base_m = cargar_matriz(d, "mortalidad")
    base_e = cargar_matriz(d, "estadia")
    v = sensibilidades.definir(r)
    anios = [2019, 2020, 2021, 2022, 2023]

    s4 = sensibilidades.preparar(v["S4_sin_codigos_desenlace"], "mortalidad", d, base_m, anios)
    assert len(s4) < len(base_m) and not s4["ES_CODIGO_DESENLACE"].fillna(0).astype(int).any()

    hd_m = sensibilidades.preparar(v["hospitalizacion_domiciliaria"], "mortalidad", d, base_m, anios)
    assert len(hd_m) > len(base_m) and "ES_HOSP_DOMICILIARIA" in hd_m.columns

    hd_e = sensibilidades.preparar(v["hospitalizacion_domiciliaria"], "estadia", d, base_e, anios)
    assert len(hd_e) > len(base_e) and "ES_HOSP_DOMICILIARIA" in hd_e.columns and hd_e["y"].max() <= 53.0

    s12 = sensibilidades.preparar(v["S12_elixhauser_10"], "mortalidad", d, base_m, anios)
    assert set(PREDICTORES) <= set(s12.columns) and not any(c.startswith("ELIX10_") for c in s12.columns)
    assert (s12["ELIX_01"].to_numpy() <= base_m.set_index("ID_EPISODIO").loc[s12["ID_EPISODIO"], "ELIX_01"].to_numpy()).all()

    s6 = sensibilidades.preparar(v["S6_opcion_b"], "mortalidad", d, base_m, anios)
    assert len(s6) == len(base_m) and (s6["y"].to_numpy() != base_m["y"].to_numpy()).any()

    m5 = sensibilidades.mascara_entrenamiento(v["S5_sin_pandemia"], base_m, r)
    assert set(base_m.loc[m5, "ANIO_EGRESO"]) == {2019, 2022}


def test_el_trabajo_con_otra_huella_de_reglas_se_rechaza_sin_escribir(capas, tmp_path, monkeypatch):
    d, filas = capas
    reglas_a = reglas_rapidas(tmp_path / "ra", filas)
    # Crear segunda copia de reglas con un valor distinto (otra huella)
    reglas_b = tmp_path / "reglas_otra.toml"
    reglas_b.write_text(reglas_a.read_text(encoding="utf8") + "\n# cambio de huella\n", encoding="utf8")

    f3 = tmp_path / "f3"
    f3.mkdir()
    pd.DataFrame({"puerta": [f"P{i}" for i in range(1, 10)], "estado": "PASS"}).to_csv(f3 / "tabla_verificacion.csv", index=False)
    monkeypatch.setattr(orquestador, "TABLAS_FASE3", f3)
    monkeypatch.setattr(orquestador, "REGISTRO_FASE3", f3 / "registro_accesos.csv")
    monkeypatch.delenv("FASE4_MUESTRA", raising=False)

    trabajo, salidas = tmp_path / "trabajo", tmp_path / "salidas"
    assert orquestador.main(["--capas", str(d), "--trabajo", str(trabajo), "--salidas", str(salidas), "--reglas", str(reglas_a), "--etapas", "contrato"]) == 0
    antes_contrato = (trabajo / "contrato.json").read_bytes()
    archivos_antes = sorted(p.relative_to(trabajo) for p in trabajo.rglob("*"))

    with pytest.raises(SystemExit):
        orquestador.main(["--capas", str(d), "--trabajo", str(trabajo), "--salidas", str(salidas), "--reglas", str(reglas_b), "--etapas", "contrato"])

    assert (trabajo / "contrato.json").read_bytes() == antes_contrato
    assert sorted(p.relative_to(trabajo) for p in trabajo.rglob("*")) == archivos_antes


def test_etapa_eleccion_se_detiene_con_mensaje_si_estado_es_consultar(capas, tmp_path, monkeypatch):
    d, filas = capas
    reglas_p = reglas_rapidas(tmp_path, filas)
    f3 = tmp_path / "f3"
    f3.mkdir()
    pd.DataFrame({"puerta": [f"P{i}" for i in range(1, 10)], "estado": "PASS"}).to_csv(f3 / "tabla_verificacion.csv", index=False)
    monkeypatch.setattr(orquestador, "TABLAS_FASE3", f3)
    monkeypatch.setattr(orquestador, "REGISTRO_FASE3", f3 / "registro_accesos.csv")
    monkeypatch.delenv("FASE4_MUESTRA", raising=False)

    trabajo, salidas, modelos = tmp_path / "trabajo", tmp_path / "salidas", tmp_path / "modelos"
    comunes = ["--capas", str(d), "--trabajo", str(trabajo), "--salidas", str(salidas), "--modelos", str(modelos), "--reglas", str(reglas_p), "--tareas", "mortalidad"]
    assert orquestador.main([*comunes, "--etapas", "contrato", "pliegues", "finales"]) == 0

    # Forzar no equivalencia en aplicar_regla para comprobar la detención limpia
    orig_aplicar = eleccion.aplicar_regla

    def _forzar_no_equiv(simple, ampliada, conc, ps, pa, cfg):
        return orig_aplicar(simple, ampliada, {**conc, "kappa": 0.40}, ps, pa, cfg)

    monkeypatch.setattr(eleccion, "aplicar_regla", _forzar_no_equiv)
    with pytest.raises(SystemExit) as exc:
        orquestador.main([*comunes, "--etapas", "eleccion"])
    assert "consultar" in str(exc.value)
    el_j = json.loads((trabajo / "eleccion_mortalidad.json").read_text(encoding="utf8"))
    assert el_j["regla"]["estado"] == "consultar" and el_j["regla"]["ganador"] is None


def test_la_fase_4_v11_completa_pasa_las_ocho_puertas_pares_y_figuras(capas, tmp_path, monkeypatch):
    d, filas = capas
    reglas = reglas_rapidas(tmp_path, filas)
    lgb_cfg = lightgbm_rapido(tmp_path)
    f3 = tmp_path / "fase3_tablas"
    f3.mkdir()
    pd.DataFrame({"puerta": [f"P{i}" for i in range(1, 10)], "estado": "PASS"}).to_csv(f3 / "tabla_verificacion.csv", index=False)
    pd.DataFrame([{"momento_utc": "x", "evento": "lectura_desenlace", "anio": 2024, "detalle": "Fase 5", "concedido": "si"}]).to_csv(
        f3 / "registro_accesos.csv", index=False
    )
    antes = (f3 / "registro_accesos.csv").read_bytes()
    monkeypatch.setattr(orquestador, "TABLAS_FASE3", f3)
    monkeypatch.setattr(orquestador, "REGISTRO_FASE3", f3 / "registro_accesos.csv")
    monkeypatch.setattr(orquestador, "RUTA_LIGHTGBM_V10", lgb_cfg)
    monkeypatch.delenv("FASE4_MUESTRA", raising=False)

    trabajo, salidas, modelos = tmp_path / "trabajo", tmp_path / "salidas", tmp_path / "modelos"
    comunes = ["--capas", str(d), "--trabajo", str(trabajo), "--salidas", str(salidas), "--modelos", str(modelos), "--reglas", str(reglas), "--sin-pytest"]
    etapas = [e for e in orquestador.ETAPAS if e != "verificacion"]
    # Correr por tramos (verifica guardado y reanudación)
    assert orquestador.main([*comunes, "--etapas", *etapas[:4]]) == 0
    assert orquestador.main([*comunes, "--etapas", *etapas[4:]]) == 0
    (trabajo / "pytest_resumen.json").write_text(json.dumps({"pasaron": 1, "fallaron": 0}), encoding="utf8")

    # Correr E-pares sobre el trabajo v1.1 antes de verificar G8
    res_pares = run_pares.ejecutar(trabajo, d, salidas, modelos, reglas)
    assert not res_pares["hallazgos_privacidad"] and not res_pares["columnas_identificadoras"]
    assert (modelos / "factores_pares.json").exists()

    v = orquestador.etapa_verificacion(trabajo, salidas, cargar_reglas(reglas), modelos, con_pytest=False)
    assert (v["estado"] == "PASS").all(), v.to_string()
    assert (f3 / "registro_accesos.csv").read_bytes() == antes
    assert "aperturas previas de 2024 que el registro conserva: 1" in v.set_index("puerta").loc["G2", "detalle"]

    # Verificar tablas v1.1
    t = salidas / "tablas"
    for tarea in ("mortalidad", "estadia"):
        for nombre in (
            "combinaciones",
            "comparacion_pliegues",
            "comparacion_2023",
            "eleccion",
            "calibracion_deciles_2023",
            "oe_nacional_anio",
            "sensibilidades",
            "hospitales_cambian_hd",
            "subgrupos_2023",
            "v3_estabilidad_anual",
        ):
            assert (t / f"{nombre}_{tarea}.csv").exists(), (nombre, tarea)
        comb = pd.read_csv(t / f"combinaciones_{tarea}.csv")
        assert len(comb) == 10 and {"variable_1", "nombre_clinico_1", "variable_2", "nombre_clinico_2"} <= set(comb.columns)

    sm = pd.read_csv(t / "sensibilidades_mortalidad.csv")
    se = pd.read_csv(t / "sensibilidades_estadia.csv")
    assert len(sm) == 12 and len(se) == 11
    assert {"max_dif_oe", "n_dif_005", "n_dif_010", "momento"} <= set(sm.columns)
    assert (sm["momento"] == "despues_ajuste_nacional").all()

    sub_m = pd.read_csv(t / "subgrupos_2023_mortalidad.csv")
    assert set(sub_m["rol"].unique()) == {"principal", "simple", "lightgbm"}
    assert set(sub_m["momento"].unique()) == {"cruda", "antes_ajuste_nacional", "despues_ajuste_nacional"}

    # Figuras (6 PNG, sin copia externa)
    assert generar_figuras.main(["--salidas", str(salidas)]) == 0
    for fig in (
        "comparacion_candidatos_2023.png",
        "calibracion_deciles_2023.png",
        "calibracion_edad_2023.png",
        "sensibilidades_concordancia.png",
        "oe_nacional_anio.png",
        "contribuciones.png",
    ):
        assert (salidas / "figuras" / fig).exists(), fig

    # Verificación falla si alguien toca el registro de accesos
    (f3 / "registro_accesos.csv").write_text("momento_utc,evento,anio,detalle,concedido\n", encoding="utf8")
    v2 = orquestador.etapa_verificacion(trabajo, salidas, cargar_reglas(reglas), modelos, con_pytest=False)
    assert v2.set_index("puerta").loc["G2", "estado"] == "FAIL"


def test_el_contrato_se_detiene_si_la_cohorte_no_coincide(capas, tmp_path, monkeypatch):
    d, filas = capas
    reglas = reglas_rapidas(tmp_path, {**filas, "mortalidad_principal": filas["mortalidad_principal"] + 1})
    f3 = tmp_path / "f3"
    f3.mkdir()
    pd.DataFrame({"puerta": [f"P{i}" for i in range(1, 10)], "estado": "PASS"}).to_csv(f3 / "tabla_verificacion.csv", index=False)
    monkeypatch.setattr(orquestador, "TABLAS_FASE3", f3)
    monkeypatch.setattr(orquestador, "REGISTRO_FASE3", f3 / "registro_accesos.csv")
    monkeypatch.delenv("FASE4_MUESTRA", raising=False)
    with pytest.raises(SystemExit):
        orquestador.main(["--capas", str(d), "--trabajo", str(tmp_path / "w"), "--salidas", str(tmp_path / "s"), "--reglas", str(reglas), "--etapas", "contrato"])


def test_la_carpeta_de_trabajo_no_puede_ir_dentro_de_salidas(tmp_path):
    with pytest.raises(SystemExit):
        orquestador.main(["--capas", str(tmp_path), "--trabajo", str(tmp_path / "s" / "w"), "--salidas", str(tmp_path / "s"), "--etapas", "contrato"])
