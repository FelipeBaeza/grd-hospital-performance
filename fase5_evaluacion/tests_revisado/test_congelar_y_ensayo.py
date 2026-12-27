"""Pruebas de ``congelar_comparadores.py`` y de ``run_fase5_revisado.py --modo ensayo`` con datos sintéticos."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[2]
for _sub in ("fase4_modelado", "fase5_evaluacion"):
    _ruta = str(RAIZ / _sub)
    if _ruta not in sys.path:
        sys.path.insert(0, _ruta)

from modelado import privacidad  # noqa: E402
from revisado import congelar_comparadores as cc  # noqa: E402
from revisado import resultados  # noqa: E402
import run_fase5_revisado as runner  # noqa: E402

from tests_revisado.sintetico_f5 import crear_entorno_sintetico  # noqa: E402


@pytest.fixture(scope="module")
def entorno(tmp_path_factory):
    return crear_entorno_sintetico(tmp_path_factory.mktemp("f5_ensayo"), n_total=9000, n_hosp=10, semilla=19)


def test_congelar_comparadores_no_sobrescribe_y_valida_control(entorno, tmp_path: Path):
    """Si ``comparadores.json`` ya existe no sobrescribe; si la referencia de Fase 4 difiere, falla sin guardar."""
    # 1. No sobrescribe si ya existe comparadores.json
    with pytest.raises(cc.ControlComparadoresError, match="no se sobrescribe"):
        cc.congelar_comparadores(
            entorno["capas"],
            entorno["trabajo4"],
            entorno["congelados"],
            ruta_reglas=entorno["ruta_reglas"],
            avisar=lambda *_: None,
        )

    # 2. Control de comparadores.json válido generado por el entorno
    comp = json.loads((entorno["congelados"] / "comparadores.json").read_text(encoding="utf8"))
    assert comp["lee_2024"] is False
    for tarea in ("mortalidad", "estadia"):
        for var in ("simple", "lightgbm", "S2_con_nivel_cuidado", "S3_sin_condicionales"):
            ctrl = comp["tareas"][tarea][var]["control_2023"]
            assert ctrl["max_dif_oe"] < 1e-6
            assert ctrl["misma_zona3"] is True

    # 3. Si alteramos la tabla de referencia de S2 en una copia de trabajo4, se detiene SIN guardar en destino
    trabajo4_mal = tmp_path / "trabajo4_mal"
    import shutil
    shutil.copytree(entorno["trabajo4"], trabajo4_mal)
    ref_s2 = trabajo4_mal / "hospitales" / "hospital_2023_mortalidad_S2_con_nivel_cuidado.parquet"
    df_ref = pd.read_parquet(ref_s2)
    df_ref["oe"] = df_ref["oe"] + 0.05
    df_ref.to_parquet(ref_s2, index=False)

    dest_vacio = tmp_path / "destino_no_escribir"
    with pytest.raises(cc.ControlComparadoresError, match="control 2023 fallido"):
        cc.congelar_comparadores(
            entorno["capas"],
            trabajo4_mal,
            dest_vacio,
            ruta_reglas=entorno["ruta_reglas"],
            avisar=lambda *_: None,
        )
    assert not dest_vacio.exists()


def test_modo_ensayo_reproduce_fase4_y_pasa_privacidad(entorno, tmp_path: Path):
    """``--modo ensayo`` reproduce la Fase 4 v1.1 (< 1e-6 y misma zona3), usa OOF en sin edad, escribe en
    ``<salidas>/ensayo_2023`` y pasa el escáner de privacidad."""
    trabajo = tmp_path / "trabajo_ensayo"
    salidas = tmp_path / "salidas_ensayo"

    res = runner.ejecutar(
        modo="ensayo",
        capas=entorno["capas"],
        trabajo=trabajo,
        salidas=salidas,
        congelados=entorno["congelados"],
        trabajo4=entorno["trabajo4"],
        modelos4=entorno["modelos4"],
        ruta_reglas=entorno["ruta_reglas"],
        replicas_bootstrap=30,
        avisar=lambda *_: None,
    )

    assert res["modo"] == "ensayo"
    assert res["anio"] == 2023
    for tarea in ("mortalidad", "estadia"):
        assert res["control_cohorte_ensayo"][tarea]["coincide"] is True
        assert res["controles_ensayo_fase4"][tarea]["max_dif_oe"] < 1e-6
        assert res["controles_ensayo_fase4"][tarea]["misma_zona3"] is True

    dir_pub = salidas / "ensayo_2023"
    assert (dir_pub / "resumen_ensayo_2023.json").is_file()
    assert (dir_pub / "tablas" / "criterios_2023.csv").is_file()
    assert (dir_pub / "tablas" / "mortalidad_edad_con_sin_correccion_2023.csv").is_file()
    # En ensayo NO debe crearse tabla de estabilidad 2023 frente a 2024
    assert not (dir_pub / "tablas" / "paso_situacion_2023_2023_mortalidad.csv").exists()
    # Privacidad limpia
    assert privacidad.escanear_carpeta(dir_pub, minimo=10) == []
    resultados.verificar_privacidad_salidas(dir_pub, minimo=10)
