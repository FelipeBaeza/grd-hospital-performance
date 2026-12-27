"""Pruebas unitarias de ``revisado/cohorte.py`` con datos sintéticos.

Cubre: repetidos Q15, COVID-19 (U07), traslados salientes / desenlace desconocido, hospitalización
domiciliaria (HD), fallecidos, estadía 0 / nula, tope 53 días, alineación Plata-desenlace, unión de
NIVEL_CUIDADO_INGRESO y garantía de no escritura en ``capas_fase3``.
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import polars as pl
import pytest

RAIZ = Path(__file__).resolve().parents[2]
for _sub in ("fase3_preparacion", "fase4_modelado", "fase5_evaluacion"):
    _ruta = str(RAIZ / _sub)
    if _ruta not in sys.path:
        sys.path.insert(0, _ruta)

from modelado import datos  # noqa: E402
from prep import oro as oro_f3  # noqa: E402
from revisado import cohorte  # noqa: E402


def _crear_caso_cohorte(tmp_path: Path, anio: int = 2024) -> tuple[Path, pl.DataFrame]:
    """Construye 10 episodios sintéticos cubriendo cada regla de exclusión e inclusión."""
    capas = tmp_path / "capas"
    (capas / "plata").mkdir(parents=True)
    (capas / "oro").mkdir(parents=True)

    filas = [
        # 0: válido vivo, estadía 5 -> entra en D y E (y_mort=0, y_est=5)
        dict(id="E0", pac="P0", mdc="04", grd="agrupable", edad=50, act="HOSPITALIZACIÓN", dx1="J189",
             rol="NO_EVENTO", rol_est="INCLUIDO", dias=5, etiq="DOMICILIO", niv=0),
        # 1: válido fallecido, estadía 3 -> entra en D (y_mort=1), sale de E (EX07)
        dict(id="E1", pac="P1", mdc="04", grd="agrupable", edad=70, act="HOSPITALIZACIÓN", dx1="I509",
             rol="EVENTO", rol_est="EXCLUIDO", dias=3, etiq="FALLECIDO", niv=1),
        # 2: repetido Q15 exacto de E0 -> sale de D y E (EX09)
        dict(id="E2", pac="P0", mdc="04", grd="agrupable", edad=50, act="HOSPITALIZACIÓN", dx1="J189",
             rol="NO_EVENTO", rol_est="INCLUIDO", dias=5, etiq="DOMICILIO", niv=0),
        # 3: COVID-19 principal (U071) -> sale de D y E (EX10)
        dict(id="E3", pac="P3", mdc="04", grd="agrupable", edad=60, act="HOSPITALIZACIÓN", dx1="U071",
             rol="NO_EVENTO", rol_est="INCLUIDO", dias=7, etiq="DOMICILIO", niv=1),
        # 4: traslado saliente (ROL = EXCLUIDO) -> sale de D y E (EX06)
        dict(id="E4", pac="P4", mdc="04", grd="agrupable", edad=65, act="HOSPITALIZACIÓN", dx1="J189",
             rol="EXCLUIDO", rol_est="EXCLUIDO", dias=4, etiq="DERIVACIÓN OTRO HOSPITAL DEL SERVICIO", niv=0),
        # 5: hospitalización domiciliaria (HD) -> en D de Fase 3, PERO excluida de mortalidad principal y de E (EX07b)
        dict(id="E5", pac="P5", mdc="04", grd="agrupable", edad=55, act="HOSPITALIZACIÓN", dx1="J189",
             rol="NO_EVENTO", rol_est="EXCLUIDO", dias=6, etiq=oro_f3.HD, niv=0),
        # 6: sobreviviente con estadía 0 -> entra en D (y_mort=0), sale de E (EX08)
        dict(id="E6", pac="P6", mdc="04", grd="agrupable", edad=45, act="HOSPITALIZACIÓN", dx1="J189",
             rol="NO_EVENTO", rol_est="INCLUIDO", dias=0, etiq="DOMICILIO", niv=0),
        # 7: sobreviviente con estadía 90 (> 53) -> entra en D (y_mort=0) y E con y_est=53 (tope)
        dict(id="E7", pac="P7", mdc="04", grd="agrupable", edad=72, act="HOSPITALIZACIÓN", dx1="I509",
             rol="NO_EVENTO", rol_est="INCLUIDO", dias=90, etiq="DOMICILIO", niv=1),
        # 8: MDC 14 (embarazo) -> sale antes de C (EX03)
        dict(id="E8", pac="P8", mdc="14", grd="agrupable", edad=30, act="HOSPITALIZACIÓN", dx1="O800",
             rol="NO_EVENTO", rol_est="INCLUIDO", dias=2, etiq="DOMICILIO", niv=0),
        # 9: menor de 18 -> sale antes de C (EX04)
        dict(id="E9", pac="P9", mdc="04", grd="agrupable", edad=15, act="HOSPITALIZACIÓN", dx1="J189",
             rol="NO_EVENTO", rol_est="INCLUIDO", dias=2, etiq="DOMICILIO", niv=0),
    ]

    f_ing = dt.date(anio, 3, 10)
    f_nac = dt.date(1970, 1, 1)
    plata = pl.DataFrame({
        "ID_EPISODIO": [f["id"] for f in filas],
        "MDC": [f["mdc"] for f in filas],
        "GRD_ESTADO": [f["grd"] for f in filas],
        "EDAD_ANIOS": [f["edad"] for f in filas],
        "TIPO_ACTIVIDAD": [f["act"] for f in filas],
        "DIAGNOSTICO1": [f["dx1"] for f in filas],
        "ID_PACIENTE_NUM": [f["pac"] for f in filas],
        "COD_HOSPITAL": ["10100"] * len(filas),
        "FECHA_INGRESO": [f_ing] * len(filas),
        "FECHA_NACIMIENTO": [f_nac] * len(filas),
        "SEXO": ["MUJER"] * len(filas),
    })
    plata.write_parquet(capas / "plata" / f"plata_{anio}.parquet")

    des = pl.DataFrame({
        "ID_EPISODIO": [f["id"] for f in filas],
        "ROL": [f["rol"] for f in filas],
        "ROL_ESTANCIA": [f["rol_est"] for f in filas],
        "ESTANCIA_DIAS": [f["dias"] for f in filas],
        "FECHAALTA": [f_ing + dt.timedelta(days=f["dias"]) for f in filas],
        "ETIQUETA_TIPOALTA": [f["etiq"] for f in filas],
    })

    # oro_predictores contiene la cohorte C (E0..E7)
    c_filas = filas[:8]
    pred_dict = {
        "ID_EPISODIO": [f["id"] for f in c_filas],
        "ANIO_EGRESO": [anio] * len(c_filas),
        "SPLIT": ["prueba"] * len(c_filas),
        "COD_HOSPITAL": ["10100"] * len(c_filas),
        "SEXO": ["MUJER"] * len(c_filas),
        "TIPO_INGRESO": ["URGENCIA"] * len(c_filas),
        "TIPO_PROCEDENCIA": ["A"] * len(c_filas),
        "PROCEDENCIA_AGR": ["URGENCIA"] * len(c_filas),
        "CIE10_3C": ["J18"] * len(c_filas),
        "GRUPO_CLINICO": ["X"] * len(c_filas),
        "EDAD_ANIOS": [f["edad"] for f in c_filas],
        "ES_FIN_SEMANA": [0] * len(c_filas),
    }
    for col_e in datos.ELIX:
        pred_dict[col_e] = [0] * len(c_filas)
    pl.DataFrame(pred_dict).write_parquet(capas / "oro" / f"oro_predictores_{anio}.parquet")

    pl.DataFrame({
        "ID_EPISODIO": [f["id"] for f in c_filas],
        "NIVEL_CUIDADO_INGRESO": [f["niv"] for f in c_filas],
    }).write_parquet(capas / "oro" / f"sensibilidad_{anio}.parquet")

    return capas, des


def test_cohorte_reglas_exclusiones_hd_tope53(tmp_path: Path):
    capas, des = _crear_caso_cohorte(tmp_path, anio=2024)
    archivos_antes = sorted(p.relative_to(capas) for p in capas.rglob("*") if p.is_file())

    res = cohorte.construir_cohorte_anio(capas, 2024, des)
    mort = res["mortalidad"]
    est = res["estadia"]
    casc = res["cascada"]

    # Mortalidad: D sin HD -> E0 (vivo), E1 (fallecido), E6 (estadia 0), E7 (estadia 90)
    # Excluidos: E2 (Q15), E3 (COVID U07), E4 (traslado), E5 (HD), E8 (MDC14), E9 (<18)
    assert mort["ID_EPISODIO"].tolist() == ["E0", "E1", "E6", "E7"]
    assert mort["y"].tolist() == [0, 1, 0, 0]
    assert mort["NIVEL_CUIDADO_INGRESO"].tolist() == [0, 1, 0, 1]

    # Estadía: E -> E0 (5 días) y E7 (recortada a 53 días); fuera E1 (fallecido), E5 (HD), E6 (0 días)
    assert est["ID_EPISODIO"].tolist() == ["E0", "E7"]
    assert est["y"].tolist() == [5.0, 53.0]
    assert est["NIVEL_CUIDADO_INGRESO"].tolist() == [0, 1]

    # Cascada cuadra y cuenta exactamente cada exclusión
    pasos = dict(zip(casc["paso"].to_list(), casc["n"].to_list()))
    assert pasos["TOTAL"] == 10
    assert pasos["EX03"] == 1
    assert pasos["EX04"] == 1
    assert pasos["C"] == 8
    assert pasos["EX06"] == 1
    assert pasos["EX09"] == 1
    assert pasos["EX10"] == 1
    assert pasos["D"] == 5
    assert pasos["EX07"] == 1
    assert pasos["EX07b"] == 1
    assert pasos["EX08"] == 1
    assert pasos["E"] == 2

    # Nunca escribe archivos dentro de capas
    archivos_despues = sorted(p.relative_to(capas) for p in capas.rglob("*") if p.is_file())
    assert archivos_despues == archivos_antes


def test_cohorte_exige_mismas_filas_y_orden(tmp_path: Path):
    capas, des = _crear_caso_cohorte(tmp_path, anio=2024)

    # Orden invertido -> debe fallar
    des_desordenado = des.reverse()
    with pytest.raises(ValueError, match="mismo orden"):
        cohorte.construir_cohorte_anio(capas, 2024, des_desordenado)

    # Distinta cantidad de filas -> debe fallar
    with pytest.raises(ValueError, match="misma cantidad"):
        cohorte.construir_cohorte_anio(capas, 2024, des.head(5))
