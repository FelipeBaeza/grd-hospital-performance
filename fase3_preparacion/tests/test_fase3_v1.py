"""Fase 3 v1.0 (enfoque revisado): única versión, roles de la Fase 1, Plata alineada con la Fase 2 v1.0 y corrida completa con datos sintéticos."""
import datetime as dt
import json

import polars as pl
import pyarrow.parquet as pq
import pytest

from prep import bronce, oro, orquestador, plata, verificacion
from prep.config import DIR_CONFIG, RAIZ, RAIZ_PROYECTO, RUTA_ROLES, cargar_umbrales
from tests.sintetico import escribir, fila

HD = "HOSPITALIZACIÓN DOMICILIARIA"
ROLES_FASE1 = RAIZ_PROYECTO / "docs" / "fase1_comprension_dominio" / "tipoalta_roles_v1.0.csv"


# ------------------------------------------------------------------ registro de versión única
def test_la_fase_3_declara_una_sola_version_vigente():
    u = cargar_umbrales()
    assert u.datos["version"] == "3.1" and u.datos["version_fase"].startswith("1.0")
    assert "única" in (RAIZ / "VERSIONES.md").read_text(encoding="utf8").lower()
    assert not (RAIZ / "run_cohortes_revision.py").exists()                      # la variante de la v7 queda en el historial
    assert not (RAIZ / "tests" / "test_cohortes_revision.py").exists()
    for clave in ("tipoalta_vivos", "excluir_entrantes_enlazados", "excluir_tipoalta_e"):   # opciones de la v7: ya no existen
        assert clave not in u.cohorte


@pytest.mark.skipif(not ROLES_FASE1.exists(), reason="la carpeta docs de la Fase 1 no está junto a la Fase 3")
def test_los_roles_son_los_de_la_fase_1_v1():
    assert RUTA_ROLES.read_bytes() == ROLES_FASE1.read_bytes()


def test_roles_v1_hospitalizacion_domiciliaria_viva_y_fuera_de_estadia():
    r = pl.read_csv(RUTA_ROLES)
    hd = r.filter(pl.col("tipoalta") == HD).row(0, named=True)
    assert hd["rol_mortalidad"] == "NO_EVENTO" and hd["rol_estancia"] == "EXCLUIDO"


# ------------------------------------------------------------------ Plata
def _plata(tmp_path, anio, filas):
    ruta = escribir(tmp_path / f"GRD_PUBLICO_{anio}.txt", filas)
    bronce.construir_bronce(anio, ruta, tmp_path / "b")
    plata.construir_plata(anio, tmp_path / "b", tmp_path / "p", tmp_path / "s", pl.read_csv(RUTA_ROLES))
    return pl.read_parquet(tmp_path / "p" / f"plata_{anio}.parquet"), pl.read_parquet(tmp_path / "p" / f"desenlace_{anio}.parquet")


def test_plata_v1_roles_de_estadia_y_derivaciones(tmp_path):
    _, d = _plata(tmp_path, 2021, [fila(TIPOALTA="DOMICILIO"), fila(TIPOALTA=HD), fila(TIPOALTA="DERIVACIÓN A OTROS CENTROS (CÁRCEL, HOGAR)"),
                                   fila(TIPOALTA="DERIVACIÓN OTRO HOSPITAL DEL SERVICIO"), fila(TIPOALTA="FALLECIDO")])
    assert d["ROL"].to_list() == ["NO_EVENTO", "NO_EVENTO", "CENSURADO", "CENSURADO", "EVENTO"]
    assert d["ROL_ESTANCIA"].to_list() == ["INCLUIDO", "EXCLUIDO", "EXCLUIDO", "EXCLUIDO", "EXCLUIDO"]
    assert d["ES_DERIVACION"].to_list() == [0, 0, 1, 1, 0]          # toda derivación (Fase 2 v1.0)
    assert d["ES_TRASLADO_SALIENTE"].to_list() == [0, 0, 0, 1, 0]   # solo a otro hospital


def test_plata_v1_cuenta_diagnosticos_sin_centinelas_y_en_las_10_primeras(tmp_path):
    p, _ = _plata(tmp_path, 2021, [fila(DIAGNOSTICO2="I500", DIAGNOSTICO3="DESCONOCIDO", DIAGNOSTICO13="E119")])
    assert p["N_DX_SECUNDARIOS"][0] == 2 and p["N_DX_SEC_10"][0] == 1


# ------------------------------------------------------------------ corrida completa con datos sintéticos
def _anio(anio):
    """Egresos sintéticos de un año: una cohorte variada y un traslado enlazado entre dos hospitales."""
    f = lambda **k: fila(FECHA_INGRESO=f"{anio}-03-02", FECHAALTA=f"{anio}-03-07", **k)  # noqa: E731
    filas = []
    for i in range(40):
        filas.append(f(CIP_ENCRIPTADO=str(100000 + i), COD_HOSPITAL="101100" if i % 2 else "102100", TIPOALTA="FALLECIDO" if i % 7 == 0 else "DOMICILIO",
                       DIAGNOSTICO2="I500" if i % 3 == 0 else "", SERVICIOINGRESO="UCI ADULTO" if i % 5 == 0 else "MEDICINA ADULTO"))
    filas += [f(CIP_ENCRIPTADO="200001", TIPOALTA=HD), f(CIP_ENCRIPTADO="200002", DIAGNOSTICO1="U07.1"),
              f(CIP_ENCRIPTADO="200003", IR_29301_COD_GRD="141101"), f(CIP_ENCRIPTADO="200004", FECHA_NACIMIENTO=f"{anio - 10}-01-01"),
              # traslado: sale de 101100 y entra a 102100 el mismo día, donde fallece
              fila(CIP_ENCRIPTADO="300001", COD_HOSPITAL="101100", FECHA_INGRESO=f"{anio}-05-01", FECHAALTA=f"{anio}-05-04",
                   TIPOALTA="DERIVACIÓN OTRO HOSPITAL DE LA RED NACIONAL"),
              fila(CIP_ENCRIPTADO="300001", COD_HOSPITAL="102100", FECHA_INGRESO=f"{anio}-05-04", FECHAALTA=f"{anio}-05-10",
                   TIPO_PROCEDENCIA="OTROS HOSPITALES DE LA RED", TIPOALTA="FALLECIDO")]
    filas.append(filas[1])         # fila repetida exacta (Q15) de un egreso de la cohorte D
    return filas


@pytest.fixture(scope="module")
def corrida(tmp_path_factory):
    raiz = tmp_path_factory.mktemp("f3")
    datos = raiz / "datos"
    anios = [2021, 2022, 2023, 2024]
    for a in anios:
        escribir(datos / f"GRD_PUBLICO_{a}.txt", _anio(a))
    (raiz / "proyecto").mkdir()
    (raiz / "proyecto" / "CIE-10.csv").write_text("Código,Capítulo\nJ18.9,Cap.10\nI50.0,Cap.09\nU07.1,Cap.22\n", encoding="utf8")
    capas = raiz / "capas"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FASE3_REGISTRO_ACCESOS", str(raiz / "registro_accesos.csv"))
        mp.delenv("FASE3_AUTORIZA_DESENLACE_2024", raising=False)
        orquestador.run(datos, capas, raiz / "salidas", [e for e in orquestador.ETAPAS if e != "verificacion"], anios, raiz / "proyecto")
    return capas, anios


def test_corrida_cohorte_v1(corrida):
    capas, _ = corrida
    c = pl.read_parquet(capas / "cohortes" / "cohorte_2022.parquet")
    casc = orquestador.cohortes_cascada_desde_archivo(capas / "cohortes", 2022)
    v = dict(zip(casc["paso"], casc["n"]))
    assert v["TOTAL"] == 47 and v["EX03"] == 1 and v["EX04"] == 1 and v["EX09"] == 1 and v["EX10"] == 1 and v["EX07b"] == 1
    assert v["EX06"] == 1 and v["D"] == 42 and c["D"].sum() == 42 and v["EX07"] == 7 and v["E"] == 42 - 7 - 1   # 6 muertes de la base + la del entrante; 1 en hospitalización domiciliaria


def test_corrida_opcion_b(corrida):
    capas, _ = corrida
    e = pl.read_parquet(capas / "cohortes" / "enlaces_2022.parquet")
    assert e["SALIENTE_ENLAZADO"].sum() == 1 and e["ENTRANTE_ENLAZADO"].sum() == 1
    assert e["D_OPCION_B"].sum() == 42                      # sale el entrante enlazado, entra el saliente con el desenlace de destino
    y = pl.read_parquet(capas / "oro" / "desenlace_mortalidad_opcion_b.parquet")
    sal = e.filter(pl.col("SALIENTE_ENLAZADO"))["ID_EPISODIO"][0]
    assert y.filter(pl.col("ID_EPISODIO") == sal)["MORTALIDAD_BINARIA"][0] == 1
    # el desenlace de 2024 no se usa para enlazar
    assert not (capas / "cohortes" / "enlaces_2024.parquet").exists()


def test_corrida_oro_v1(corrida):
    capas, _ = corrida
    d_o = capas / "oro"
    cols = pq.ParquetFile(d_o / "matriz_mortalidad.parquet").schema_arrow.names
    assert [c for c in cols if c in oro.PREDICTORES] == list(oro.PREDICTORES) and "NIVEL_CUIDADO_INGRESO" not in cols
    assert "NIVEL_CUIDADO_INGRESO" in pq.ParquetFile(d_o / "matriz_sensibilidad.parquet").schema_arrow.names
    par = json.loads((d_o / "parametros_oro.json").read_text(encoding="utf8"))
    assert par["anios_aprendizaje"] == [2019, 2020, 2021, 2022] and par["n_predictores"] == 39
    split = pl.read_parquet(d_o / "oro_predictores_2022.parquet", columns=["SPLIT"])["SPLIT"].unique().to_list()
    assert split == ["entrenamiento"]
    assert "ES_HOSP_DOMICILIARIA" in pl.read_parquet(d_o / "desenlace_mortalidad.parquet").columns
    # 2024: sin desenlace en ningún archivo de Oro
    for f in ("desenlace_mortalidad.parquet", "desenlace_estadia.parquet", "desenlace_mortalidad_opcion_b.parquet"):
        assert not pl.read_parquet(d_o / f)["ID_EPISODIO"].str.starts_with("2024-").any()


def test_corrida_tabla_hospital_anio(corrida):
    capas, _ = corrida
    h = pl.read_parquet(capas / "oro" / "hospital_anio.parquet")
    assert set(h["anio"].to_list()) == {2021, 2022, 2023, 2024}
    assert {"grupo_pares", "primer_anio_con_grd", "cumple_volumen", "B2 traslado saliente", "C1 exhaustividad de codificación"} <= set(h.columns)
    assert h.filter(pl.col("anio") == 2024)["B2 traslado saliente"].is_null().all()      # sin desenlace en 2024
    ind = pl.read_parquet(capas / "oro" / "hospital_anio_indicadores.parquet")
    b2 = ind.filter((pl.col("indicador") == "B2 traslado saliente") & (pl.col("anio") == 2022)).sort("hospital")
    assert b2["numerador"].to_list() == [1.0, 0.0]


def test_la_tabla_hospital_se_compara_con_la_fase_2(corrida, tmp_path):
    capas, _ = corrida
    ind = pl.read_parquet(capas / "oro" / "hospital_anio_indicadores.parquet")
    f2 = ind.select("anio", "hospital", "indicador", "numerador", "denominador")
    f2 = f2.with_columns(pl.when((pl.col("indicador") == "B2 traslado saliente") & (pl.col("anio") == 2022) & (pl.col("hospital") == "101100"))
                         .then(pl.col("numerador") + 1).otherwise(pl.col("numerador")).alias("numerador"))
    f2.write_csv(tmp_path / "f2.csv")
    from prep import hospital_anio
    r = hospital_anio.comparar_con_fase2(ind, tmp_path / "f2.csv")
    assert r.filter(pl.col("celdas_distintas") > 0)["indicador"].to_list() == ["B2 traslado saliente"]


def test_la_puerta_p4_falla_si_el_nivel_de_cuidado_vuelve_a_la_matriz(corrida, tmp_path):
    capas, anios = corrida
    import shutil
    copia = tmp_path / "capas"
    shutil.copytree(capas / "oro", copia / "oro")
    m = pl.read_parquet(copia / "oro" / "matriz_mortalidad.parquet")
    m.with_columns(pl.lit(1).alias("NIVEL_CUIDADO_INGRESO")).write_parquet(copia / "oro" / "matriz_mortalidad.parquet")
    assert "NIVEL_CUIDADO_INGRESO" in verificacion.columnas_indebidas(copia / "oro", anios[0])
    assert verificacion.columnas_indebidas(capas / "oro", anios[0]) == []
