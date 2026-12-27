"""Pruebas de bloqueos del modo oficial, lectura única real, ``--reanudar`` y no reajuste de recalibradores.

Nunca define ``FASE3_AUTORIZA_DESENLACE_2024``, nunca crea ni abre ``desenlace_2024.parquet`` y nunca crea
``fase5_evaluacion/revisado/constancia_profesor.txt`` ni ``fase5_evaluacion/revisado/apertura_2024.json``:
todo corre en ``tmp_path`` con ``sellado.leer_desenlace`` interceptado mediante ``monkeypatch``.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[2]
for _sub in ("fase3_preparacion", "fase4_modelado", "fase5_evaluacion"):
    _ruta = str(RAIZ / _sub)
    if _ruta not in sys.path:
        sys.path.insert(0, _ruta)

from modelado import calibracion, privacidad  # noqa: E402
from prep import sellado  # noqa: E402
from revisado import bloqueos, resultados  # noqa: E402
from revisado.recalibrador_sin_edad import CurvaRiesgo  # noqa: E402
import run_fase5_revisado as runner  # noqa: E402

from tests_revisado.sintetico_f5 import crear_entorno_sintetico  # noqa: E402


@pytest.fixture(scope="module")
def entorno(tmp_path_factory):
    return crear_entorno_sintetico(tmp_path_factory.mktemp("f5_oficial"), n_total=9000, n_hosp=10, semilla=23)


def _kwargs_oficial(entorno: dict, trabajo: Path, salidas: Path, ruta_apertura_fija: Path, **overrides) -> dict:
    kw = dict(
        modo="oficial",
        capas=entorno["capas"],
        trabajo=trabajo,
        salidas=salidas,
        congelados=entorno["congelados"],
        trabajo4=entorno["trabajo4"],
        modelos4=entorno["modelos4"],
        ruta_reglas=entorno["ruta_reglas"],
        ruta_registro_protocolo=entorno["ruta_registro_protocolo"],
        ruta_registro_codigo=entorno["ruta_registro_codigo"],
        ruta_constancia=entorno["ruta_constancia"],
        ruta_apertura_fija=ruta_apertura_fija,
        raiz_codigo=RAIZ,
        raiz_protocolo=entorno["tmp_path"],
        replicas_bootstrap=30,
        avisar=lambda *_: None,
    )
    kw.update(overrides)
    return kw


def test_bloqueo_sin_constancia_falla_antes_de_leer_desenlace(entorno, tmp_path: Path, monkeypatch):
    """Sin constancia del profesor debe fallar ANTES de llamar a ``sellado.leer_desenlace``."""
    llamadas = {"n": 0}

    def spy_leer(*args, **kwargs):
        llamadas["n"] += 1
        raise AssertionError("NO debía llamarse a sellado.leer_desenlace")

    monkeypatch.setattr(runner.sellado, "leer_desenlace", spy_leer)
    ap_fija = tmp_path / "apertura_2024.json"

    with pytest.raises(bloqueos.BloqueoOficialError, match="constancia"):
        runner.ejecutar(**_kwargs_oficial(
            entorno, tmp_path / "tr", tmp_path / "sal", ap_fija,
            ruta_constancia=tmp_path / "no_existe_constancia.txt",
        ))
    assert llamadas["n"] == 0
    assert not ap_fija.exists()


def test_bloqueo_constancia_con_campos_vacios(entorno, tmp_path: Path, monkeypatch):
    """Constancia con ``firmante:``, ``fecha:`` o ``alcance:`` vacío debe fallar antes de leer."""
    llamadas = {"n": 0}
    monkeypatch.setattr(runner.sellado, "leer_desenlace", lambda *a, **k: llamadas.__setitem__("n", 1))

    c_vacia = tmp_path / "constancia_incompleta.txt"
    c_vacia.write_text("firmante: Profesor\nfecha: 2026-12-23\nalcance:   \n", encoding="utf8")

    with pytest.raises(bloqueos.BloqueoOficialError, match="alcance"):
        runner.ejecutar(**_kwargs_oficial(
            entorno, tmp_path / "tr", tmp_path / "sal", tmp_path / "apertura_2024.json", ruta_constancia=c_vacia
        ))
    assert llamadas["n"] == 0


def test_bloqueo_huella_protocolo_alterada(entorno, tmp_path: Path, monkeypatch):
    """Cualquier alteración en ``registro_protocolo.json`` bloquea antes de leer."""
    llamadas = {"n": 0}
    monkeypatch.setattr(runner.sellado, "leer_desenlace", lambda *a, **k: llamadas.__setitem__("n", 1))

    reg_mal = tmp_path / "reg_proto_mal.json"
    datos_p = json.loads(entorno["ruta_registro_protocolo"].read_text(encoding="utf8"))
    primera = next(iter(datos_p["sha256"]))
    datos_p["sha256"][primera] = "0" * 64
    reg_mal.write_text(json.dumps(datos_p), encoding="utf8")

    with pytest.raises(bloqueos.BloqueoOficialError, match="SHA-256"):
        runner.ejecutar(**_kwargs_oficial(
            entorno, tmp_path / "tr", tmp_path / "sal", tmp_path / "apertura_2024.json",
            ruta_registro_protocolo=reg_mal,
        ))
    assert llamadas["n"] == 0


def test_bloqueo_comparadores_alterados(entorno, tmp_path: Path, monkeypatch):
    """Si un comparador o ``comparadores.json`` cambia de huella, bloquea antes de leer."""
    llamadas = {"n": 0}
    monkeypatch.setattr(runner.sellado, "leer_desenlace", lambda *a, **k: llamadas.__setitem__("n", 1))

    comp_dir = tmp_path / "comp_mal"
    shutil.copytree(entorno["congelados"], comp_dir)
    c_json = comp_dir / "comparadores.json"
    d = json.loads(c_json.read_text(encoding="utf8"))
    d["tareas"]["mortalidad"]["simple"]["sha256_modelo"] = "f" * 64
    c_json.write_text(json.dumps(d), encoding="utf8")

    with pytest.raises(bloqueos.BloqueoOficialError, match="SHA-256"):
        runner.ejecutar(**_kwargs_oficial(
            entorno, tmp_path / "tr", tmp_path / "sal", tmp_path / "apertura_2024.json", comparadores=comp_dir
        ))
    assert llamadas["n"] == 0


def test_bloqueo_registro_codigo_completo_y_cambio_en_fase4_detectado(entorno, tmp_path: Path, monkeypatch):
    """``registro_codigo.json`` cubre Fase 5 revisada, ``fase4_modelado/modelado/*.py``,
    ``fase3_preparacion/prep/*.py`` y la config de ``cargar_umbrales``; un cambio en un ``.py`` de Fase 4
    o en la config de Fase 3 se detecta y bloquea antes de leer."""
    llamadas = {"n": 0}
    monkeypatch.setattr(runner.sellado, "leer_desenlace", lambda *a, **k: llamadas.__setitem__("n", 1))

    reg_real = json.loads(entorno["ruta_registro_codigo"].read_text(encoding="utf8"))
    claves = set(reg_real["sha256"].keys())
    assert "fase5_evaluacion/run_fase5_revisado.py" in claves
    assert "fase4_modelado/modelado/indicador.py" in claves
    assert "fase4_modelado/modelado/calibracion.py" in claves
    assert "fase3_preparacion/prep/cohortes.py" in claves
    assert "fase3_preparacion/prep/sellado.py" in claves
    assert "fase3_preparacion/config/umbrales_fase3.toml" in claves

    # Crear árbol de código mínimo en tmp_path para probar detección de edición en un .py de Fase 4 sin tocar el repo
    raiz_fake = tmp_path / "repo_fake"
    for rel in (
        "fase5_evaluacion/run_fase5_revisado.py",
        "fase5_evaluacion/revisado/bloqueos.py",
        "fase4_modelado/modelado/indicador.py",
        "fase3_preparacion/prep/cohortes.py",
        "fase3_preparacion/config/umbrales_fase3.toml",
    ):
        p = raiz_fake / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# contenido inicial de {rel}\n", encoding="utf8")

    ruta_reg_fake = tmp_path / "reg_cod_fake.json"
    bloqueos.generar_registro_codigo(raiz_fake, ruta_reg_fake)
    # Sin cambios pasa
    bloqueos.verificar_registro_codigo(ruta_reg_fake, raiz=raiz_fake)

    # Al modificar un .py de Fase 4 debe bloquear ANTES de leer desenlace
    (raiz_fake / "fase4_modelado/modelado/indicador.py").write_text("# alterado\n", encoding="utf8")
    with pytest.raises(bloqueos.BloqueoOficialError, match="fase4_modelado/modelado/indicador.py"):
        runner.ejecutar(**_kwargs_oficial(
            entorno, tmp_path / "tr_f4", tmp_path / "sal_f4", tmp_path / "ap_f4.json",
            ruta_registro_codigo=ruta_reg_fake,
            raiz_codigo=raiz_fake,
        ))
    assert llamadas["n"] == 0

    # También detecta alteración en umbrales_fase3.toml
    (raiz_fake / "fase4_modelado/modelado/indicador.py").write_text(
        "# contenido inicial de fase4_modelado/modelado/indicador.py\n", encoding="utf8"
    )
    (raiz_fake / "fase3_preparacion/config/umbrales_fase3.toml").write_text("# alterado\n", encoding="utf8")
    with pytest.raises(bloqueos.BloqueoOficialError, match="umbrales_fase3.toml"):
        bloqueos.verificar_registro_codigo(ruta_reg_fake, raiz=raiz_fake)


def test_sello_roto_no_deja_marcador_y_propaga_error(entorno, tmp_path: Path, monkeypatch):
    """El marcador fijo se escribe ANTES de llamar a ``leer_desenlace``, y si esta lanza ``SelloRoto``
    se borra el marcador y se propaga ``SelloRoto``."""
    ap_fija = tmp_path / "apertura_2024.json"
    estado_en_llamada = {}

    def fake_sello_roto(*args, **kwargs):
        estado_en_llamada["marcador_existia_antes"] = ap_fija.is_file()
        raise sellado.SelloRoto("el desenlace de 2024 está sellado")

    monkeypatch.setattr(runner.sellado, "leer_desenlace", fake_sello_roto)

    with pytest.raises(sellado.SelloRoto):
        runner.ejecutar(**_kwargs_oficial(entorno, tmp_path / "tr", tmp_path / "sal", ap_fija))

    assert estado_en_llamada["marcador_existia_antes"] is True
    assert not ap_fija.exists()


def test_fallo_al_armar_cohorte_bloquea_segundo_intento_otra_carpeta_y_permite_reanudar_sin_matrices(
    entorno, tmp_path: Path, monkeypatch
):
    """Si ``construir_cohorte_anio`` falla después de leer el desenlace:
    - El marcador fijo y ``desenlace_2024_leido.parquet`` quedan escritos.
    - Un segundo intento sin ``--reanudar`` (en la misma o en OTRA carpeta ``--trabajo``) queda bloqueado.
    - ``--reanudar`` arma las matrices desde ``desenlace_2024_leido.parquet`` comprobando su SHA-256 sin volver a leer sellado.
    """
    llamadas = []

    def fake_leer(dir_sellado, anio, columnas=None, proposito=""):
        llamadas.append(anio)
        return entorno["desenlace_2024"].select(columnas)

    monkeypatch.setattr(runner.sellado, "leer_desenlace", fake_leer)

    cohorte_real = runner.cohorte.construir_cohorte_anio

    def fallar_cohorte(*args, **kwargs):
        raise RuntimeError("fallo simulado al armar cohorte")

    monkeypatch.setattr(runner.cohorte, "construir_cohorte_anio", fallar_cohorte)

    ap_fija = tmp_path / "apertura_2024.json"
    trabajo1 = tmp_path / "trabajo_1"
    salidas1 = tmp_path / "salidas_1"

    with pytest.raises(RuntimeError, match="fallo simulado"):
        runner.ejecutar(**_kwargs_oficial(entorno, trabajo1, salidas1, ap_fija))

    # Se leyó 1 vez, quedó marcador fijo y quedó desenlace_2024_leido.parquet, pero NO hay matrices todavía
    assert len(llamadas) == 1
    assert ap_fija.is_file()
    assert (trabajo1 / "desenlace_2024_leido.parquet").is_file()
    assert not (trabajo1 / "matriz_eval_2024_mortalidad.parquet").exists()

    # Restaurar construir_cohorte_anio
    monkeypatch.setattr(runner.cohorte, "construir_cohorte_anio", cohorte_real)

    # Segundo intento sin --reanudar en la MISMA carpeta -> bloqueado ANTES de leer
    with pytest.raises(bloqueos.BloqueoOficialError, match="marcador fijo"):
        runner.ejecutar(**_kwargs_oficial(entorno, trabajo1, tmp_path / "sal_2", ap_fija))
    assert len(llamadas) == 1

    # Segundo intento sin --reanudar en OTRA carpeta de trabajo -> también bloqueado por el marcador fijo
    with pytest.raises(bloqueos.BloqueoOficialError, match="marcador fijo"):
        runner.ejecutar(**_kwargs_oficial(entorno, tmp_path / "trabajo_otra", tmp_path / "sal_otra", ap_fija))
    assert len(llamadas) == 1

    # Si alteramos desenlace_2024_leido.parquet, --reanudar debe rechazarlo por SHA-256
    bytes_orig = (trabajo1 / "desenlace_2024_leido.parquet").read_bytes()
    (trabajo1 / "desenlace_2024_leido.parquet").write_bytes(bytes_orig + b"X")
    with pytest.raises(bloqueos.BloqueoOficialError, match="SHA-256"):
        runner.ejecutar(**_kwargs_oficial(entorno, trabajo1, tmp_path / "sal_corrupto", ap_fija, reanudar=True))
    assert len(llamadas) == 1
    (trabajo1 / "desenlace_2024_leido.parquet").write_bytes(bytes_orig)

    # --reanudar sin matrices arma las cohortes desde desenlace_2024_leido.parquet sin volver a sellado
    res = runner.ejecutar(**_kwargs_oficial(entorno, trabajo1, tmp_path / "sal_rean", ap_fija, reanudar=True))
    assert len(llamadas) == 1
    assert (trabajo1 / "matriz_eval_2024_mortalidad.parquet").is_file()
    assert (trabajo1 / "matriz_eval_2024_estadia.parquet").is_file()
    assert res["modo"] == "oficial"
    assert privacidad.escanear_carpeta(tmp_path / "sal_rean", minimo=10) == []


def test_modo_oficial_lectura_unica_sin_reajuste_segunda_lectura_y_reanudar(entorno, tmp_path: Path, monkeypatch):
    """Flujo oficial completo:
    - Llama UNA sola vez a ``sellado.leer_desenlace``.
    - Ningún recalibrador (ni ``ajustar_final`` / ``fuera_de_muestra``) ejecuta ``fit`` sobre 2024.
    - Segunda ejecución sin ``--reanudar`` (misma u otra carpeta) es rechazada antes de leer.
    - Con ``--reanudar`` reutiliza matrices guardadas con 0 lecturas de sellado.
    - Genera todas las salidas públicas limpias de privacidad y las internas con código en ``--trabajo``.
    """
    llamadas = []

    def fake_leer_desenlace(dir_sellado, anio, columnas=None, proposito=""):
        llamadas.append({"anio": anio, "columnas": list(columnas or []), "proposito": proposito})
        return entorno["desenlace_2024"].select(columnas)

    monkeypatch.setattr(runner.sellado, "leer_desenlace", fake_leer_desenlace)

    def prohibido_fit(*args, **kwargs):
        raise AssertionError("¡Un recalibrador intentó ejecutar fit() en modo oficial!")

    monkeypatch.setattr(calibracion.CurvaRiesgoEdad, "fit", prohibido_fit)
    monkeypatch.setattr(calibracion.CurvaMedia, "fit", prohibido_fit)
    monkeypatch.setattr(CurvaRiesgo, "fit", prohibido_fit)
    monkeypatch.setattr(calibracion, "ajustar_final", prohibido_fit)
    monkeypatch.setattr(calibracion, "fuera_de_muestra", prohibido_fit)

    ap_fija = tmp_path / "apertura_2024.json"
    trabajo = tmp_path / "trabajo_oficial"
    salidas = tmp_path / "salidas_oficial"

    res = runner.ejecutar(**_kwargs_oficial(entorno, trabajo, salidas, ap_fija))

    assert len(llamadas) == 1
    assert llamadas[0]["anio"] == 2024
    assert llamadas[0]["columnas"] == [
        "ID_EPISODIO", "ROL", "ROL_ESTANCIA", "ESTANCIA_DIAS", "FECHAALTA", "ETIQUETA_TIPOALTA"
    ]
    assert ap_fija.is_file()
    assert (trabajo / "apertura.json").is_file()
    assert (trabajo / "desenlace_2024_leido.parquet").is_file()
    assert (trabajo / "matriz_eval_2024_mortalidad.parquet").is_file()
    assert (trabajo / "matriz_eval_2024_estadia.parquet").is_file()

    tab = salidas / "tablas"
    for tarea in ("mortalidad", "estadia"):
        assert (tab / f"resumen_situacion_2024_{tarea}.csv").is_file()
        assert (tab / f"metricas_ic_2024_{tarea}.csv").is_file()
        assert (tab / f"calibracion_deciles_2024_{tarea}.csv").is_file()
        assert (tab / f"subgrupos_2024_{tarea}.csv").is_file()
        assert (tab / f"concordancia_comparadores_2024_{tarea}.csv").is_file()
        assert (tab / f"estabilidad_2023_2024_{tarea}.csv").is_file()
        assert (tab / f"paso_situacion_2023_2024_{tarea}.csv").is_file()
        assert (tab / f"pares_fijos_resumen_2024_{tarea}.csv").is_file()
        assert (tab / f"criterios_2024_{tarea}.csv").is_file()
        t_int = pd.read_parquet(trabajo / "hospitales" / f"hospital_2024_{tarea}_principal.parquet")
        assert "h" in t_int.columns and "marca_decision" in t_int.columns
    assert (tab / "mortalidad_edad_con_sin_correccion_2024.csv").is_file()
    assert (tab / "criterios_2024.csv").is_file()
    assert res["tareas"]["mortalidad"]["estabilidad_v3"] is not None

    assert privacidad.escanear_carpeta(salidas, minimo=10) == []
    resultados.verificar_privacidad_salidas(salidas, minimo=10)

    # Segunda lectura sin --reanudar rechazada (tanto en misma como en otra carpeta de trabajo)
    with pytest.raises(bloqueos.BloqueoOficialError, match="marcador fijo"):
        runner.ejecutar(**_kwargs_oficial(entorno, trabajo, tmp_path / "salidas_2", ap_fija))
    with pytest.raises(bloqueos.BloqueoOficialError, match="marcador fijo"):
        runner.ejecutar(**_kwargs_oficial(entorno, tmp_path / "trabajo_nuevo", tmp_path / "salidas_3", ap_fija))
    assert len(llamadas) == 1

    # Con --reanudar vuelve a generar resultados con 0 lecturas adicionales
    salidas_rean = tmp_path / "salidas_reanudar"
    res2 = runner.ejecutar(**_kwargs_oficial(entorno, trabajo, salidas_rean, ap_fija, reanudar=True))
    assert len(llamadas) == 1
    assert res2["tareas"]["mortalidad"]["oe_nacional_antes_ajuste"] == pytest.approx(
        res["tareas"]["mortalidad"]["oe_nacional_antes_ajuste"]
    )
    assert privacidad.escanear_carpeta(salidas_rean, minimo=10) == []


def test_valor_por_defecto_bootstrap_es_2000():
    """Confirma que el número de réplicas de bootstrap por defecto es 2.000."""
    assert resultados.REPLICAS_BOOTSTRAP_OFICIAL == 2000
