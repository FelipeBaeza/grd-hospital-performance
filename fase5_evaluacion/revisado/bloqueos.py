"""Bloqueos y controles previos al modo oficial de la Fase 5 v1.0 (enfoque revisado).

Todo fallo aquí detiene el programa ANTES de llamar a ``sellado.leer_desenlace``:
1. Rechazo de una segunda lectura si ya existe el marcador fijo ``apertura_2024.json`` (o ``trabajo/apertura.json``),
   sea cual sea ``--trabajo``, salvo ``--reanudar``.
2. Huellas SHA-256 de ``registro_protocolo.json``.
3. Huellas SHA-256 de ``comparadores.json`` (los 4 comparadores congelados por tarea).
4. Existencia y campos no vacíos (``firmante:``, ``fecha:``, ``alcance:``) en ``constancia_profesor.txt``.
5. Existencia y coincidencia exacta de ``registro_codigo.json`` con todos los archivos ``.py`` y de configuración
   de los que depende el resultado (Fase 5 revisada, ``fase4_modelado/modelado/*.py``,
   ``fase3_preparacion/prep/*.py`` y la configuración que lee ``prep.config.cargar_umbrales``).
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ / "fase4_modelado") not in sys.path:
    sys.path.insert(0, str(RAIZ / "fase4_modelado"))

from modelado.config import sha256_archivo  # noqa: E402

COMPARADORES_ESPERADOS = ("simple", "lightgbm", "S2_con_nivel_cuidado", "S3_sin_condicionales")
TAREAS_ESPERADAS = ("mortalidad", "estadia")
CLAVES_CONSTANCIA = ("firmante", "fecha", "alcance")
RUTA_APERTURA_FIJA_DEFECTO = RAIZ / "fase5_evaluacion" / "revisado" / "apertura_2024.json"


class BloqueoOficialError(RuntimeError):
    """Error lanzado cuando falta o falla un requisito previo para leer 2024."""


def archivos_codigo_evaluacion(raiz: Path = RAIZ) -> list[Path]:
    """Lista ordenada de todos los ``.py`` y archivos de configuración de los que depende la evaluación revisada."""
    raiz = Path(raiz)
    rutas: list[Path] = []
    for carpeta in (
        raiz / "fase5_evaluacion" / "revisado",
        raiz / "fase4_modelado" / "modelado",
        raiz / "fase3_preparacion" / "prep",
    ):
        if carpeta.is_dir():
            rutas.extend(p for p in carpeta.glob("*.py") if p.is_file())
    for archivo in (
        raiz / "fase5_evaluacion" / "run_fase5_revisado.py",
        raiz / "fase3_preparacion" / "config" / "umbrales_fase3.toml",
        raiz / "fase3_preparacion" / "config" / "tipoalta_roles.csv",
    ):
        if archivo.is_file():
            rutas.append(archivo)
    return sorted(set(rutas))


def generar_registro_codigo(raiz: Path = RAIZ, destino: Path | None = None) -> dict:
    """Calcula el SHA-256 de cada archivo de código/configuración y opcionalmente guarda ``registro_codigo.json``."""
    raiz = Path(raiz)
    rutas = archivos_codigo_evaluacion(raiz)
    if not rutas:
        raise BloqueoOficialError("no se encontraron archivos de código de la evaluación revisada")
    huellas = {str(p.relative_to(raiz).as_posix()): sha256_archivo(p) for p in rutas}
    obj = {
        "fecha_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "archivos": len(huellas),
        "sha256": huellas,
    }
    if destino is not None:
        destino = Path(destino)
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    return obj


def _resolver_archivo_protocolo(clave: str, raiz: Path, dir_congelados: Path) -> Path:
    cand_raiz = raiz / clave
    if cand_raiz.is_file():
        return cand_raiz
    cand_cong = dir_congelados / clave
    if cand_cong.is_file():
        return cand_cong
    raise BloqueoOficialError(
        f"no se encontró el archivo registrado en registro_protocolo.json: '{clave}' "
        f"(buscado en {raiz} y {dir_congelados})"
    )


def verificar_registro_protocolo(
    ruta_registro: Path,
    raiz: Path,
    dir_congelados: Path,
) -> dict[str, str]:
    """Comprueba que cada archivo listado en ``registro_protocolo.json`` exista y coincida en SHA-256."""
    ruta_registro = Path(ruta_registro)
    if not ruta_registro.is_file():
        raise BloqueoOficialError(f"falta registro_protocolo.json: {ruta_registro}")
    reg = json.loads(ruta_registro.read_text(encoding="utf8"))
    mapa = reg.get("sha256")
    if not isinstance(mapa, dict) or not mapa:
        raise BloqueoOficialError("registro_protocolo.json no contiene un diccionario 'sha256' válido")

    verificadas: dict[str, str] = {}
    for clave, esperado in mapa.items():
        ruta = _resolver_archivo_protocolo(clave, Path(raiz), Path(dir_congelados))
        actual = sha256_archivo(ruta)
        if actual != esperado:
            raise BloqueoOficialError(
                f"huella SHA-256 distinta para '{clave}': esperado {esperado}, actual {actual}"
            )
        verificadas[clave] = actual
    return verificadas


def verificar_comparadores(ruta_comparadores: Path) -> dict:
    """Comprueba ``comparadores.json``, que no leyó 2024, que cubre los 4 comparadores por tarea y sus SHA-256."""
    ruta_comparadores = Path(ruta_comparadores)
    if not ruta_comparadores.is_file():
        raise BloqueoOficialError(f"falta comparadores.json: {ruta_comparadores}")
    comp = json.loads(ruta_comparadores.read_text(encoding="utf8"))
    if comp.get("lee_2024") is not False:
        raise BloqueoOficialError("comparadores.json debe declarar lee_2024=false")

    dir_comp = ruta_comparadores.parent
    tareas = comp.get("tareas")
    if not isinstance(tareas, dict):
        raise BloqueoOficialError("comparadores.json no contiene la sección 'tareas'")
    for tarea in TAREAS_ESPERADAS:
        if tarea not in tareas:
            raise BloqueoOficialError(f"comparadores.json no contiene la tarea '{tarea}'")
        for var in COMPARADORES_ESPERADOS:
            if var not in tareas[tarea]:
                raise BloqueoOficialError(f"comparadores.json no contiene el comparador '{tarea}/{var}'")
            info = tareas[tarea][var]
            for campo_arch, campo_sha in (("modelo", "sha256_modelo"), ("recalibrador", "sha256_recalibrador")):
                nombre = info.get(campo_arch)
                esperado = info.get(campo_sha)
                if not nombre or not esperado:
                    raise BloqueoOficialError(f"comparadores.json incompleto en '{tarea}/{var}' ({campo_arch})")
                ruta = dir_comp / nombre
                if not ruta.is_file():
                    raise BloqueoOficialError(f"falta archivo congelado de comparadores: {ruta}")
                actual = sha256_archivo(ruta)
                if actual != esperado:
                    raise BloqueoOficialError(
                        f"huella SHA-256 distinta en comparador '{nombre}': esperado {esperado}, actual {actual}"
                    )

    mapa = comp.get("sha256")
    if not isinstance(mapa, dict) or not mapa:
        raise BloqueoOficialError("comparadores.json no contiene el diccionario 'sha256'")
    for nombre, esperado in mapa.items():
        ruta = dir_comp / nombre
        if not ruta.is_file():
            raise BloqueoOficialError(f"falta archivo listado en comparadores.json: {ruta}")
        actual = sha256_archivo(ruta)
        if actual != esperado:
            raise BloqueoOficialError(
                f"huella SHA-256 distinta para '{nombre}': esperado {esperado}, actual {actual}"
            )
    return comp


def verificar_constancia_profesor(ruta_constancia: Path) -> dict[str, str]:
    """Comprueba que exista ``constancia_profesor.txt`` con ``firmante:``, ``fecha:`` y ``alcance:`` no vacíos."""
    ruta_constancia = Path(ruta_constancia)
    if not ruta_constancia.is_file():
        raise BloqueoOficialError(
            f"falta la constancia escrita del profesor guía: {ruta_constancia}"
        )
    texto = ruta_constancia.read_text(encoding="utf8")
    campos: dict[str, str] = {}
    for linea in texto.splitlines():
        if ":" not in linea:
            continue
        k, v = linea.split(":", 1)
        k_norm = k.strip().lower()
        if k_norm in CLAVES_CONSTANCIA and k_norm not in campos:
            campos[k_norm] = v.strip()

    faltan = [k for k in CLAVES_CONSTANCIA if not campos.get(k)]
    if faltan:
        raise BloqueoOficialError(
            f"constancia_profesor.txt incompleta; faltan o están vacíos los campos: {faltan}"
        )
    return {**campos, "sha256": sha256_archivo(ruta_constancia)}


def verificar_registro_codigo(ruta_registro_codigo: Path, raiz: Path = RAIZ) -> dict[str, str]:
    """Comprueba que ``registro_codigo.json`` exista, cubra todos los archivos de código/config y coincida."""
    ruta_registro_codigo = Path(ruta_registro_codigo)
    if not ruta_registro_codigo.is_file():
        raise BloqueoOficialError(f"falta registro_codigo.json: {ruta_registro_codigo}")
    reg = json.loads(ruta_registro_codigo.read_text(encoding="utf8"))
    mapa = reg.get("sha256")
    if not isinstance(mapa, dict) or not mapa:
        raise BloqueoOficialError("registro_codigo.json no contiene un diccionario 'sha256' válido")

    raiz = Path(raiz)
    actuales = {str(p.relative_to(raiz).as_posix()): p for p in archivos_codigo_evaluacion(raiz)}
    no_registrados = sorted(set(actuales.keys()) - set(mapa.keys()))
    if no_registrados:
        raise BloqueoOficialError(
            f"hay archivos de código o configuración no registrados en registro_codigo.json: {no_registrados}"
        )

    verificadas: dict[str, str] = {}
    for rel, esperado in mapa.items():
        ruta = raiz / rel
        if not ruta.is_file():
            raise BloqueoOficialError(f"falta archivo registrado en registro_codigo.json: {ruta}")
        actual = sha256_archivo(ruta)
        if actual != esperado:
            raise BloqueoOficialError(
                f"código modificado tras el registro ('{rel}'): esperado {esperado}, actual {actual}"
            )
        verificadas[rel] = actual
    return verificadas


def _verificar_matrices_guardadas(trabajo: Path, ap: dict) -> bool:
    """Devuelve True si las 3 matrices están registradas, existen y sus SHA-256 coinciden.
    Si faltan en ``ap`` o en disco devuelve False; si existen con huella distinta lanza ``BloqueoOficialError``."""
    matrices = ap.get("matrices_guardadas")
    if not isinstance(matrices, dict) or not matrices:
        return False
    for clave in ("mortalidad", "estadia", "cascada"):
        info = matrices.get(clave)
        if not info or not info.get("archivo") or not info.get("sha256"):
            return False
        ruta_m = trabajo / info["archivo"]
        if not ruta_m.is_file():
            return False
        actual = sha256_archivo(ruta_m)
        if actual != info["sha256"]:
            raise BloqueoOficialError(
                f"la matriz guardada '{info['archivo']}' cambió su SHA-256: esperado {info['sha256']}, actual {actual}"
            )
    return True


def _verificar_desenlace_leido(trabajo: Path, ap: dict) -> Path:
    """Comprueba que ``desenlace_2024_leido.parquet`` exista y coincida en SHA-256."""
    info = ap.get("desenlace_leido")
    if not isinstance(info, dict) or not info.get("archivo") or not info.get("sha256"):
        raise BloqueoOficialError(
            "apertura.json no registra un desenlace leído válido para reanudar sin volver al archivo sellado"
        )
    ruta_d = trabajo / info["archivo"]
    if not ruta_d.is_file():
        raise BloqueoOficialError(f"falta el desenlace guardado para reanudar: {ruta_d}")
    actual = sha256_archivo(ruta_d)
    if actual != info["sha256"]:
        raise BloqueoOficialError(
            f"el desenlace guardado '{info['archivo']}' cambió su SHA-256: esperado {info['sha256']}, actual {actual}"
        )
    return ruta_d


def verificar_apertura(
    trabajo: Path,
    reanudar: bool,
    ruta_apertura_fija: Path = RUTA_APERTURA_FIJA_DEFECTO,
) -> dict | None:
    """Sin ``--reanudar`` rechaza una segunda lectura si ya existe el marcador fijo ``apertura_2024.json``
    (sea cual sea ``--trabajo``) o ``trabajo/apertura.json``.

    Con ``--reanudar`` exige una apertura previa y valida las matrices guardadas si existen, o en su defecto
    ``desenlace_2024_leido.parquet`` con su SHA-256. Nunca vuelve a leer el archivo sellado.
    """
    trabajo = Path(trabajo)
    ruta_fija = Path(ruta_apertura_fija)
    ruta_ap = trabajo / "apertura.json"

    if not reanudar:
        if ruta_fija.exists():
            raise BloqueoOficialError(
                f"ya existe una lectura registrada en el marcador fijo {ruta_fija}; no se permite volver a leer "
                "el desenlace sellado (usa --reanudar sobre la carpeta de trabajo original)"
            )
        if ruta_ap.exists():
            raise BloqueoOficialError(
                f"ya existe una lectura registrada en {ruta_ap}; no se permite volver a leer el desenlace sellado "
                "(usa --reanudar para trabajar con los datos ya guardados)"
            )
        return None

    # Modo --reanudar: necesita apertura previa (marcador fijo o apertura.json en trabajo)
    if not ruta_ap.is_file() and not ruta_fija.is_file():
        raise BloqueoOficialError(
            f"--reanudar requiere una apertura previa existente ({ruta_fija} o {ruta_ap})"
        )
    ap = json.loads((ruta_ap if ruta_ap.is_file() else ruta_fija).read_text(encoding="utf8"))

    if _verificar_matrices_guardadas(trabajo, ap):
        return {**ap, "_origen_reanudar": "matrices"}

    ruta_des = _verificar_desenlace_leido(trabajo, ap)
    return {**ap, "_origen_reanudar": "desenlace_leido", "_ruta_desenlace_leido": str(ruta_des)}


def verificar_todos_los_bloqueos(
    *,
    raiz: Path,
    trabajo: Path,
    dir_congelados: Path,
    dir_comparadores: Path,
    ruta_registro_protocolo: Path,
    ruta_registro_codigo: Path,
    ruta_constancia: Path,
    reanudar: bool,
    raiz_protocolo: Path | None = None,
    ruta_apertura_fija: Path = RUTA_APERTURA_FIJA_DEFECTO,
) -> dict:
    """Ejecuta todos los bloqueos del modo oficial en orden y devuelve el resumen verificado."""
    apertura_previa = verificar_apertura(trabajo, reanudar=reanudar, ruta_apertura_fija=ruta_apertura_fija)
    huellas_proto = verificar_registro_protocolo(
        ruta_registro_protocolo,
        raiz=raiz_protocolo if raiz_protocolo is not None else raiz,
        dir_congelados=dir_congelados,
    )
    comparadores = verificar_comparadores(Path(dir_comparadores) / "comparadores.json")
    constancia = verificar_constancia_profesor(ruta_constancia)
    huellas_codigo = verificar_registro_codigo(ruta_registro_codigo, raiz=raiz)
    return {
        "apertura_previa": apertura_previa,
        "huellas_protocolo": huellas_proto,
        "comparadores": comparadores,
        "constancia": constancia,
        "huellas_codigo": huellas_codigo,
    }
