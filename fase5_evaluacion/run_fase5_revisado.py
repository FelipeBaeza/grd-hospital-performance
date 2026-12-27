"""Punto de entrada de la Fase 5 v1.0 (enfoque revisado): modos ``ensayo`` (2023) y ``oficial`` (2024).

Modos:
- ``--modo ensayo``: evalúa 2023 con recalibración FUERA DE MUESTRA (5 bloques temporales por fecha de ingreso),
  también fuera de muestra para la versión sin corrección de menores de 40 años. Verifica que la cohorte
  reproduce ``datos.cargar_matriz`` y que la tabla por hospital reproduce la Fase 4 v1.1 (diferencia máxima en
  O/E < 1e-6 y misma ``zona3``). Escribe salidas públicas en ``<salidas>/ensayo_2023``.
- ``--modo oficial``: evalúa 2024 usando los modelos y recalibradores congelados (sin ningún ``fit`` con 2024).
  Antes de tocar nada sellado comprueba todos los bloqueos (marcador fijo ``apertura_2024.json``, huellas de
  ``registro_protocolo.json`` y ``comparadores.json``, ``constancia_profesor.txt``, ``registro_codigo.json``).
  Justo ANTES de leer escribe el marcador fijo ``apertura_2024.json`` (que solo se borra si ``leer_desenlace``
  lanza ``SelloRoto``), lee UNA vez con ``sellado.leer_desenlace``, guarda inmediatamente
  ``<trabajo>/desenlace_2024_leido.parquet`` con su huella antes de armar la cohorte, y luego guarda las matrices
  de evaluación. Con ``--reanudar`` reutiliza las matrices si existen o las arma desde ``desenlace_2024_leido.parquet``
  comprobando su huella, sin volver jamás al archivo sellado.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl

RAIZ = Path(__file__).resolve().parents[1]
for _sub in ("fase3_preparacion", "fase4_modelado", "fase5_evaluacion"):
    _ruta = str(RAIZ / _sub)
    if _ruta not in sys.path:
        sys.path.insert(0, _ruta)

from modelado import calibracion, datos, indicador, orquestador  # noqa: E402
from modelado.config import DIR_MODELOS, cargar_reglas, sha256_archivo  # noqa: E402
from prep import cohortes as cohortes_f3  # noqa: E402
from prep import sellado  # noqa: E402
from revisado import bloqueos, cohorte, pares_fijos, resultados  # noqa: E402
from revisado.recalibrador_sin_edad import CurvaRiesgo  # noqa: E402

TAREAS = ("mortalidad", "estadia")
COMPARADORES = ("simple", "lightgbm", "S2_con_nivel_cuidado", "S3_sin_condicionales")
TOL_ENSAYO_OE = 1e-6


def _verificar_separacion_carpetas(trabajo: Path, salidas: Path) -> None:
    t, s = trabajo.resolve(), salidas.resolve()
    if t == s or s in t.parents or t in s.parents:
        raise ValueError("la carpeta --trabajo no puede coincidir ni anidarse con --salidas")


def _cargar_modelo_y_recal_principal(modelos4: Path, tarea: str):
    carp = modelos4 / tarea
    return joblib.load(carp / "modelo_completo.joblib"), joblib.load(carp / "recalibrador.joblib")


def _cargar_comparadores_tarea(dir_comp: Path, info_comp: dict, tarea: str) -> dict[str, dict]:
    out = {}
    for var in COMPARADORES:
        item = info_comp["tareas"][tarea][var]
        out[var] = {
            "tipo": item["tipo_modelo"],
            "modelo": joblib.load(dir_comp / item["modelo"]),
            "recalibrador": joblib.load(dir_comp / item["recalibrador"]),
        }
    return out


def _comparar_ensayo_con_fase4(tabla_nueva: pd.DataFrame, ruta_ref: Path, tarea: str) -> dict:
    ref = pd.read_parquet(ruta_ref)
    n = tabla_nueva[["h", "oe", "zona3"]].astype({"h": str})
    r = ref[["h", "oe", "zona3"]].astype({"h": str})
    if set(n["h"]) != set(r["h"]) or len(n) != len(r):
        raise ValueError(f"[ensayo] {tarea}: hospitales elegibles no coinciden con Fase 4 ({len(n)} vs {len(r)})")
    m = n.merge(r, on="h", suffixes=("_nuevo", "_ref"))
    dif_max = float(np.max(np.abs(m["oe_nuevo"].to_numpy(float) - m["oe_ref"].to_numpy(float)))) if len(m) else 0.0
    misma_z3 = bool((m["zona3_nuevo"] == m["zona3_ref"]).all())
    if not (dif_max < TOL_ENSAYO_OE and misma_z3):
        cambios = int((m["zona3_nuevo"] != m["zona3_ref"]).sum())
        raise ValueError(
            f"[ensayo] {tarea}: no reproduce Fase 4 v1.1 (max_dif_oe={dif_max:.3e}, cambios_zona3={cambios})"
        )
    return {"max_dif_oe": dif_max, "misma_zona3": misma_z3, "establecimientos": int(len(m))}


def _escribir_json(ruta: Path, obj: dict) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def _guardar_matrices_y_actualizar_apertura(
    *,
    trabajo: Path,
    ruta_apertura_fija: Path,
    apertura: dict,
    mort: pd.DataFrame,
    est: pd.DataFrame,
    casc: pl.DataFrame,
) -> None:
    ruta_mort = trabajo / "matriz_eval_2024_mortalidad.parquet"
    ruta_est = trabajo / "matriz_eval_2024_estadia.parquet"
    ruta_casc = trabajo / "cascada_2024.parquet"
    trabajo.mkdir(parents=True, exist_ok=True)
    mort.to_parquet(ruta_mort, index=False)
    est.to_parquet(ruta_est, index=False)
    casc.write_parquet(ruta_casc)

    registro = {k: v for k, v in apertura.items() if not str(k).startswith("_")}
    registro["estado"] = "matrices_listas"
    registro["filas"] = {
        "mortalidad": int(len(mort)),
        "estadia": int(len(est)),
    }
    registro["matrices_guardadas"] = {
        "mortalidad": {"archivo": ruta_mort.name, "sha256": sha256_archivo(ruta_mort)},
        "estadia": {"archivo": ruta_est.name, "sha256": sha256_archivo(ruta_est)},
        "cascada": {"archivo": ruta_casc.name, "sha256": sha256_archivo(ruta_casc)},
    }
    _escribir_json(trabajo / "apertura.json", registro)
    _escribir_json(ruta_apertura_fija, registro)


def _obtener_matrices_oficial(
    *,
    capas: Path,
    trabajo: Path,
    reanudar: bool,
    info_bloqueos: dict,
    ruta_apertura_fija: Path,
    avisar=print,
) -> tuple[dict[str, pd.DataFrame], pl.DataFrame]:
    """Garantiza lectura única real del desenlace de 2024:
    - Escribe el marcador fijo ``apertura_2024.json`` ANTES de llamar a ``sellado.leer_desenlace``.
    - Si ``leer_desenlace`` lanza ``SelloRoto``, borra el marcador fijo y propaga el error.
    - Justo después de leer, guarda ``<trabajo>/desenlace_2024_leido.parquet`` y su SHA-256 antes de armar la cohorte.
    - En ``--reanudar``, usa las matrices si existen; si no, las arma desde ``desenlace_2024_leido.parquet``
      verificando su huella, sin volver jamás al archivo sellado.
    """
    ruta_mort = trabajo / "matriz_eval_2024_mortalidad.parquet"
    ruta_est = trabajo / "matriz_eval_2024_estadia.parquet"
    ruta_casc = trabajo / "cascada_2024.parquet"
    ruta_des_leido = trabajo / "desenlace_2024_leido.parquet"

    if reanudar:
        ap_prev = info_bloqueos["apertura_previa"]
        if ap_prev["_origen_reanudar"] == "matrices":
            avisar("[oficial] reanudando desde las matrices guardadas en trabajo (sin leer desenlace sellado)")
            mort = datos._a_pandas(pl.read_parquet(ruta_mort))
            est = datos._a_pandas(pl.read_parquet(ruta_est))
            casc = pl.read_parquet(ruta_casc)
            return {"mortalidad": mort, "estadia": est}, casc

        avisar("[oficial] reanudando desde desenlace_2024_leido.parquet para armar cohortes (sin leer sellado)")
        des = pl.read_parquet(Path(ap_prev["_ruta_desenlace_leido"]))
        paquete = cohorte.construir_cohorte_anio(capas, 2024, des)
        mort, est, casc = paquete["mortalidad"], paquete["estadia"], paquete["cascada"]
        _guardar_matrices_y_actualizar_apertura(
            trabajo=trabajo,
            ruta_apertura_fija=ruta_apertura_fija,
            apertura=ap_prev,
            mort=mort,
            est=est,
            casc=casc,
        )
        return {"mortalidad": mort, "estadia": est}, casc

    # Lectura inicial: 1) escribir marcador fijo ANTES de llamar a sellado.leer_desenlace
    trabajo.mkdir(parents=True, exist_ok=True)
    apertura = {
        "momento_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "anio": 2024,
        "estado": "leyendo",
        "carpeta_trabajo": str(trabajo.resolve()),
        "lecturas_sellado": 1,
        "columnas_desenlace": list(cohorte.COLUMNAS_DESENLACE),
        "constancia_profesor": info_bloqueos["constancia"],
        "huellas_protocolo": info_bloqueos["huellas_protocolo"],
        "huella_comparadores_json": sha256_archivo(Path(info_bloqueos["ruta_comparadores_json"])),
        "huellas_codigo": info_bloqueos["huellas_codigo"],
    }
    _escribir_json(ruta_apertura_fija, apertura)

    # 2) Llamar a sellado.leer_desenlace; solo si lanza SelloRoto (no se leyó nada) borrar marcador
    avisar("[oficial] leyendo desenlace de 2024 UNA vez mediante sellado.leer_desenlace")
    try:
        des = sellado.leer_desenlace(
            capas / "sellado",
            2024,
            columnas=cohorte.COLUMNAS_DESENLACE,
            proposito="Fase 5 v1.0 enfoque revisado: evaluacion oficial 2024",
        )
    except sellado.SelloRoto:
        if ruta_apertura_fija.exists():
            ruta_apertura_fija.unlink()
        raise

    # 3) Guardar inmediatamente el desenlace leído y su huella ANTES de armar la cohorte
    des.write_parquet(ruta_des_leido)
    apertura["estado"] = "desenlace_leido"
    apertura["desenlace_leido"] = {
        "archivo": ruta_des_leido.name,
        "sha256": sha256_archivo(ruta_des_leido),
        "filas": int(des.height),
    }
    _escribir_json(trabajo / "apertura.json", apertura)
    _escribir_json(ruta_apertura_fija, apertura)

    # 4) Armar cohortes y guardar matrices (si falla aquí, ya quedó el marcador y el desenlace guardado)
    paquete = cohorte.construir_cohorte_anio(capas, 2024, des)
    mort: pd.DataFrame = paquete["mortalidad"]
    est: pd.DataFrame = paquete["estadia"]
    casc: pl.DataFrame = paquete["cascada"]

    _guardar_matrices_y_actualizar_apertura(
        trabajo=trabajo,
        ruta_apertura_fija=ruta_apertura_fija,
        apertura=apertura,
        mort=mort,
        est=est,
        casc=casc,
    )
    avisar(f"[oficial] apertura registrada en {ruta_apertura_fija} y {trabajo / 'apertura.json'}")
    return {"mortalidad": mort, "estadia": est}, casc


def ejecutar(
    *,
    modo: str,
    capas: Path,
    trabajo: Path,
    salidas: Path,
    congelados: Path,
    comparadores: Path | None = None,
    trabajo4: Path | None = None,
    modelos4: Path = DIR_MODELOS,
    ruta_reglas: Path | None = None,
    ruta_registro_protocolo: Path | None = None,
    ruta_registro_codigo: Path | None = None,
    ruta_constancia: Path | None = None,
    ruta_apertura_fija: Path | None = None,
    raiz_codigo: Path = RAIZ,
    raiz_protocolo: Path | None = None,
    replicas_bootstrap: int = resultados.REPLICAS_BOOTSTRAP_OFICIAL,
    reanudar: bool = False,
    avisar=print,
) -> dict:
    """Ejecuta el flujo completo en modo ``ensayo`` (2023) o ``oficial`` (2024)."""
    capas = Path(capas)
    trabajo = Path(trabajo)
    salidas = Path(salidas)
    congelados = Path(congelados)
    dir_comp = Path(comparadores) if comparadores is not None else congelados
    modelos4 = Path(modelos4)
    trabajo4 = Path(trabajo4) if trabajo4 is not None else None
    dest_salidas = salidas / "ensayo_2023" if modo == "ensayo" else salidas

    _verificar_separacion_carpetas(trabajo, dest_salidas)

    reglas = cargar_reglas(ruta_reglas)
    minimo = int(reglas.umbrales["celda_minima"])
    pares_h = datos.grupos_de_pares(capas)
    ruta_fp = modelos4 / "factores_pares.json"

    if modo == "oficial":
        if trabajo4 is None:
            raise bloqueos.BloqueoOficialError("el modo oficial requiere --trabajo4 para la estabilidad 2023 frente a 2024 (V3)")
        ruta_proto = Path(ruta_registro_protocolo) if ruta_registro_protocolo else RAIZ / "fase5_evaluacion/revisado/registro_protocolo.json"
        ruta_cod = Path(ruta_registro_codigo) if ruta_registro_codigo else RAIZ / "fase5_evaluacion/revisado/registro_codigo.json"
        ruta_const = Path(ruta_constancia) if ruta_constancia else RAIZ / "fase5_evaluacion/revisado/constancia_profesor.txt"
        ruta_ap_fija = Path(ruta_apertura_fija) if ruta_apertura_fija else bloqueos.RUTA_APERTURA_FIJA_DEFECTO

        info_bloq = bloqueos.verificar_todos_los_bloqueos(
            raiz=raiz_codigo,
            raiz_protocolo=raiz_protocolo,
            trabajo=trabajo,
            dir_congelados=congelados,
            dir_comparadores=dir_comp,
            ruta_registro_protocolo=ruta_proto,
            ruta_registro_codigo=ruta_cod,
            ruta_constancia=ruta_const,
            reanudar=reanudar,
            ruta_apertura_fija=ruta_ap_fija,
        )
        info_bloq["ruta_comparadores_json"] = dir_comp / "comparadores.json"
        info_comp = info_bloq["comparadores"]
        anio = 2024
        matrices, cascada = _obtener_matrices_oficial(
            capas=capas,
            trabajo=trabajo,
            reanudar=reanudar,
            info_bloqueos=info_bloq,
            ruta_apertura_fija=ruta_ap_fija,
            avisar=avisar,
        )
        control_cohorte = None
    elif modo == "ensayo":
        if reanudar:
            raise ValueError("--reanudar solo se usa en --modo oficial")
        if trabajo4 is None:
            raise ValueError("el modo ensayo requiere --trabajo4 para verificar que reproduce la Fase 4 v1.1")
        anio = int(reglas.particion["anio_calibracion"])
        info_comp = bloqueos.verificar_comparadores(dir_comp / "comparadores.json")
        des_2023 = pl.read_parquet(capas / "plata" / f"desenlace_{anio}.parquet", columns=cohorte.COLUMNAS_DESENLACE)
        paquete = cohorte.construir_cohorte_anio(capas, anio, des_2023)
        matrices = {"mortalidad": paquete["mortalidad"], "estadia": paquete["estadia"]}
        cascada = paquete["cascada"]
        control_cohorte = cohorte.verificar_contra_fase4(matrices, capas, anio=anio)
        avisar(f"[ensayo] cohorte {anio} verificada contra Fase 4: {control_cohorte}")
    else:
        raise ValueError(f"modo no soportado: {modo}")

    trabajo.mkdir(parents=True, exist_ok=True)
    dest_salidas.mkdir(parents=True, exist_ok=True)
    (dest_salidas / "tablas").mkdir(parents=True, exist_ok=True)

    # Guardar cascada interna y publicable (con supresión de conteos 1-9)
    cascada.write_csv(trabajo / f"cascada_interna_{anio}.csv")
    casc_pub = cohortes_f3.cascada_publicable(cascada, minimo=minimo)
    casc_pub.to_pandas().to_csv(dest_salidas / "tablas" / f"cascada_{anio}.csv", index=False)

    recal_sin_edad = joblib.load(congelados / "recalibrador_mortalidad_sin_edad.joblib") if modo == "oficial" else None

    res_tareas: dict[str, dict] = {}
    criterios_todos: list[pd.DataFrame] = []
    controles_ensayo: dict[str, dict] = {}

    for tarea in TAREAS:
        df = matrices[tarea]
        if modo == "ensayo" and trabajo4 is not None:
            ruta_oof4 = trabajo4 / f"oof_{anio}_{tarea}.parquet"
            if ruta_oof4.is_file():
                ids_f4 = pd.read_parquet(ruta_oof4, columns=["ID_EPISODIO"])["ID_EPISODIO"].tolist()
                if len(ids_f4) == len(df) and set(ids_f4) == set(df["ID_EPISODIO"].tolist()):
                    if df["ID_EPISODIO"].tolist() != ids_f4:
                        df = df.set_index("ID_EPISODIO").loc[ids_f4].reset_index()
        y = df["y"].to_numpy(dtype=np.float64)
        edad = df["EDAD_ANIOS"].to_numpy(dtype=np.float64)
        metodo = str(reglas.recalibracion[tarea])
        clase_rec = calibracion.clase_metodo(tarea, metodo)

        mod_princ, rec_princ = _cargar_modelo_y_recal_principal(modelos4, tarea)
        comps = _cargar_comparadores_tarea(dir_comp, info_comp, tarea)
        factores_fijos_t = pares_fijos.cargar_factores_fijos(ruta_fp, tarea)

        p_cruda = mod_princ.predecir(df)

        if modo == "ensayo":
            bloques = calibracion.bloques_temporales(
                df["FECHA_INGRESO"].to_numpy(),
                int(reglas.recalibracion["bloques"]),
            )
            p_antes = calibracion.fuera_de_muestra(p_cruda, y, bloques, clase_rec, edad=edad)
            e_despues, _ = orquestador.esperado_indicador(y, p_antes, reglas)

            pred_sin_edad = None
            if tarea == "mortalidad":
                p_antes_se = calibracion.fuera_de_muestra(p_cruda, y, bloques, CurvaRiesgo, edad=edad)
                e_despues_se, _ = orquestador.esperado_indicador(y, p_antes_se, reglas)
                pred_sin_edad = {"antes": p_antes_se, "despues": e_despues_se}

            pred_comps: dict[str, dict] = {}
            for var in COMPARADORES:
                p_c = comps[var]["modelo"].predecir(df)
                p_a = calibracion.fuera_de_muestra(p_c, y, bloques, clase_rec, edad=edad)
                e_d, _ = orquestador.esperado_indicador(y, p_a, reglas)
                pred_comps[var] = {"modelo": comps[var]["tipo"], "cruda": p_c, "antes": p_a, "despues": e_d}
        else:
            # MODO OFICIAL: jamás se llama a fit ni fuera_de_muestra sobre 2024; solo transformar con congelados
            p_antes = rec_princ.transformar(p_cruda, edad)
            e_despues, _ = orquestador.esperado_indicador(y, p_antes, reglas)

            pred_sin_edad = None
            if tarea == "mortalidad":
                p_antes_se = recal_sin_edad.transformar(p_cruda, edad)
                e_despues_se, _ = orquestador.esperado_indicador(y, p_antes_se, reglas)
                pred_sin_edad = {"antes": p_antes_se, "despues": e_despues_se}

            pred_comps = {}
            for var in COMPARADORES:
                p_c = comps[var]["modelo"].predecir(df)
                p_a = comps[var]["recalibrador"].transformar(p_c, edad)
                e_d, _ = orquestador.esperado_indicador(y, p_a, reglas)
                pred_comps[var] = {"modelo": comps[var]["tipo"], "cruda": p_c, "antes": p_a, "despues": e_d}

        # Tabla 2023 de Fase 4 v1.1 (para verificar ensayo y para V3 en oficial)
        tabla_2023_ref = None
        if trabajo4 is not None:
            gan = orquestador.ganador(trabajo4, tarea)
            ruta_ref_23 = trabajo4 / "hospitales" / f"hospital_2023_{tarea}_{gan}.parquet"
            tabla_2023_ref = pd.read_parquet(ruta_ref_23)

        avisar(f"[{modo}] calculando resultados de {tarea} ({anio}, {len(df):,} egresos)")
        res_t = resultados.generar_resultados_tarea(
            tarea=tarea,
            anio=anio,
            modo=modo,
            df=df,
            pred_principal={"modelo": mod_princ.tipo, "cruda": p_cruda, "antes": p_antes, "despues": e_despues},
            pred_comparadores=pred_comps,
            pred_sin_edad=pred_sin_edad,
            pares_h=pares_h,
            factores_fijos_tarea=factores_fijos_t,
            reglas=reglas,
            trabajo=trabajo,
            dir_salidas=dest_salidas,
            tabla_2023_ref=tabla_2023_ref if modo == "oficial" else None,
            replicas_bootstrap=replicas_bootstrap,
        )

        if modo == "ensayo" and trabajo4 is not None:
            gan = orquestador.ganador(trabajo4, tarea)
            ruta_ref_23 = trabajo4 / "hospitales" / f"hospital_2023_{tarea}_{gan}.parquet"
            ctrl_e = _comparar_ensayo_con_fase4(res_t["tabla_principal"], ruta_ref_23, tarea)
            controles_ensayo[tarea] = ctrl_e
            avisar(f"[ensayo] {tarea} reproduce Fase 4 v1.1 OK (max_dif_oe={ctrl_e['max_dif_oe']:.2e})")

        criterios_todos.append(res_t["criterios"])
        res_tareas[tarea] = {k: v for k, v in res_t.items() if k not in ("tabla_principal", "criterios")}
        del mod_princ, rec_princ, comps
        gc.collect()

    df_crit_all = pd.concat(criterios_todos, ignore_index=True)
    df_crit_all.to_csv(dest_salidas / "tablas" / f"criterios_{anio}.csv", index=False)

    resumen_pub = {
        "modo": modo,
        "anio": int(anio),
        "replicas_bootstrap": int(replicas_bootstrap),
        "control_cohorte_ensayo": control_cohorte,
        "controles_ensayo_fase4": controles_ensayo if modo == "ensayo" else None,
        "tareas": res_tareas,
    }
    resultados._json(resumen_pub, dest_salidas / f"resumen_{modo}_{anio}.json")

    # Control final de privacidad sobre todas las salidas públicas
    resultados.verificar_privacidad_salidas(dest_salidas, minimo=minimo)
    avisar(f"[{modo}] privacidad verificada OK en {dest_salidas}")
    return resumen_pub


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fase 5 v1.0 (enfoque revisado): evaluación 2023 (ensayo) y 2024 (oficial)")
    ap.add_argument("--modo", required=True, choices=("ensayo", "oficial"))
    ap.add_argument("--capas", type=Path, required=True, help="carpeta con las capas de la Fase 3 v1.0")
    ap.add_argument("--trabajo", type=Path, required=True, help="carpeta interna de trabajo de la Fase 5")
    ap.add_argument(
        "--salidas",
        type=Path,
        default=RAIZ / "fase5_evaluacion" / "salidas" / "revisado",
        help="carpeta de salidas públicas (ensayo escribe en <salidas>/ensayo_2023)",
    )
    ap.add_argument(
        "--congelados",
        type=Path,
        required=True,
        help="carpeta con recalibrador_mortalidad_sin_edad.joblib y comparadores congelados",
    )
    ap.add_argument(
        "--comparadores",
        type=Path,
        default=None,
        help="carpeta con comparadores.json si es distinta de --congelados",
    )
    ap.add_argument(
        "--trabajo4",
        type=Path,
        default=None,
        help="carpeta de trabajo de la Fase 4 v1.1 (para comprobar ensayo y calcular V3 en oficial)",
    )
    ap.add_argument("--modelos4", type=Path, default=DIR_MODELOS, help="carpeta de modelos congelados de Fase 4 v1.1")
    ap.add_argument("--reglas", type=Path, default=None, help="reglas_fase4.toml alternativo (solo pruebas)")
    ap.add_argument("--registro-protocolo", type=Path, default=None)
    ap.add_argument("--registro-codigo", type=Path, default=None)
    ap.add_argument("--constancia", type=Path, default=None)
    ap.add_argument("--apertura-fija", type=Path, default=None)
    ap.add_argument("--replicas-bootstrap", type=int, default=resultados.REPLICAS_BOOTSTRAP_OFICIAL)
    ap.add_argument("--reanudar", action="store_true", help="solo en modo oficial: reutiliza datos guardados sin leer sellado")
    a = ap.parse_args(argv)

    try:
        ejecutar(
            modo=a.modo,
            capas=a.capas,
            trabajo=a.trabajo,
            salidas=a.salidas,
            congelados=a.congelados,
            comparadores=a.comparadores,
            trabajo4=a.trabajo4,
            modelos4=a.modelos4,
            ruta_reglas=a.reglas,
            ruta_registro_protocolo=a.registro_protocolo,
            ruta_registro_codigo=a.registro_codigo,
            ruta_constancia=a.constancia,
            ruta_apertura_fija=a.apertura_fija,
            replicas_bootstrap=a.replicas_bootstrap,
            reanudar=a.reanudar,
        )
    except (bloqueos.BloqueoOficialError, resultados.PrivacidadError, sellado.SelloRoto, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
