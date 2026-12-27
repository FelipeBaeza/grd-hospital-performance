"""Congela los comparadores de la Fase 5 v1.0 (S2, S3, simple y LightGBM) usando solo 2019–2023.

Para cada tarea (mortalidad y estadía):
1. Entrena el modelo ganador en S2_con_nivel_cuidado y S3_sin_condicionales igual que ``etapa_sensibilidades``
   (2019–2022, sin hospitalización domiciliaria, misma semilla y parámetros).
2. Comprueba que la tabla por hospital de 2023 (recalibrada fuera de muestra) reproduce
   ``<trabajo4>/hospitales/hospital_2023_<tarea>_<variante>.parquet`` con diferencia máxima en O/E < 1e-6 y misma
   ``zona3``. Si falla cualquier control, se detiene sin guardar nada en destino.
3. Ajusta el recalibrador final con TODO 2023 (``calibracion.ajustar_final``, mismo método que el principal)
   para S2, S3, versión simple y LightGBM (estos dos últimos cargados desde ``<trabajo4>/finales/``).
4. Guarda modelos, recalibradores y ``comparadores.json`` con SHA-256 y controles. Si ``comparadores.json`` ya
   existe en destino, no sobrescribe.

No lee 2024 en ningún momento.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
for _sub in ("fase4_modelado", "fase5_evaluacion"):
    _ruta = str(RAIZ / _sub)
    if _ruta not in sys.path:
        sys.path.insert(0, _ruta)

from modelado import calibracion, candidatos, datos, orquestador, sensibilidades  # noqa: E402
from modelado.config import cargar_reglas, sha256_archivo  # noqa: E402

TAREAS = ("mortalidad", "estadia")
VARIANTES_ENTRENAR = ("S2_con_nivel_cuidado", "S3_sin_condicionales")
TOL_OE = 1e-6


class ControlComparadoresError(RuntimeError):
    """Falló el control de reproducibilidad contra la Fase 4 v1.1 o el destino ya existe."""


def _comparar_tabla_hospital(nueva: pd.DataFrame, referencia: pd.DataFrame, etiqueta: str) -> dict:
    """Comprueba mismos hospitales, misma ``zona3`` y diferencia máxima en ``oe`` < 1e-6."""
    n = nueva[["h", "oe", "zona3"]].copy()
    r = referencia[["h", "oe", "zona3"]].copy()
    n["h"] = n["h"].astype(str)
    r["h"] = r["h"].astype(str)

    if set(n["h"]) != set(r["h"]) or len(n) != len(r):
        raise ControlComparadoresError(
            f"[{etiqueta}] conjunto de hospitales distinto de Fase 4 "
            f"(nuevo={len(n)}, ref={len(r)})"
        )
    m = n.merge(r, on="h", suffixes=("_nuevo", "_ref"))
    dif_max = float(np.max(np.abs(m["oe_nuevo"].to_numpy(float) - m["oe_ref"].to_numpy(float)))) if len(m) else 0.0
    misma_zona3 = bool((m["zona3_nuevo"].astype(str) == m["zona3_ref"].astype(str)).all())
    if not (dif_max < TOL_OE and misma_zona3):
        cambios = int((m["zona3_nuevo"].astype(str) != m["zona3_ref"].astype(str)).sum())
        raise ControlComparadoresError(
            f"[{etiqueta}] control 2023 fallido: max_dif_oe={dif_max:.3e} (límite {TOL_OE:.0e}), "
            f"cambios_zona3={cambios}"
        )
    return {"max_dif_oe": dif_max, "misma_zona3": misma_zona3, "n_hospitales": int(len(m))}


def _ruta_ref_hospital(trabajo4: Path, tarea: str, variante: str, tipo_simple: str) -> Path:
    cand = trabajo4 / "hospitales" / f"hospital_2023_{tarea}_{variante}.parquet"
    if cand.is_file():
        return cand
    if variante == "simple":
        alt = trabajo4 / "hospitales" / f"hospital_2023_{tarea}_{tipo_simple}.parquet"
        if alt.is_file():
            return alt
    raise FileNotFoundError(f"no existe la tabla de referencia de Fase 4: {cand}")


def congelar_comparadores(
    capas: Path | str,
    trabajo4: Path | str,
    destino: Path | str,
    ruta_reglas: Path | str | None = None,
    avisar=print,
) -> dict:
    """Ejecuta el entrenamiento/control de S2 y S3, recalibración final 2023 de los 4 comparadores y guardado."""
    capas, trabajo4, destino = Path(capas), Path(trabajo4), Path(destino)
    ruta_json = destino / "comparadores.json"
    if ruta_json.exists():
        raise ControlComparadoresError(f"ya existe {ruta_json}; no se sobrescribe")

    reglas = cargar_reglas(ruta_reglas)
    semilla = int(reglas.semilla["maestra"])
    n_hilos = int(reglas.modelos["n_hilos"])
    anio_cal = int(reglas.particion["anio_calibracion"])
    anios = [*reglas.particion["anios_entrenamiento"], anio_cal]
    pares_h = datos.grupos_de_pares(capas)
    variantes = sensibilidades.definir(reglas)

    # Acumulamos en memoria todos los artefactos y solo escribimos si pasan TODOS los controles.
    pendientes: dict[str, dict[str, dict]] = {t: {} for t in TAREAS}

    for tarea in TAREAS:
        gan = orquestador.ganador(trabajo4, tarea)
        simple, _ = orquestador.tipos(tarea)
        metodo = str(reglas.recalibracion[tarea])
        incluir_hd = orquestador._incluir_hd_principal(tarea, reglas)
        params_gan = orquestador._params_candidato(tarea, gan, reglas)

        base = datos.cargar_matriz(capas, tarea, incluir_hd=incluir_hd)
        datos.verificar_sin_2024(base)

        # 1 y 2. S2 y S3: entrenar y controlar contra hospital_2023_<tarea>_<variante>.parquet
        for nombre in VARIANTES_ENTRENAR:
            v = variantes[nombre]
            df = sensibilidades.preparar(v, tarea, capas, base, anios, incluir_hd_principal=incluir_hd)
            datos.verificar_sin_2024(df)
            ent = sensibilidades.mascara_entrenamiento(v, df, reglas)
            avisar(f"[comparadores] {tarea}/{nombre}: entrenando {gan} con {int(ent.sum()):,} filas (2019-2022)")
            modelo = candidatos.entrenar(gan, tarea, df[ent], params_gan, semilla, n_hilos=n_hilos, cols=v.cols)
            c = df[df["ANIO_EGRESO"].to_numpy() == anio_cal].reset_index(drop=True)
            pred_c = modelo.predecir(c)
            tabla, _, _, _, _ = orquestador._indicador_variante(tarea, c, pred_c, metodo, capas, reglas, pares_h)
            ref = pd.read_parquet(_ruta_ref_hospital(trabajo4, tarea, nombre, simple))
            ctrl = _comparar_tabla_hospital(tabla, ref, f"{tarea}/{nombre}")
            avisar(f"[comparadores] {tarea}/{nombre}: control OK (max_dif_oe={ctrl['max_dif_oe']:.2e})")

            y_c = c["y"].to_numpy(float)
            edad_c = c["EDAD_ANIOS"].to_numpy(float)
            anios_c = c["ANIO_EGRESO"].to_numpy()
            recal = calibracion.ajustar_final(tarea, metodo, pred_c, y_c, anios_c, anio_cal, edad=edad_c)
            convergio = bool(getattr(recal, "convergio_", True))
            if not convergio:
                raise ControlComparadoresError(f"[{tarea}/{nombre}] el recalibrador final no convergió")
            q_cal = recal.transformar(pred_c, edad_c)
            ctrl["oe_ajuste_2023"] = float(y_c.sum() / q_cal.sum())
            ctrl["convergio"] = convergio
            ctrl["filas_calibracion"] = int(len(c))
            ctrl["filas_entrenamiento"] = int(ent.sum())

            pendientes[tarea][nombre] = {
                "tipo_modelo": gan,
                "metodo_recalibracion": metodo,
                "modelo_obj": modelo,
                "modelo_origen": None,
                "recal_obj": recal,
                "control_2023": ctrl,
            }
            del df, c, pred_c
            gc.collect()

        # 3. simple y lightgbm: cargar modelo existente desde trabajo4/finales y ajustar recalibrador final 2023
        c_base = base[base["ANIO_EGRESO"].to_numpy() == anio_cal].reset_index(drop=True)
        y_base = c_base["y"].to_numpy(float)
        edad_base = c_base["EDAD_ANIOS"].to_numpy(float)
        anios_base = c_base["ANIO_EGRESO"].to_numpy()

        for clave_comp, tipo_arch in (("simple", simple), ("lightgbm", "lightgbm")):
            ruta_mod_orig = trabajo4 / "finales" / f"{tarea}_{tipo_arch}.joblib"
            if not ruta_mod_orig.is_file():
                raise FileNotFoundError(f"no existe el modelo en Fase 4: {ruta_mod_orig}")
            avisar(f"[comparadores] {tarea}/{clave_comp}: cargando {ruta_mod_orig.name} y ajustando recalibrador 2023")
            modelo = joblib.load(ruta_mod_orig)
            pred_c = modelo.predecir(c_base)
            tabla, _, _, _, _ = orquestador._indicador_variante(tarea, c_base, pred_c, metodo, capas, reglas, pares_h)
            ref = pd.read_parquet(_ruta_ref_hospital(trabajo4, tarea, clave_comp, simple))
            ctrl = _comparar_tabla_hospital(tabla, ref, f"{tarea}/{clave_comp}")
            avisar(f"[comparadores] {tarea}/{clave_comp}: control OK (max_dif_oe={ctrl['max_dif_oe']:.2e})")

            recal = calibracion.ajustar_final(tarea, metodo, pred_c, y_base, anios_base, anio_cal, edad=edad_base)
            convergio = bool(getattr(recal, "convergio_", True))
            if not convergio:
                raise ControlComparadoresError(f"[{tarea}/{clave_comp}] el recalibrador final no convergió")
            q_cal = recal.transformar(pred_c, edad_base)
            ctrl["oe_ajuste_2023"] = float(y_base.sum() / q_cal.sum())
            ctrl["convergio"] = convergio
            ctrl["filas_calibracion"] = int(len(c_base))

            pendientes[tarea][clave_comp] = {
                "tipo_modelo": tipo_arch,
                "metodo_recalibracion": metodo,
                "modelo_obj": None,
                "modelo_origen": ruta_mod_orig,
                "recal_obj": recal,
                "control_2023": ctrl,
            }
            del modelo, pred_c
            gc.collect()

        del base, c_base
        gc.collect()

    # 4. Todos los controles pasaron: ahora escribimos los archivos y comparadores.json
    destino.mkdir(parents=True, exist_ok=True)
    info_tareas: dict[str, dict] = {t: {} for t in TAREAS}
    mapa_sha: dict[str, str] = {}

    for tarea in TAREAS:
        for clave, item in pendientes[tarea].items():
            nom_mod = f"{tarea}_{clave}_modelo.joblib"
            nom_rec = f"{tarea}_{clave}_recalibrador.joblib"
            ruta_mod = destino / nom_mod
            ruta_rec = destino / nom_rec

            if item["modelo_origen"] is not None:
                shutil.copy2(item["modelo_origen"], ruta_mod)
            else:
                joblib.dump(item["modelo_obj"], ruta_mod)
            joblib.dump(item["recal_obj"], ruta_rec)

            sha_mod = sha256_archivo(ruta_mod)
            sha_rec = sha256_archivo(ruta_rec)
            mapa_sha[nom_mod] = sha_mod
            mapa_sha[nom_rec] = sha_rec

            info_tareas[tarea][clave] = {
                "tipo_modelo": item["tipo_modelo"],
                "metodo_recalibracion": item["metodo_recalibracion"],
                "modelo": nom_mod,
                "sha256_modelo": sha_mod,
                "recalibrador": nom_rec,
                "sha256_recalibrador": sha_rec,
                "control_2023": item["control_2023"],
            }

    registro = {
        "fecha_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lee_2024": False,
        "anio_calibracion": anio_cal,
        "huella_reglas": reglas.huella(),
        "tareas": info_tareas,
        "sha256": mapa_sha,
    }
    ruta_json.write_text(json.dumps(registro, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    avisar(f"[comparadores] congelados en {destino} ({len(mapa_sha)} archivos + comparadores.json)")
    return registro


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Congela los comparadores S2, S3, simple y LightGBM (solo 2019–2023)")
    ap.add_argument("--capas", type=Path, required=True, help="carpeta con las capas de la Fase 3 v1.0")
    ap.add_argument("--trabajo4", type=Path, required=True, help="carpeta de trabajo de la Fase 4 v1.1")
    ap.add_argument("--destino", type=Path, required=True, help="carpeta donde se guardan los comparadores congelados")
    ap.add_argument("--reglas", type=Path, default=None, help="reglas_fase4.toml alternativo (solo para pruebas)")
    a = ap.parse_args(argv)
    try:
        congelar_comparadores(a.capas, a.trabajo4, a.destino, ruta_reglas=a.reglas)
    except ControlComparadoresError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
