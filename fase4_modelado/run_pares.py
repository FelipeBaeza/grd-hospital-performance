"""Ejecuta la lectura por grupo de pares del indicador por hospital (Enmienda E-pares, Fase 4 v1.1).

Lee únicamente el trabajo de la Fase 4 v1.1 (2022 y 2023), sin reentrenar modelos y sin modificar las tablas del embudo nacional.
Escribe:
  - en ``--trabajo/pares/``: tablas por hospital con código DEIS (uso interno);
  - en ``--salidas/tablas/``: agregados anónimos con prefijo ``pares_`` y ``pares_resumen.md`` que pasan el escáner de privacidad;
  - en ``--modelos/factores_pares.json``: factores de 2023 con IC 95 % para aplicarlos fijos en el año de prueba.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from modelado import indicador, pares, privacidad, verificacion  # noqa: E402
from modelado.candidatos import SIMPLE  # noqa: E402
from modelado.config import DIR_MODELOS, DIR_SALIDAS, RAIZ_PROYECTO, cargar_reglas, sha256_archivo  # noqa: E402

TAREAS = ("mortalidad", "estadia")
ZONAS3 = ("bajo", "dentro", "sobre")


def pico_ram_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _grupos_pares_hasta_2023(capas: Path) -> pd.DataFrame:
    """Lee cod_hospital y grupo_pares desde hospital_anio.parquet filtrando estrictamente anio <= 2023."""
    ha = (
        pl.read_parquet(capas / "oro" / "hospital_anio.parquet", columns=["anio", "cod_hospital", "grupo_pares"])
        .filter(pl.col("anio") <= 2023)
    )
    if ha.height == 0 or int(ha["anio"].max()) > 2023:
        raise RuntimeError("Se detectaron filas fuera del rango permitido en hospital_anio.parquet")
    df = ha.select(["cod_hospital", "grupo_pares"]).unique("cod_hospital").rename({"cod_hospital": "COD_HOSPITAL"}).to_pandas()
    df["COD_HOSPITAL"] = df["COD_HOSPITAL"].astype(str)
    return df


def _ganador(trabajo: Path, tarea: str) -> str:
    el = json.loads((trabajo / f"eleccion_{tarea}.json").read_text(encoding="utf8"))
    g = el["regla"].get("ganador")
    if not g:
        raise RuntimeError(f"La elección de {tarea} no tiene ganador automático (estado={el['regla'].get('estado')})")
    return str(g)


def _dispersion_oof(trabajo: Path, tarea: str, candidato: str) -> float:
    col = f"esperado_{candidato}"
    oof = pd.read_parquet(trabajo / f"oof_2023_{tarea}.parquet", columns=["y", col])
    return indicador.dispersion(tarea, oof["y"].to_numpy(float), oof[col].to_numpy(float))


def _disp_variante(trabajo: Path, tarea: str, nombre: str, tabla: pd.DataFrame, z_alerta: float, disp_princ: float, disp_simple: float) -> float:
    if tarea == "mortalidad":
        return 1.0
    if nombre == "principal":
        return disp_princ
    if nombre in ("simple", SIMPLE[tarea]):
        return disp_simple
    return pares.recuperar_disp_tau2(tabla, z_alerta)[0]


def _tabla_2022(trabajo: Path, tarea: str, modelo: str, df_pares: pd.DataFrame, ind: dict) -> tuple[pd.DataFrame, float, float]:
    col = f"pred_{modelo}"
    p22 = pd.read_parquet(trabajo / f"pred_2022_{tarea}.parquet", columns=["COD_HOSPITAL", "y", col])
    y22 = p22["y"].to_numpy(float)
    e22, factor = indicador.reescalar(y22, p22[col].to_numpy(float))
    disp22 = indicador.dispersion(tarea, y22, e22)
    t22, _ = indicador.tabla_hospital(p22["COD_HOSPITAL"].astype(str).to_numpy(), y22, e22, tarea, ind, df_pares)
    return t22, float(disp22), float(factor)


def _variantes_sensibilidad(reglas, tarea: str) -> list[str]:
    solo_m = set(reglas.sensibilidades["solo_mortalidad"])
    return [v for v in reglas.sensibilidades["variantes"] if tarea == "mortalidad" or v not in solo_m]


def ejecutar(trabajo: Path, capas: Path, salidas: Path, modelos: Path = DIR_MODELOS, reglas_ruta: Path | str | None = None) -> dict:
    reglas = cargar_reglas(reglas_ruta)
    contrato = json.loads((trabajo / "contrato.json").read_text(encoding="utf8"))
    if contrato.get("huella_reglas") != reglas.huella():
        raise SystemExit(
            f"[pares] el trabajo {trabajo} no coincide con la huella de reglas v1.1 "
            f"({contrato.get('huella_reglas')} != {reglas.huella()}). Deteniendo sin escribir."
        )

    enm = pares.cargar_enmienda()
    ind = dict(reglas.indicador)
    ind["grupos_embudo"] = list(enm["pares"]["grupos"])
    excluir_rob = set(enm["pares"]["excluir_robustez"])
    boot_reps = int(enm["pares"].get("replicas_bootstrap", pares.BOOT_REPLICAS_DEFECTO))
    boot_sem = int(enm["pares"].get("semilla_bootstrap", pares.BOOT_SEMILLA_DEFECTO))
    u = reglas.umbrales
    el_cfg = reglas.eleccion

    dir_hosp = trabajo / "hospitales"
    dir_int = trabajo / "pares"
    dir_tab = salidas / "tablas"
    dir_int.mkdir(parents=True, exist_ok=True)
    dir_tab.mkdir(parents=True, exist_ok=True)

    df_pares = _grupos_pares_hasta_2023(capas)

    filas_factores: list[dict] = []
    filas_cruzada: list[dict] = []
    filas_v1: list[dict] = []
    filas_v2: list[dict] = []
    filas_v3: list[dict] = []
    filas_v4: list[dict] = []
    filas_rob: list[dict] = []
    factores_json_tareas: dict[str, dict] = {}
    validacion: dict[str, dict] = {}

    for tarea in TAREAS:
        principal = _ganador(trabajo, tarea)
        simple = SIMPLE[tarea]
        disp_princ = _dispersion_oof(trabajo, tarea, principal)
        disp_simple = _dispersion_oof(trabajo, tarea, simple)

        t_orig = pd.read_parquet(dir_hosp / f"hospital_2023_{tarea}_{principal}.parquet").copy()
        t_orig["h"] = t_orig["h"].astype(str)
        t_par, res_par = pares.embudo_pares(t_orig, disp_princ, ind, tarea=tarea)
        fac_ic = pares.factores_grupo_con_ic(t_orig, ind["grupos_embudo"], replicas=boot_reps, semilla=boot_sem)

        factores_json_tareas[tarea] = {
            "modelo": principal,
            "recalibrador": reglas.recalibracion[tarea],
            "factores": fac_ic,
        }

        for g, fac in res_par["factores_grupo"].items():
            sub_g = t_orig[t_orig["grupo_pares"] == g]
            ic_g = fac_ic.get(g, {})
            filas_factores.append({
                "tarea": tarea,
                "modelo": principal,
                "grupo_pares": g,
                "establecimientos_grupo": int(len(sub_g)),
                "factor_grupo": float(fac),
                "factor_ic95_inf": float(ic_g.get("ic95_inf", float("nan"))),
                "factor_ic95_sup": float(ic_g.get("ic95_sup", float("nan"))),
                "dispersion": res_par["dispersion"],
                "tau2_original": res_par["tau2_original"],
                "tau2_pares": res_par["tau2_pares"],
                "establecimientos_elegibles": res_par["n_elegibles"],
                "fuera_95_original": res_par["fuera_95_original"],
                "pct_fuera_95_original": res_par["pct_fuera_95_original"],
                "fuera_95_pares": res_par["fuera_95_pares"],
                "pct_fuera_95_pares": res_par["pct_fuera_95_pares"],
            })

        cruce = t_orig[["h", "zona3"]].merge(t_par[["h", "zona3"]], on="h", suffixes=("_orig", "_par"))
        tot_h = len(cruce)
        for zo in ZONAS3:
            for zp in ZONAS3:
                cnt = int(((cruce["zona3_orig"] == zo) & (cruce["zona3_par"] == zp)).sum())
                if cnt > 0:
                    filas_cruzada.append({
                        "tarea": tarea,
                        "zona_original": zo,
                        "zona_pares": zp,
                        "establecimientos": cnt,
                        "proporcion": float(cnt / tot_h),
                    })

        vs, dups = pares.versiones_distintas(dir_hosp, tarea, principal=principal, excluir=excluir_rob)
        n_vers = len(vs)
        orden_h = t_orig["h"].tolist()
        marc_orig = pd.Series(0, index=orden_h, dtype=int)
        marc_par = pd.Series(0, index=orden_h, dtype=int)
        for v, tv in vs.items():
            dv = _disp_variante(trabajo, tarea, v, tv, ind["z_alerta"], disp_princ, disp_simple)
            tv_par, _ = pares.embudo_pares(tv, dv, ind, tarea=tarea)
            z_o = tv.set_index("h")["zona3"].reindex(orden_h)
            z_p = tv_par.set_index("h")["zona3"].reindex(orden_h)
            marc_orig += (z_o != "dentro").astype(int)
            marc_par += (z_p != "dentro").astype(int)

        frac_o = marc_orig / n_vers
        frac_p = marc_par / n_vers
        filas_rob.append({
            "tarea": tarea,
            "versiones_distintas": n_vers,
            "duplicados_omitidos": "; ".join(dups),
            "establecimientos_100_original": int((frac_o >= 1.0 - 1e-12).sum()),
            "establecimientos_ge85_original": int((frac_o >= 0.85).sum()),
            "establecimientos_gt50_original": int((frac_o > 0.50).sum()),
            "establecimientos_100_pares": int((frac_p >= 1.0 - 1e-12).sum()),
            "establecimientos_ge85_pares": int((frac_p >= 0.85).sum()),
            "establecimientos_gt50_pares": int((frac_p > 0.50).sum()),
        })

        interno = t_orig[["h", "grupo_pares", "n_egresos", "observado", "esperado", "oe", "zona", "zona3"]].rename(
            columns={"esperado": "esperado_original", "oe": "oe_original", "zona": "zona_original", "zona3": "zona3_original"}
        ).merge(
            t_par[["h", "factor_grupo", "esperado", "oe", "lim_inf_95", "lim_sup_95", "lim_inf_998", "lim_sup_998", "ic_inf", "ic_sup", "zona", "zona3"]].rename(
                columns={
                    "esperado": "esperado_pares",
                    "oe": "oe_pares",
                    "lim_inf_95": "lim_inf_95_pares",
                    "lim_sup_95": "lim_sup_95_pares",
                    "lim_inf_998": "lim_inf_998_pares",
                    "lim_sup_998": "lim_sup_998_pares",
                    "ic_inf": "ic_inf_pares",
                    "ic_sup": "ic_sup_pares",
                    "zona": "zona_pares",
                    "zona3": "zona3_pares",
                }
            ),
            on="h",
            how="inner",
        )
        interno["veces_marcado_original"] = interno["h"].map(marc_orig).astype(int)
        interno["veces_marcado_pares"] = interno["h"].map(marc_par).astype(int)
        interno["versiones_distintas"] = n_vers
        interno["fraccion_marcado_original"] = interno["veces_marcado_original"] / n_vers
        interno["fraccion_marcado_pares"] = interno["veces_marcado_pares"] / n_vers
        interno.to_parquet(dir_int / f"pares_hospital_2023_{tarea}.parquet", index=False)
        interno.to_csv(dir_int / f"pares_hospital_2023_{tarea}.csv", index=False)

        # V1: concordancia del modelo principal con LightGBM (y con simple si existe)
        ruta_lgb = dir_hosp / f"hospital_2023_{tarea}_lightgbm.parquet"
        comp_v1_nom = "lightgbm" if ruta_lgb.exists() else simple
        t_v1_orig = pd.read_parquet(ruta_lgb if ruta_lgb.exists() else (dir_hosp / f"hospital_2023_{tarea}_{simple}.parquet")).copy()
        t_v1_orig["h"] = t_v1_orig["h"].astype(str)
        d_v1 = _disp_variante(trabajo, tarea, comp_v1_nom, t_v1_orig, ind["z_alerta"], disp_princ, disp_simple)
        t_v1_par, _ = pares.embudo_pares(t_v1_orig, d_v1, ind, tarea=tarea)
        c_v1_o = indicador.concordancia(t_orig, t_v1_orig)
        c_v1_p = indicador.concordancia(t_par, t_v1_par)
        filas_v1.append({
            "tarea": tarea,
            "modelo_principal": principal,
            "modelo_comparado": comp_v1_nom,
            "establecimientos": c_v1_p["hospitales"],
            "kappa_original": c_v1_o["kappa"],
            "kappa_pares": c_v1_p["kappa"],
            "rho_original": c_v1_o["rho"],
            "rho_pares": c_v1_p["rho"],
            "cambian_zona_original": c_v1_o["cambian_zona"],
            "cambian_zona_pares": c_v1_p["cambian_zona"],
            "umbral_v1": u["v1_kappa_min"],
            "cumple_v1_original": bool(c_v1_o["kappa"] >= u["v1_kappa_min"]),
            "cumple_v1_pares": bool(c_v1_p["kappa"] >= u["v1_kappa_min"]),
        })

        # V2: sensibilidades registradas en reglas_fase4.toml
        for var in _variantes_sensibilidad(reglas, tarea):
            ruta_v = dir_hosp / f"hospital_2023_{tarea}_{var}.parquet"
            if not ruta_v.exists():
                continue
            t_var_orig = pd.read_parquet(ruta_v).copy()
            t_var_orig["h"] = t_var_orig["h"].astype(str)
            d_var = _disp_variante(trabajo, tarea, var, t_var_orig, ind["z_alerta"], disp_princ, disp_simple)
            t_var_par, _ = pares.embudo_pares(t_var_orig, d_var, ind, tarea=tarea)
            co = indicador.concordancia(t_orig, t_var_orig)
            cp = indicador.concordancia(t_par, t_var_par)
            ok_o = bool(co["kappa"] >= u["v2_kappa_min"] and (np.isnan(co["fraccion_siguen_marcados"]) or co["fraccion_siguen_marcados"] >= u["v2_marcados_min"]))
            ok_p = bool(cp["kappa"] >= u["v2_kappa_min"] and (np.isnan(cp["fraccion_siguen_marcados"]) or cp["fraccion_siguen_marcados"] >= u["v2_marcados_min"]))
            filas_v2.append({
                "tarea": tarea,
                "variante": var,
                "incluida_en_robustez": var not in excluir_rob,
                "establecimientos": cp["hospitales"],
                "kappa_original": co["kappa"],
                "kappa_pares": cp["kappa"],
                "fraccion_siguen_marcados_original": co["fraccion_siguen_marcados"],
                "fraccion_siguen_marcados_pares": cp["fraccion_siguen_marcados"],
                "cambian_zona_original": co["cambian_zona"],
                "cambian_zona_pares": cp["cambian_zona"],
                "rho_original": co["rho"],
                "rho_pares": cp["rho"],
                "cumple_v2_original": ok_o,
                "cumple_v2_pares": ok_p,
            })

        # V3: estabilidad temporal 2022 -> 2023
        t22_orig, disp22, factor22 = _tabla_2022(trabajo, tarea, principal, df_pares, ind)
        t22_par, _ = pares.embudo_pares(t22_orig, disp22, ind, tarea=tarea)
        t22_par.to_parquet(dir_int / f"pares_hospital_2022_{tarea}.parquet", index=False)
        c_v3_o = indicador.concordancia(t22_orig, t_orig)
        c_v3_p = indicador.concordancia(t22_par, t_par)
        filas_v3.append({
            "tarea": tarea,
            "establecimientos_comunes": c_v3_p["hospitales"],
            "factor_anual_2022": factor22,
            "rho_original": c_v3_o["rho"],
            "rho_pares": c_v3_p["rho"],
            "kappa_original": c_v3_o["kappa"],
            "kappa_pares": c_v3_p["kappa"],
            "cambian_zona_original": c_v3_o["cambian_zona"],
            "cambian_zona_pares": c_v3_p["cambian_zona"],
            "fraccion_siguen_marcados_original": c_v3_o["fraccion_siguen_marcados"],
            "fraccion_siguen_marcados_pares": c_v3_p["fraccion_siguen_marcados"],
            "umbral_v3": u["v3_rho_min"],
            "cumple_v3_original": bool(c_v3_o["rho"] >= u["v3_rho_min"]),
            "cumple_v3_pares": bool(c_v3_p["rho"] >= u["v3_rho_min"]),
        })

        # V4: brecha entre grupos reportada explícitamente
        g_orig = t_orig.groupby("grupo_pares", sort=True).agg(
            establecimientos=("h", "nunique"),
            egresos=("n_egresos", "sum"),
            observado=("observado", "sum"),
            esperado_original=("esperado", "sum"),
        ).reset_index()
        g_par = t_par.groupby("grupo_pares", sort=True).agg(esperado_pares=("esperado", "sum")).reset_index()
        g_v4 = g_orig.merge(g_par, on="grupo_pares")
        g_v4["oe_original_brecha"] = g_v4["observado"] / g_v4["esperado_original"]
        g_v4["factor_grupo"] = g_v4["grupo_pares"].map(res_par["factores_grupo"])
        g_v4["oe_pares"] = g_v4["observado"] / g_v4["esperado_pares"]
        g_v4["cumple_v4_original"] = (g_v4["oe_original_brecha"] >= el_cfg["v4_min"]) & (g_v4["oe_original_brecha"] <= el_cfg["v4_max"])
        g_v4.insert(0, "tarea", tarea)
        filas_v4.extend(g_v4.to_dict("records"))

        validacion[tarea] = {
            "factores_grupo": fac_ic,
            "tau2_original": res_par["tau2_original"],
            "tau2_pares": res_par["tau2_pares"],
            "fuera_95_original": res_par["fuera_95_original"],
            "fuera_95_pares": res_par["fuera_95_pares"],
        }

    df_fac = pd.DataFrame(filas_factores)
    df_cru = pd.DataFrame(filas_cruzada)
    df_v1 = pd.DataFrame(filas_v1)
    df_v2 = pd.DataFrame(filas_v2)
    df_v3 = pd.DataFrame(filas_v3)
    df_v4 = pd.DataFrame(filas_v4)
    df_rob = pd.DataFrame(filas_rob)

    df_fac.to_csv(dir_tab / "pares_factores_tau2_2023.csv", index=False)
    df_cru.to_csv(dir_tab / "pares_cruzada_zonas_2023.csv", index=False)
    df_v1.to_csv(dir_tab / "pares_v1_concordancia_simple_2023.csv", index=False)
    df_v2.to_csv(dir_tab / "pares_v2_sensibilidades_2023.csv", index=False)
    df_v3.to_csv(dir_tab / "pares_v3_estabilidad_anual.csv", index=False)
    df_v4_pub, _ = privacidad.suprimir_tabla_conteos(df_v4, "observado", ("oe_original_brecha", "oe_pares"), u["celda_minima"])
    df_v4_pub.to_csv(dir_tab / "pares_v4_brecha_grupos_2023.csv", index=False)
    df_rob.to_csv(dir_tab / "pares_robustez_resumen_2023.csv", index=False)

    _escribir_resumen(dir_tab / "pares_resumen.md", df_fac, df_cru, df_v1, df_v2, df_v3, df_v4_pub, df_rob)

    # Guardar modelos/factores_pares.json y actualizar su huella en manifiesto.json si existe
    ruta_fp = pares.escribir_factores_pares(modelos / "factores_pares.json", factores_json_tareas, reglas)
    ruta_man = modelos / "manifiesto.json"
    if ruta_man.exists():
        man = json.loads(ruta_man.read_text(encoding="utf8"))
        man.setdefault("archivos", {})["pares"] = {
            "factores_pares": {"ruta": str(ruta_fp.relative_to(modelos)), "sha256": sha256_archivo(ruta_fp)}
        }
        ruta_man.write_text(json.dumps(man, indent=1, ensure_ascii=False, default=str), encoding="utf8")

    hallazgos = privacidad.escanear_carpeta(salidas, u["celda_minima"], excluir_archivos=verificacion.EXCLUIR_PRIVACIDAD)
    ident = verificacion.columnas_identificadoras(salidas)
    if hallazgos or ident:
        raise RuntimeError(f"Fallo de privacidad en salidas: hallazgos={hallazgos}, identificadoras={ident}")

    return {"validacion": validacion, "factores_pares": str(ruta_fp), "hallazgos_privacidad": hallazgos, "columnas_identificadoras": ident, "pico_ram_mb": pico_ram_mb()}


def _escribir_resumen(
    ruta: Path,
    df_fac: pd.DataFrame,
    df_cru: pd.DataFrame,
    df_v1: pd.DataFrame,
    df_v2: pd.DataFrame,
    df_v3: pd.DataFrame,
    df_v4: pd.DataFrame,
    df_rob: pd.DataFrame,
) -> None:
    lineas = [
        "# Lectura por grupo de pares del indicador por hospital (Enmienda E-pares, Fase 4 v1.1)",
        "",
        "El resultado original del embudo nacional se conserva íntegro y se presenta junto a la lectura por pares.",
        "Los factores de 2023 se guardan en `modelos/factores_pares.json` para aplicarlos fijos en el año de prueba.",
        "",
        "## Factores de grupo (con IC 95 % por remuestreo de hospitales), tau2 y fuera del 95 % (2023)",
        "",
        df_fac[[
            "tarea", "grupo_pares", "establecimientos_grupo", "factor_grupo", "factor_ic95_inf", "factor_ic95_sup",
            "tau2_original", "tau2_pares", "fuera_95_original", "fuera_95_pares", "pct_fuera_95_pares",
        ]].round(4).to_markdown(index=False),
        "",
        "## Cambios de zona: embudo original frente a lectura por pares (2023)",
        "",
        df_cru.round(4).to_markdown(index=False),
        "",
        "## Criterios V1, V3 y V4 (original frente a lectura por pares)",
        "",
        "### V1 — Concordancia del modelo principal con el modelo comparado (umbral kappa >= 0,60)",
        "",
        df_v1[[
            "tarea", "modelo_comparado", "kappa_original", "kappa_pares", "rho_original", "rho_pares",
            "cambian_zona_original", "cambian_zona_pares", "cumple_v1_original", "cumple_v1_pares",
        ]].round(4).to_markdown(index=False),
        "",
        "### V3 — Estabilidad anual entre 2022 y 2023 (umbral Spearman >= 0,70)",
        "",
        df_v3[[
            "tarea", "establecimientos_comunes", "rho_original", "rho_pares", "kappa_original", "kappa_pares",
            "cambian_zona_original", "cambian_zona_pares", "cumple_v3_original", "cumple_v3_pares",
        ]].round(4).to_markdown(index=False),
        "",
        "### V4 — Brecha entre grupos de pares reportada explícitamente (2023)",
        "",
        df_v4[[
            "tarea", "grupo_pares", "establecimientos", "egresos", "oe_original_brecha", "oe_pares", "cumple_v4_original",
        ]].round(4).to_markdown(index=False),
        "",
        "## V2 — Sensibilidades en 2023 (original frente a lectura por pares)",
        "",
        df_v2[[
            "tarea", "variante", "incluida_en_robustez", "kappa_original", "kappa_pares",
            "fraccion_siguen_marcados_original", "fraccion_siguen_marcados_pares", "cumple_v2_original", "cumple_v2_pares",
        ]].round(4).to_markdown(index=False) if len(df_v2) else "_Sin variantes de sensibilidad._",
        "",
        "## Robustez entre versiones distintas de 2023 (excluye duplicados y prueba de esfuerzo)",
        "",
        df_rob.to_markdown(index=False),
        "",
    ]
    ruta.write_text("\n".join(lineas), encoding="utf8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Enmienda E-pares: lectura por grupo de pares del indicador por hospital (Fase 4 v1.1).")
    ap.add_argument("--trabajo", type=Path, default=Path.home() / "tesis_trabajo/fase4_v11")
    ap.add_argument("--capas", type=Path, default=RAIZ_PROYECTO.parent / "capas_fase3")
    ap.add_argument("--salidas", type=Path, default=DIR_SALIDAS)
    ap.add_argument("--modelos", type=Path, default=DIR_MODELOS)
    ap.add_argument("--reglas", default=None)
    a = ap.parse_args(argv)
    res = ejecutar(a.trabajo, a.capas, a.salidas, a.modelos, a.reglas)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
