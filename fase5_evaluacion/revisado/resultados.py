"""Cálculo de resultados, criterios y publicación con privacidad para la Fase 5 v1.0 (enfoque revisado).

Reutiliza las funciones de ``fase4_modelado/modelado/`` (``indicador``, ``calibracion``, ``metricas``,
``privacidad``, ``orquestador._construir_subgrupos_2023``, ``orquestador._fila_oe_subgrupo``,
``orquestador.concordancia_extendida``, ``orquestador.grupos_para_salidas``) y ``pares_fijos.embudo_pares_fijos``.
"""
from __future__ import annotations

import csv as csv_mod
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
for _sub in ("fase4_modelado", "fase5_evaluacion"):
    _ruta = str(RAIZ / _sub)
    if _ruta not in sys.path:
        sys.path.insert(0, _ruta)

from modelado import indicador, metricas, orquestador, privacidad  # noqa: E402
from revisado import pares_fijos  # noqa: E402

MARCA_DECISION = "su situación depende de esta decisión"
ORDEN_ZONAS3 = ("bajo", "dentro", "sobre")
DOS_TERCIOS = 2.0 / 3.0
TOL_BORDE = 1e-12
REPLICAS_BOOTSTRAP_OFICIAL = 2000

COLS_PROHIBIDAS_PUBLICO = frozenset({"h", "cod_hospital", "COD_HOSPITAL"})


class PrivacidadError(RuntimeError):
    """Se detectó una fuga de privacidad o celda pequeña en las salidas públicas."""


def _csv(df: pd.DataFrame, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=False)


def _json(obj, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=orquestador._a_json) + "\n", encoding="utf8")


# -------------------------------------------------------------------------------------- mapa anónimo
def _orden_codigo_anon(serie: pd.Series) -> pd.Series:
    """Clave numérica para ordenar etiquetas ``H01``, ``H02``, ..., ``H100`` correctamente."""
    return serie.astype(str).str.slice(1).astype(int)


def mapa_anonimo_establecimientos(tabla_principal: pd.DataFrame, ruta_mapa: Path) -> pd.DataFrame:
    """Numeración anónima ``H01..H<N>`` ordenada por O/E ascendente (desempate por código ``h``), nunca por volumen.

    Al crearse en mortalidad, ordena por O/E de mortalidad ascendente. Al llamarse luego en estadía (u otra tabla),
    conserva los códigos ya asignados y agrega al final los hospitales que falten ordenados por su O/E ascendente.
    Se persiste en ``trabajo/hospitales/`` (uso interno).
    """
    ruta_mapa = Path(ruta_mapa)
    actual = tabla_principal[["h", "oe"]].copy()
    actual["h"] = actual["h"].astype(str)
    actual["oe"] = actual["oe"].astype(float)
    actual = actual.drop_duplicates(subset=["h"])

    if ruta_mapa.is_file():
        prev = pd.read_parquet(ruta_mapa)
        prev["h"] = prev["h"].astype(str)
        existentes = set(prev["h"].tolist())
        faltantes = actual[~actual["h"].isin(existentes)].copy()
        if faltantes.empty:
            return prev[["h", "establecimiento"]]
        faltantes = faltantes.sort_values(["oe", "h"], ascending=[True, True]).reset_index(drop=True)
        ultimo = int(_orden_codigo_anon(prev["establecimiento"]).max()) if len(prev) else 0
        faltantes["establecimiento"] = [f"H{ultimo + i + 1:02d}" for i in range(len(faltantes))]
        completo = pd.concat([prev[["h", "establecimiento"]], faltantes[["h", "establecimiento"]]], ignore_index=True)
        completo.to_parquet(ruta_mapa, index=False)
        return completo

    m = actual.sort_values(["oe", "h"], ascending=[True, True]).reset_index(drop=True)
    m["establecimiento"] = [f"H{i + 1:02d}" for i in range(len(m))]
    ruta_mapa.parent.mkdir(parents=True, exist_ok=True)
    m[["h", "establecimiento"]].to_parquet(ruta_mapa, index=False)
    return m[["h", "establecimiento"]]


def anonimizar_sin_perdida(df: pd.DataFrame, mapa_anon: pd.DataFrame, nombre_tabla: str) -> pd.DataFrame:
    """Reemplaza ``h`` por ``establecimiento`` y falla si se pierde alguna fila en el cruce."""
    if df.empty:
        cols = ["establecimiento", *[c for c in df.columns if c != "h"]]
        return pd.DataFrame(columns=cols)
    df_c = df.copy()
    df_c["h"] = df_c["h"].astype(str)
    mapa_c = mapa_anon[["h", "establecimiento"]].copy()
    mapa_c["h"] = mapa_c["h"].astype(str)
    out = mapa_c.merge(df_c, on="h", how="inner")
    if len(out) != len(df_c):
        perdidos = sorted(set(df_c["h"].tolist()) - set(out["h"].tolist()))
        raise RuntimeError(
            f"[{nombre_tabla}] el mapa anónimo perdió {len(df_c) - len(out)} fila(s): {perdidos[:5]}"
        )
    out = out.drop(columns=["h"]).sort_values(by="establecimiento", key=_orden_codigo_anon).reset_index(drop=True)
    return out


# -------------------------------------------------------------------------------------- marca S2 / S3
def marcar_dependencia_decision(
    tabla_principal: pd.DataFrame,
    tabla_s2: pd.DataFrame,
    tabla_s3: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Marca todo hospital cuya ``zona3`` cambia al usar S2 (nivel de cuidado) o S3 (sin condicionales).

    La marca no modifica la situación del resultado principal.
    """
    base = tabla_principal[["h", "grupo_pares", "oe", "ic_inf", "ic_sup", "zona", "zona3"]].copy()
    base["h"] = base["h"].astype(str)
    s2 = tabla_s2[["h", "oe", "zona", "zona3"]].copy()
    s2["h"] = s2["h"].astype(str)
    s3 = tabla_s3[["h", "oe", "zona", "zona3"]].copy()
    s3["h"] = s3["h"].astype(str)

    m = (
        base.merge(
            s2.rename(columns={"oe": "oe_s2", "zona": "zona_s2", "zona3": "zona3_s2"}),
            on="h",
            how="left",
        )
        .merge(
            s3.rename(columns={"oe": "oe_s3", "zona": "zona_s3", "zona3": "zona3_s3"}),
            on="h",
            how="left",
        )
    )
    m["cambia_s2"] = m["zona3"].astype(str) != m["zona3_s2"].fillna("__fuera__").astype(str)
    m["cambia_s3"] = m["zona3"].astype(str) != m["zona3_s3"].fillna("__fuera__").astype(str)
    m["depende_decision"] = m["cambia_s2"] | m["cambia_s3"]
    m["marca_decision"] = np.where(m["depende_decision"], MARCA_DECISION, "")

    motivos = []
    for c2, c3 in zip(m["cambia_s2"], m["cambia_s3"]):
        partes = []
        if c2:
            partes.append("nivel de cuidado (S2)")
        if c3:
            partes.append("tipo de ingreso y procedencia (S3)")
        motivos.append("; ".join(partes))
    m["motivo_marca"] = motivos

    resumen = {
        "establecimientos_elegibles": int(len(m)),
        "establecimientos_cambian_s2": int(m["cambia_s2"].sum()),
        "establecimientos_cambian_s3": int(m["cambia_s3"].sum()),
        "establecimientos_marcados": int(m["depende_decision"].sum()),
    }
    return m, resumen


# -------------------------------------------------------------------------------------- bootstrap de hospitales
def _pendiente_ponderada(z: np.ndarray, y_sum: np.ndarray, n_sum: np.ndarray, w: np.ndarray) -> float:
    """Newton-Raphson ponderado para la pendiente de calibración logística."""
    wn = w * n_sum
    wy = w * y_sum
    if float(np.sum(wn)) <= 0 or np.ptp(z[wn > 0]) < 1e-9:
        return float("nan")
    a, b = 0.0, 1.0
    for _ in range(40):
        mu = metricas._sigmoid(a + b * z)
        var = wn * mu * (1.0 - mu) + 1e-12
        diff = wy - wn * mu
        g0 = float(np.sum(diff))
        g1 = float(np.sum(diff * z))
        h00 = float(np.sum(var))
        h01 = float(np.sum(var * z))
        h11 = float(np.sum(var * z * z))
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-18:
            return float("nan")
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        a += da
        b += db
        if max(abs(da), abs(db)) < 1e-8:
            break
    return float(b)


def _bootstrap_pendiente_hospitales(
    y: np.ndarray,
    p: np.ndarray,
    hospital: np.ndarray,
    replicas: int,
    semilla: int,
    n_bins: int = 400,
) -> np.ndarray:
    """Remuestreo de hospitales completos para la pendiente de calibración (mortalidad),
    usando exactamente el mismo sorteo de hospitales que ``indicador.bootstrap_hospitales``."""
    y = np.asarray(y, dtype=np.float64)
    z = metricas._logit(np.asarray(p, dtype=np.float64))
    _, inv = np.unique(np.asarray(hospital).astype(str), return_inverse=True)
    nh = int(inv.max()) + 1
    rng = np.random.default_rng(semilla)
    cuentas = np.stack([np.bincount(rng.integers(0, nh, nh), minlength=nh) for _ in range(replicas)]).astype(np.float64)

    if len(y) <= 25_000:
        z_c, y_c, n_c, h_c = z, y, np.ones(len(y), dtype=np.float64), inv
    else:
        # Agrupamos por (hospital, bin de logit) para acelerar 2.000 réplicas en >500k filas con precisión <1e-4
        edges = np.quantile(z, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0] -= 1e-6
        edges[-1] += 1e-6
        bins = np.searchsorted(edges[1:-1], z, side="right")
        g = pd.DataFrame({"h": inv, "b": bins, "z": z, "y": y, "n": 1.0}).groupby(["h", "b"], as_index=False).agg(
            z_sum=("z", "sum"), y_sum=("y", "sum"), n_sum=("n", "sum")
        )
        z_c = (g["z_sum"] / g["n_sum"]).to_numpy(dtype=np.float64)
        y_c = g["y_sum"].to_numpy(dtype=np.float64)
        n_c = g["n_sum"].to_numpy(dtype=np.float64)
        h_c = g["h"].to_numpy(dtype=np.int64)

    pend = np.empty(replicas, dtype=np.float64)
    for r in range(replicas):
        w = cuentas[r][h_c]
        pend[r] = _pendiente_ponderada(z_c, y_c, n_c, w)
    return pend


def metricas_con_ic_hospitales(
    tarea: str,
    y: np.ndarray,
    p_antes: np.ndarray,
    hospital: np.ndarray,
    replicas: int,
    semilla: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Calcula métricas puntuales y su IC 95 % por remuestreo de hospitales completos (2.000 réplicas por defecto)."""
    punt = orquestador.met(tarea, y, p_antes)
    boot = indicador.bootstrap_hospitales(tarea, y, hospital, {"principal": p_antes}, replicas=replicas, semilla=semilla)
    if tarea == "mortalidad":
        boot["pendiente"] = _bootstrap_pendiente_hospitales(y, p_antes, hospital, replicas=replicas, semilla=semilla)

    filas = []
    for k in [c for c in boot.columns if c not in ("replica", "modelo")]:
        serie = boot[k].dropna()
        lo, hi = indicador.ic(serie) if len(serie) else (float("nan"), float("nan"))
        filas.append({
            "tarea": tarea,
            "metrica": k,
            "valor": float(punt.get(k, float("nan"))),
            "ic95_inf": lo,
            "ic95_sup": hi,
            "replicas_bootstrap": int(replicas),
            "semilla_bootstrap": int(semilla),
        })
    return pd.DataFrame(filas), boot, punt


# -------------------------------------------------------------------------------------- deciles con IC
def tabla_deciles_con_ic(
    tarea: str,
    y: np.ndarray,
    p: np.ndarray,
    minimo: int = 10,
) -> pd.DataFrame:
    """O/E por los 10 deciles de riesgo con IC 95 % y supresión de conteos 1–9."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    disp = indicador.dispersion(tarea, y, p)
    t = indicador.tabla_deciles(y, p, nd=10)
    filas = []
    for _, row in t.iterrows():
        est = orquestador._fila_oe_subgrupo(tarea, float(row["observado"]), float(row["esperado"]), disp)
        filas.append({
            "decil": int(row["decil"]),
            "egresos": int(row["n"]),
            "observado": float(row["observado"]),
            "esperado": float(row["esperado"]),
            "razon_oe": est["oe"],
            "ic95_inf": est["ic95_inf"],
            "ic95_sup": est["ic95_sup"],
        })
    df = pd.DataFrame(filas)
    df, _ = privacidad.suprimir_tabla_conteos(df, "observado", ("razon_oe", "ic95_inf", "ic95_sup"), minimo)
    df, _ = privacidad.suprimir_tabla_conteos(df, "egresos", ("observado", "razon_oe", "ic95_inf", "ic95_sup"), minimo)
    return df


# -------------------------------------------------------------------------------------- mortalidad con / sin edad
def analizar_mortalidad_edad(
    y: np.ndarray,
    edad: np.ndarray,
    hospital: np.ndarray,
    p_antes_con: np.ndarray,
    e_despues_con: np.ndarray,
    p_antes_sin: np.ndarray,
    e_despues_sin: np.ndarray,
    tabla_con: pd.DataFrame,
    cfg_ind: dict,
    pares_h: pd.DataFrame,
    minimo: int = 10,
) -> dict:
    """Compara mortalidad con y sin corrección de menores de 40 años:
    O/E e IC 95 % por tramo de edad (especialmente 18–29 y 30–39) y hospitales que cambian de situación."""
    y = np.asarray(y, dtype=np.float64)
    edad_lbl = pd.cut(np.asarray(edad, dtype=np.float64), orquestador.BINS_EDAD, labels=orquestador.ETIQUETAS_EDAD).astype(str).to_numpy()

    filas = []
    tramos_clave: dict[str, dict[str, dict]] = {}
    for version, vecs in (
        ("con_correccion_edad", (("antes_ajuste_nacional", p_antes_con), ("despues_ajuste_nacional", e_despues_con))),
        ("sin_correccion_edad", (("antes_ajuste_nacional", p_antes_sin), ("despues_ajuste_nacional", e_despues_sin))),
    ):
        for momento, vec in vecs:
            vec = np.asarray(vec, dtype=np.float64)
            parte = []
            for tramo in orquestador.ETIQUETAS_EDAD:
                m = edad_lbl == tramo
                n_g = int(m.sum())
                if n_g == 0:
                    continue
                est = orquestador._fila_oe_subgrupo("mortalidad", float(y[m].sum()), float(vec[m].sum()), 1.0)
                fila = {
                    "version": version,
                    "momento": momento,
                    "tramo_edad": tramo,
                    "egresos": n_g,
                    **est,
                }
                parte.append(fila)
                if tramo in ("18-29", "30-39"):
                    tramos_clave.setdefault(f"{version}__{momento}", {})[tramo] = dict(fila)
            if parte:
                t_p = pd.DataFrame(parte)
                t_p, _ = privacidad.suprimir_tabla_conteos(t_p, "observadas", ("oe", "ic95_inf", "ic95_sup"), minimo)
                t_p, _ = privacidad.suprimir_tabla_conteos(t_p, "egresos", ("observadas", "oe", "ic95_inf", "ic95_sup"), minimo)
                filas.append(t_p)

    tabla_edad = pd.concat(filas, ignore_index=True) if filas else pd.DataFrame()
    tabla_sin, res_sin = indicador.tabla_hospital(hospital, y, e_despues_sin, "mortalidad", cfg_ind, pares_h)
    conc = orquestador.concordancia_extendida(tabla_con, tabla_sin)

    comp_h = tabla_con[["h", "grupo_pares", "oe", "zona", "zona3"]].astype({"h": str}).merge(
        tabla_sin[["h", "oe", "zona", "zona3"]].astype({"h": str}),
        on="h",
        suffixes=("_con_edad", "_sin_edad"),
    )
    comp_h["delta_oe"] = comp_h["oe_sin_edad"] - comp_h["oe_con_edad"]
    comp_h["cambia_situacion"] = comp_h["zona3_con_edad"].astype(str) != comp_h["zona3_sin_edad"].astype(str)

    return {
        "tabla_edad": tabla_edad,
        "tramos_clave": tramos_clave,
        "tabla_hospital_sin_edad": tabla_sin,
        "resumen_embudo_sin_edad": res_sin,
        "concordancia": conc,
        "comparacion_hospitales": comp_h,
    }


# -------------------------------------------------------------------------------------- tabla de paso 3x3
def tabla_paso_situacion(
    base: pd.DataFrame,
    otra: pd.DataFrame,
    col_base: str = "situacion_2023",
    sufijo_otra: str = "2024",
) -> pd.DataFrame:
    """Matriz 3×3 de conteo de establecimientos entre ``bajo``, ``dentro`` y ``sobre``."""
    m = base[["h", "zona3"]].astype({"h": str}).merge(
        otra[["h", "zona3"]].astype({"h": str}), on="h", suffixes=("_b", "_o")
    )
    filas = []
    for zb in ORDEN_ZONAS3:
        fila = {col_base: zb}
        total = 0
        for zo in ORDEN_ZONAS3:
            c = int(((m["zona3_b"] == zb) & (m["zona3_o"] == zo)).sum())
            fila[f"{zo}_{sufijo_otra}"] = c
            total += c
        fila[f"total_establecimientos_{col_base}"] = total
        filas.append(fila)
    return pd.DataFrame(filas)


# -------------------------------------------------------------------------------------- criterios sección 5
def _cumple_rango(valor: float, lo: float, hi: float) -> bool:
    return bool(math.isfinite(valor) and (lo - TOL_BORDE <= valor <= hi + TOL_BORDE))


def _cumple_min(valor: float, minimo: float) -> bool:
    return bool(math.isfinite(valor) and (valor >= minimo - TOL_BORDE))


def _si_no(flag: bool) -> str:
    return "si" if flag else "no"


def evaluar_criterios(
    *,
    tarea: str,
    anio: int,
    oe_nacional_antes: float,
    pendiente_mortalidad: float | None,
    concordancias: dict[str, dict],
    oe_grupos: pd.DataFrame,
    grupos_embudo: list[str],
    estabilidad_v3: dict | None = None,
    tramos_jovenes: dict[str, dict] | None = None,
    umbrales: dict | None = None,
) -> pd.DataFrame:
    """Evalúa todos los límites fijos de la sección 5 del protocolo v1.0.

    Devuelve un DataFrame con ``tarea``, ``criterio``, ``detalle``, ``valor``, ``limite``,
    ``cumple`` (``si``/``no``) y ``declaracion``.
    """
    u = umbrales or {}
    oe_min = float(u.get("oe_min", 0.90))
    oe_max = float(u.get("oe_max", 1.10))
    pend_min = float(u.get("pendiente_min", 0.80))
    pend_max = float(u.get("pendiente_max", 1.20))
    v1_k = float(u.get("v1_kappa_min", 0.60))
    v2_k = float(u.get("v2_kappa_min", 0.60))
    v2_m = float(u.get("v2_marcados_min", DOS_TERCIOS))
    v3_rho = float(u.get("v3_rho_min", 0.70))
    v4_min = float(u.get("v4_min", 0.90))
    v4_max = float(u.get("v4_max", 1.10))

    filas: list[dict] = []

    # 1. O/E nacional antes del ajuste anual
    ok_oe = _cumple_rango(float(oe_nacional_antes), oe_min, oe_max)
    filas.append({
        "tarea": tarea,
        "criterio": "O/E nacional antes del ajuste anual",
        "detalle": "nacional",
        "valor": f"{float(oe_nacional_antes):.4f}",
        "limite": f"{oe_min:.2f} a {oe_max:.2f}",
        "cumple": _si_no(ok_oe),
        "declaracion": "Cumple el límite" if ok_oe else "Se declara desfase; no se recalibra",
    })

    # 2. Pendiente de calibración (solo mortalidad)
    if tarea == "mortalidad" and pendiente_mortalidad is not None:
        ok_p = _cumple_rango(float(pendiente_mortalidad), pend_min, pend_max)
        filas.append({
            "tarea": tarea,
            "criterio": "Pendiente de calibración (mortalidad)",
            "detalle": "principal",
            "valor": f"{float(pendiente_mortalidad):.4f}",
            "limite": f"{pend_min:.2f} a {pend_max:.2f}",
            "cumple": _si_no(ok_p),
            "declaracion": "Cumple el límite" if ok_p else "Se declara",
        })

    # 3. V1: concordancia con otro algoritmo (LightGBM)
    if "lightgbm" in concordancias:
        c_lgb = concordancias["lightgbm"]
        k_lgb = float(c_lgb.get("kappa", float("nan")))
        ok_v1 = _cumple_min(k_lgb, v1_k)
        filas.append({
            "tarea": tarea,
            "criterio": "Concordancia con otro algoritmo (V1)",
            "detalle": "lightgbm",
            "valor": f"kappa={k_lgb:.4f}",
            "limite": f"Kappa >= {v1_k:.2f}",
            "cumple": _si_no(ok_v1),
            "declaracion": "Cumple el límite" if ok_v1 else "Se declara",
        })

    # 4. V2: sensibilidades (simple, S2, S3)
    for var in ("simple", "S2_con_nivel_cuidado", "S3_sin_condicionales"):
        if var not in concordancias:
            continue
        c = concordancias[var]
        k = float(c.get("kappa", float("nan")))
        marc = int(c.get("marcados_base", 0))
        sig = int(c.get("siguen_marcados", 0))
        frac = float(c.get("fraccion_siguen_marcados", float("nan")))
        ok_k = _cumple_min(k, v2_k)
        ok_m = True if marc == 0 else _cumple_min(frac, v2_m)
        ok_v2 = ok_k and ok_m
        val_txt = f"kappa={k:.4f}; marcados={sig}/{marc}" + (f" ({frac:.4f})" if marc > 0 else " (sin marcados)")
        filas.append({
            "tarea": tarea,
            "criterio": "Sensibilidades (V2)",
            "detalle": var,
            "valor": val_txt,
            "limite": f"Kappa >= {v2_k:.2f} y >= 2/3 de los marcados siguen marcados",
            "cumple": _si_no(ok_v2),
            "declaracion": "Cumple el límite" if ok_v2 else "Se declara y se marcan los hospitales",
        })

    # 5. V3: estabilidad entre años (solo oficial)
    if estabilidad_v3 is not None:
        rho = float(estabilidad_v3.get("rho", float("nan")))
        ok_v3 = _cumple_min(rho, v3_rho)
        filas.append({
            "tarea": tarea,
            "criterio": "Estabilidad entre años (V3)",
            "detalle": f"2023 frente a {anio}",
            "valor": f"Spearman={rho:.4f}",
            "limite": f"Spearman >= {v3_rho:.2f}",
            "cumple": _si_no(ok_v3),
            "declaracion": "Cumple el límite" if ok_v3 else "Se declara",
        })

    # 6. V4: O/E por grupo de hospitales (alta y mediana complejidad)
    sub_g = oe_grupos[oe_grupos["grupo_pares"].isin(grupos_embudo)].copy()
    cumplen_v4 = []
    for gp in grupos_embudo:
        fila_g = sub_g[sub_g["grupo_pares"] == gp]
        if fila_g.empty:
            continue
        oe_g = float(fila_g["oe"].iloc[0])
        ok_g = _cumple_rango(oe_g, v4_min, v4_max)
        cumplen_v4.append(ok_g)
        filas.append({
            "tarea": tarea,
            "criterio": "O/E por grupo de hospitales (V4)",
            "detalle": gp,
            "valor": f"{oe_g:.4f}",
            "limite": f"{v4_min:.2f} a {v4_max:.2f}",
            "cumple": _si_no(ok_g),
            "declaracion": "Cumple el límite" if ok_g else "Se declara y se informa la lectura por grupo",
        })
    if cumplen_v4:
        ok_v4_all = all(cumplen_v4)
        resumen_oe = "; ".join(
            f"{gp}={float(sub_g[sub_g['grupo_pares'] == gp]['oe'].iloc[0]):.4f}"
            for gp in grupos_embudo
            if not sub_g[sub_g["grupo_pares"] == gp].empty
        )
        filas.append({
            "tarea": tarea,
            "criterio": "O/E por grupo de hospitales (V4) — global",
            "detalle": "todos los grupos del embudo",
            "valor": resumen_oe,
            "limite": f"{v4_min:.2f} a {v4_max:.2f}",
            "cumple": _si_no(ok_v4_all),
            "declaracion": "Cumple el límite" if ok_v4_all else "Se declara y se informa la lectura por grupo",
        })

    # 7. Corrección de menores de 40 años (solo mortalidad)
    if tarea == "mortalidad" and tramos_jovenes is not None:
        ok_tramos = []
        resumen_j = []
        for tramo in ("18-29", "30-39"):
            info = tramos_jovenes.get(tramo)
            if not info:
                ok_tramos.append(False)
                resumen_j.append(f"{tramo}=sin datos")
                filas.append({
                    "tarea": tarea,
                    "criterio": "Corrección de menores de 40 años",
                    "detalle": tramo,
                    "valor": "sin datos",
                    "limite": "IC 95 % del O/E incluye el 1",
                    "cumple": "no",
                    "declaracion": f"Se declara que no se confirmó en {anio}",
                })
                continue
            lo = float(info["ic95_inf"])
            hi = float(info["ic95_sup"])
            oe_t = float(info["oe"])
            ok_t = bool(math.isfinite(lo) and math.isfinite(hi) and (lo - TOL_BORDE <= 1.0 <= hi + TOL_BORDE))
            ok_tramos.append(ok_t)
            resumen_j.append(f"{tramo}={oe_t:.3f} [{lo:.3f}, {hi:.3f}]")
            filas.append({
                "tarea": tarea,
                "criterio": "Corrección de menores de 40 años",
                "detalle": tramo,
                "valor": f"{oe_t:.4f} [{lo:.4f}, {hi:.4f}]",
                "limite": "IC 95 % del O/E incluye el 1",
                "cumple": _si_no(ok_t),
                "declaracion": "Cumple el límite" if ok_t else f"Se declara que no se confirmó en {anio}",
            })
        ok_j_all = bool(ok_tramos) and all(ok_tramos)
        filas.append({
            "tarea": tarea,
            "criterio": "Corrección de menores de 40 años — global",
            "detalle": "18-29 y 30-39",
            "valor": "; ".join(resumen_j),
            "limite": "El IC 95 % del O/E de cada tramo incluye el 1",
            "cumple": _si_no(ok_j_all),
            "declaracion": "Cumple el límite" if ok_j_all else f"Se declara que no se confirmó en {anio}",
        })

    return pd.DataFrame(filas)


# -------------------------------------------------------------------------------------- verificación de privacidad
def verificar_privacidad_salidas(dir_salidas: Path, minimo: int = 10) -> None:
    """Verifica que las salidas públicas pasen el escáner de ``modelado/privacidad.py`` y no tengan columnas de código DEIS."""
    dir_salidas = Path(dir_salidas)
    hallazgos = privacidad.escanear_carpeta(dir_salidas, minimo=minimo)
    if hallazgos:
        raise PrivacidadError(f"el escáner de privacidad encontró hallazgos en {dir_salidas}: {hallazgos}")

    cols_malas = []
    for ruta in sorted(dir_salidas.rglob("*.csv")):
        with open(ruta, newline="", encoding="utf8") as f:
            lector = csv_mod.reader(f)
            cab = next(lector, [])
        prohib = [c for c in cab if c in COLS_PROHIBIDAS_PUBLICO]
        if prohib:
            cols_malas.append({"archivo": str(ruta.relative_to(dir_salidas)), "columnas": prohib})
    if cols_malas:
        raise PrivacidadError(f"salidas públicas contienen columnas de código de hospital: {cols_malas}")


# -------------------------------------------------------------------------------------- reporte completo por tarea
def generar_resultados_tarea(
    *,
    tarea: str,
    anio: int,
    modo: str,
    df: pd.DataFrame,
    pred_principal: dict[str, np.ndarray],
    pred_comparadores: dict[str, dict[str, np.ndarray]],
    pred_sin_edad: dict[str, np.ndarray] | None,
    pares_h: pd.DataFrame,
    factores_fijos_tarea: dict[str, float],
    reglas,
    trabajo: Path,
    dir_salidas: Path,
    tabla_2023_ref: pd.DataFrame | None = None,
    replicas_bootstrap: int = REPLICAS_BOOTSTRAP_OFICIAL,
) -> dict:
    """Genera todas las tablas internas (en ``trabajo``) y públicas (en ``dir_salidas``) de una tarea."""
    ind = reglas.indicador
    u = reglas.umbrales
    minimo = int(u["celda_minima"])
    semilla_boot = int(reglas.eleccion["semilla_bootstrap"])

    y = df["y"].to_numpy(dtype=np.float64)
    h = df["COD_HOSPITAL"].astype(str).to_numpy()
    edad = df["EDAD_ANIOS"].to_numpy(dtype=np.float64)
    ncom = orquestador._ncom_26(df)

    p_cruda = np.asarray(pred_principal["cruda"], dtype=np.float64)
    p_antes = np.asarray(pred_principal["antes"], dtype=np.float64)
    e_despues = np.asarray(pred_principal["despues"], dtype=np.float64)
    oe_nacional_crudo = float(y.sum() / p_cruda.sum())
    oe_nacional_antes = float(y.sum() / p_antes.sum())
    oe_nacional_despues = float(y.sum() / e_despues.sum())

    dir_hosp = trabajo / "hospitales"
    dir_hosp.mkdir(parents=True, exist_ok=True)
    dir_tab = dir_salidas / "tablas"
    dir_tab.mkdir(parents=True, exist_ok=True)

    # 1. Situación de los hospitales (principal)
    tabla_princ, res_embudo = indicador.tabla_hospital(h, y, e_despues, tarea, ind, pares_h)
    mapa_anon = mapa_anonimo_establecimientos(tabla_princ, dir_hosp / f"mapa_anonimo_{anio}.parquet")

    # 7. Comparadores (simple, lightgbm, S2, S3)
    tablas_comp: dict[str, pd.DataFrame] = {}
    concordancias: dict[str, dict] = {}
    filas_comp: list[dict] = []
    for var in ("simple", "lightgbm", "S2_con_nivel_cuidado", "S3_sin_condicionales"):
        pc = pred_comparadores[var]
        t_v, r_v = indicador.tabla_hospital(h, y, pc["despues"], tarea, ind, pares_h)
        t_v.to_parquet(dir_hosp / f"hospital_{anio}_{tarea}_{var}.parquet", index=False)
        tablas_comp[var] = t_v
        conc = orquestador.concordancia_extendida(tabla_princ, t_v)
        concordancias[var] = conc
        m_v = orquestador.met(tarea, y, pc["antes"])
        if var == "lightgbm":
            cumple_c = _cumple_min(float(conc.get("kappa", float("nan"))), float(u["v1_kappa_min"]))
        else:
            marc = int(conc.get("marcados_base", 0))
            frac = float(conc.get("fraccion_siguen_marcados", float("nan")))
            cumple_c = _cumple_min(float(conc.get("kappa", float("nan"))), float(u["v2_kappa_min"])) and (
                marc == 0 or _cumple_min(frac, DOS_TERCIOS)
            )
        filas_comp.append({
            "tarea": tarea,
            "variante": var,
            "oe_nacional_antes_ajuste": float(y.sum() / np.asarray(pc["antes"], float).sum()),
            "establecimientos_fuera_95": int(r_v["fuera_95"]),
            **orquestador.a_establecimientos(conc),
            "perdida": float(m_v[orquestador.PERDIDA[tarea]]),
            **({"pr_auc": float(m_v["pr_auc"]), "auc": float(m_v["auc"]), "pendiente": float(m_v["pendiente"])} if tarea == "mortalidad" else {}),
            "cumple_criterio": _si_no(cumple_c),
        })
    _csv(pd.DataFrame(filas_comp), dir_tab / f"concordancia_comparadores_{anio}_{tarea}.csv")

    # 2. Marca de hospitales que cambian con S2 o S3
    tabla_marcas, res_marcas = marcar_dependencia_decision(
        tabla_princ,
        tablas_comp["S2_con_nivel_cuidado"],
        tablas_comp["S3_sin_condicionales"],
    )
    tabla_princ_marcada = tabla_princ.merge(
        tabla_marcas[["h", "cambia_s2", "cambia_s3", "depende_decision", "marca_decision", "motivo_marca"]],
        on="h",
        how="left",
    )
    tabla_princ_marcada.to_parquet(dir_hosp / f"hospital_{anio}_{tarea}_principal.parquet", index=False)
    _csv(tabla_princ_marcada, dir_hosp / f"hospital_{anio}_{tarea}_principal.csv")
    _csv(tabla_marcas, dir_hosp / f"hospitales_marca_decision_{anio}_{tarea}.csv")

    # Tablas públicas de situación (resumen + tabla anónima H01.. sin códigos ni conteos de personas)
    resumen_sit = pd.DataFrame([{
        "tarea": tarea,
        "anio": int(anio),
        "modo": modo,
        "establecimientos_elegibles": int(res_embudo["n_elegibles"]),
        "establecimientos_bajo": int((tabla_princ["zona3"] == "bajo").sum()),
        "establecimientos_dentro": int((tabla_princ["zona3"] == "dentro").sum()),
        "establecimientos_sobre": int((tabla_princ["zona3"] == "sobre").sum()),
        "establecimientos_fuera_95": int(res_embudo["fuera_95"]),
        "pct_fuera_95": float(res_embudo["pct_fuera_95"]),
        "tau2": float(res_embudo["tau2"]),
        "dispersion": float(res_embudo["dispersion"]),
        "oe_nacional_crudo": oe_nacional_crudo,
        "oe_nacional_antes_ajuste": oe_nacional_antes,
        "oe_nacional_despues_ajuste": oe_nacional_despues,
        **{k: v for k, v in res_marcas.items() if k != "establecimientos_elegibles"},
    }])
    _csv(resumen_sit, dir_tab / f"resumen_situacion_{anio}_{tarea}.csv")

    anon_sit = anonimizar_sin_perdida(
        tabla_princ_marcada[
            ["h", "grupo_pares", "oe", "ic_inf", "ic_sup", "zona", "zona3",
             "cambia_s2", "cambia_s3", "depende_decision", "marca_decision", "motivo_marca"]
        ],
        mapa_anon,
        f"situacion_establecimientos_anon_{anio}_{tarea}",
    )
    _csv(anon_sit, dir_tab / f"situacion_establecimientos_anon_{anio}_{tarea}.csv")

    anon_marcas = anonimizar_sin_perdida(
        tabla_marcas[tabla_marcas["depende_decision"]],
        mapa_anon,
        f"marca_decision_anon_{anio}_{tarea}",
    )
    _csv(anon_marcas, dir_tab / f"marca_decision_anon_{anio}_{tarea}.csv")

    # 3. Métricas con IC 95 % por remuestreo de hospitales + deciles + subgrupos (riesgo, edad, comorbilidades)
    df_met_ic, df_boot, punt = metricas_con_ic_hospitales(
        tarea, y, p_antes, h, replicas=replicas_bootstrap, semilla=semilla_boot
    )
    df_boot.to_parquet(trabajo / f"bootstrap_{anio}_{tarea}.parquet", index=False)
    _csv(df_met_ic, dir_tab / f"metricas_ic_{anio}_{tarea}.csv")

    df_deciles = tabla_deciles_con_ic(tarea, y, p_antes, minimo=minimo)
    _csv(df_deciles, dir_tab / f"calibracion_deciles_{anio}_{tarea}.csv")

    modelos_sub = [
        ("principal", str(pred_principal["modelo"]), p_cruda, p_antes, e_despues),
        ("simple", str(pred_comparadores["simple"]["modelo"]),
         pred_comparadores["simple"]["cruda"], pred_comparadores["simple"]["antes"], pred_comparadores["simple"]["despues"]),
        ("lightgbm", "lightgbm",
         pred_comparadores["lightgbm"]["cruda"], pred_comparadores["lightgbm"]["antes"], pred_comparadores["lightgbm"]["despues"]),
    ]
    df_sub = orquestador._construir_subgrupos_2023(tarea, modelos_sub, y, edad, ncom, minimo=minimo)
    _csv(df_sub, dir_tab / f"subgrupos_{anio}_{tarea}.csv")

    # 4. Mortalidad con y sin corrección de menores de 40
    tramos_jovenes_crit = None
    res_edad_info = None
    if tarea == "mortalidad" and pred_sin_edad is not None:
        info_edad = analizar_mortalidad_edad(
            y=y,
            edad=edad,
            hospital=h,
            p_antes_con=p_antes,
            e_despues_con=e_despues,
            p_antes_sin=pred_sin_edad["antes"],
            e_despues_sin=pred_sin_edad["despues"],
            tabla_con=tabla_princ,
            cfg_ind=ind,
            pares_h=pares_h,
            minimo=minimo,
        )
        _csv(info_edad["tabla_edad"], dir_tab / f"mortalidad_edad_con_sin_correccion_{anio}.csv")
        info_edad["tabla_hospital_sin_edad"].to_parquet(dir_hosp / f"hospital_{anio}_mortalidad_sin_edad.parquet", index=False)
        _csv(info_edad["comparacion_hospitales"], dir_hosp / f"hospitales_con_sin_edad_{anio}_mortalidad.csv")

        conc_e = info_edad["concordancia"]
        _csv(pd.DataFrame([{"anio": int(anio), **orquestador.a_establecimientos(conc_e)}]),
             dir_tab / f"concordancia_con_sin_edad_{anio}_mortalidad.csv")
        anon_e = anonimizar_sin_perdida(
            info_edad["comparacion_hospitales"],
            mapa_anon,
            f"cambios_con_sin_edad_anon_{anio}_mortalidad",
        )
        _csv(anon_e, dir_tab / f"cambios_con_sin_edad_anon_{anio}_mortalidad.csv")

        tramos_jovenes_crit = info_edad["tramos_clave"].get("con_correccion_edad__antes_ajuste_nacional")
        res_edad_info = {
            "concordancia": conc_e,
            "tramos_clave": info_edad["tramos_clave"],
        }

    # 5. Estabilidad 2023 frente a 2024 (solo oficial)
    estabilidad_v3 = None
    if modo == "oficial" and tabla_2023_ref is not None:
        estabilidad_v3 = indicador.concordancia(tabla_2023_ref, tabla_princ)
        paso = tabla_paso_situacion(tabla_2023_ref, tabla_princ, col_base="situacion_2023", sufijo_otra=str(anio))
        _csv(paso, dir_tab / f"paso_situacion_2023_{anio}_{tarea}.csv")
        _csv(pd.DataFrame([{"tarea": tarea, **orquestador.a_establecimientos(estabilidad_v3)}]),
             dir_tab / f"estabilidad_2023_{anio}_{tarea}.csv")

        est_h = tabla_2023_ref[["h", "grupo_pares", "oe", "zona3"]].astype({"h": str}).merge(
            tabla_princ[["h", "oe", "zona3"]].astype({"h": str}),
            on="h",
            suffixes=("_2023", f"_{anio}"),
        )
        est_h["delta_oe"] = est_h[f"oe_{anio}"] - est_h["oe_2023"]
        est_h["cambia_situacion"] = est_h["zona3_2023"].astype(str) != est_h[f"zona3_{anio}"].astype(str)
        _csv(est_h, dir_hosp / f"estabilidad_2023_{anio}_{tarea}.csv")

    # 6. Lectura por grupo de hospitales con factores FIJOS de factores_pares.json
    oe_grupos = indicador.oe_por_grupo(h, y, e_despues, pares_h)
    gp_pub = orquestador.grupos_para_salidas(oe_grupos, minimo)
    gp_pub, _ = privacidad.suprimir_tabla_conteos(gp_pub, "observado", ("oe",), minimo)
    _csv(gp_pub, dir_tab / f"oe_grupos_pares_{anio}_{tarea}.csv")

    disp = indicador.dispersion(tarea, y, e_despues)
    tabla_pf, res_pf = pares_fijos.embudo_pares_fijos(tabla_princ, disp, ind, factores_fijos_tarea, tarea=tarea)
    tabla_pf.to_parquet(dir_hosp / f"hospital_pares_fijos_{anio}_{tarea}.parquet", index=False)
    _csv(tabla_pf, dir_hosp / f"hospital_pares_fijos_{anio}_{tarea}.csv")

    filas_pf = []
    for gp in ind["grupos_embudo"]:
        sub_gp = tabla_pf[tabla_pf["grupo_pares"] == gp]
        filas_pf.append({
            "tarea": tarea,
            "anio": int(anio),
            "grupo_pares": gp,
            "establecimientos_grupo": int(len(sub_gp)),
            "factor_fijo_2023": float(factores_fijos_tarea[gp]),
            "oe_grupo_antes_factor": float(res_pf["oe_grupos_antes_factor"].get(gp, float("nan"))),
            "oe_grupo_despues_factor": float(res_pf["oe_grupos_despues_factor"].get(gp, float("nan"))),
            "dispersion": float(res_pf["dispersion"]),
            "tau2_nacional": float(res_pf["tau2_original"]),
            "tau2_pares_fijos": float(res_pf["tau2_pares"]),
            "establecimientos_elegibles": int(res_pf["n_elegibles"]),
            "establecimientos_fuera_95_nacional": int(res_pf["fuera_95_original"]),
            "establecimientos_fuera_95_pares_fijos": int(res_pf["fuera_95_pares"]),
        })
    _csv(pd.DataFrame(filas_pf), dir_tab / f"pares_fijos_resumen_{anio}_{tarea}.csv")
    paso_pf = tabla_paso_situacion(tabla_princ, tabla_pf, col_base="situacion_nacional", sufijo_otra="pares_fijos")
    _csv(paso_pf, dir_tab / f"pares_fijos_paso_situacion_{anio}_{tarea}.csv")

    # 8. Tabla de criterios (sección 5 del protocolo)
    umbrales_crit = {
        "oe_min": 0.90,
        "oe_max": 1.10,
        "pendiente_min": float(u["pendiente_min"]),
        "pendiente_max": float(u["pendiente_max"]),
        "v1_kappa_min": float(u["v1_kappa_min"]),
        "v2_kappa_min": float(u["v2_kappa_min"]),
        "v2_marcados_min": DOS_TERCIOS,
        "v3_rho_min": float(u["v3_rho_min"]),
        "v4_min": float(reglas.eleccion["v4_min"]),
        "v4_max": float(reglas.eleccion["v4_max"]),
    }
    df_criterios = evaluar_criterios(
        tarea=tarea,
        anio=anio,
        oe_nacional_antes=oe_nacional_antes,
        pendiente_mortalidad=float(punt["pendiente"]) if tarea == "mortalidad" else None,
        concordancias=concordancias,
        oe_grupos=oe_grupos,
        grupos_embudo=list(ind["grupos_embudo"]),
        estabilidad_v3=estabilidad_v3,
        tramos_jovenes=tramos_jovenes_crit,
        umbrales=umbrales_crit,
    )
    _csv(df_criterios, dir_tab / f"criterios_{anio}_{tarea}.csv")

    return {
        "tarea": tarea,
        "anio": int(anio),
        "oe_nacional_crudo": oe_nacional_crudo,
        "oe_nacional_antes_ajuste": oe_nacional_antes,
        "oe_nacional_despues_ajuste": oe_nacional_despues,
        "resumen_embudo": orquestador.a_establecimientos(res_embudo),
        "resumen_marcas": res_marcas,
        "metricas_puntuales": {k: v for k, v in punt.items() if k != "n"},
        "concordancias": {k: orquestador.a_establecimientos(v) for k, v in concordancias.items()},
        "estabilidad_v3": orquestador.a_establecimientos(estabilidad_v3) if estabilidad_v3 else None,
        "pares_fijos": {
            "factores_aplicados": res_pf["factores_aplicados"],
            "oe_grupos_antes_factor": res_pf["oe_grupos_antes_factor"],
            "oe_grupos_despues_factor": res_pf["oe_grupos_despues_factor"],
            "tau2_original": res_pf["tau2_original"],
            "tau2_pares": res_pf["tau2_pares"],
        },
        "mortalidad_edad": res_edad_info,
        "tabla_principal": tabla_princ_marcada,
        "criterios": df_criterios,
    }
