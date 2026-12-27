"""El indicador por hospital dentro de la Fase 4 v1.0: O/E, embudo, concordancia entre modelos, calibración por decil y por grupo de pares,
e intervalos por remuestreo de hospitales completos (observaciones 1 a 3 del profesor guía, 17-11-2026).

El embudo es el mismo de la Fase 5 (Spiegelhalter con efectos aleatorios aditivos, DerSimonian-Laird sobre z winsorizados). Las tablas
por hospital llevan el código DEIS y son de uso interno: se escriben en la carpeta de trabajo, nunca en ``salidas``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr
from sklearn.metrics import cohen_kappa_score

EPS = 1e-9


# ------------------------------------------------------------------------------------------------ embudo (igual a la Fase 5)
def z_scores(obs: np.ndarray, esp: np.ndarray, disp: float = 1.0) -> np.ndarray:
    return (obs - esp) / np.sqrt(disp * esp)


def tau2(obs: np.ndarray, esp: np.ndarray, disp: float = 1.0, winsor: float = 0.10) -> float:
    """Varianza adicional entre hospitales (DerSimonian-Laird sobre z winsorizados al ``winsor`` en cada cola)."""
    n = len(obs)
    if n < 3:
        return 0.0
    z = z_scores(obs, esp, disp)
    lo, hi = np.quantile(z, [winsor, 1 - winsor])
    zw = np.clip(z, lo, hi)
    w = esp / disp
    q = float(np.sum(zw ** 2))
    denom = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    if denom <= 0:
        return 0.0
    return max(0.0, (q - (n - 1)) / denom)


def clasificar(obs: np.ndarray, esp: np.ndarray, t2: float, z_alerta: float, z_senal: float, disp: float = 1.0) -> pd.DataFrame:
    oe = obs / esp
    s = np.sqrt(disp / esp + t2)
    l1, u1, l2, u2 = 1 - z_alerta * s, 1 + z_alerta * s, 1 - z_senal * s, 1 + z_senal * s
    zona = np.where(oe > u2, "señal alta", np.where(oe > u1, "alerta alta", np.where(oe < l2, "señal baja", np.where(oe < l1, "alerta baja", "dentro de lo esperado"))))
    return pd.DataFrame({"oe": oe, "lim_inf_95": l1, "lim_sup_95": u1, "lim_inf_998": l2, "lim_sup_998": u2, "zona": zona})


def ic_poisson(obs: np.ndarray, esp: np.ndarray, nivel: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    a = (1 - nivel) / 2
    obs = np.asarray(obs, float)
    inf = np.where(obs > 0, chi2.ppf(a, 2 * obs) / 2, 0.0)
    sup = chi2.ppf(1 - a, 2 * (obs + 1)) / 2
    return inf / esp, sup / esp


# ------------------------------------------------------------------------------------------------ O/E por hospital
def dispersion(tarea: str, y: np.ndarray, e: np.ndarray) -> float:
    """1 en mortalidad; en estadía, la dispersión de Pearson global (los días no son Poisson)."""
    if tarea == "mortalidad":
        return 1.0
    return float(np.mean((y - e) ** 2 / np.clip(e, EPS, None)))


def tabla_hospital(hospital: np.ndarray, y: np.ndarray, e: np.ndarray, tarea: str, cfg: dict, pares: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """O/E por hospital, elegibilidad (volumen) y zona del embudo. Solo entran al embudo los grupos de ``cfg['grupos_embudo']`` (Fase 1 v1.1,
    D7: alta y mediana complejidad); los institutos y los pediátricos se leen contra su propia historia en la Fase 5."""
    d = pd.DataFrame({"h": np.asarray(hospital).astype(str), "y": np.asarray(y, float), "e": np.asarray(e, float)})
    disp = dispersion(tarea, d["y"].to_numpy(), d["e"].to_numpy())
    g = d.groupby("h").agg(n_egresos=("y", "size"), observado=("y", "sum"), esperado=("e", "sum")).reset_index()
    if pares is not None:
        g = g.merge(pares.rename(columns={"COD_HOSPITAL": "h"}).astype({"h": str}), on="h", how="left")
        g["grupo_pares"] = g["grupo_pares"].fillna("Sin clasificar")
        en_grupo = g["grupo_pares"].isin(cfg["grupos_embudo"])
    else:
        g["grupo_pares"] = "Sin clasificar"
        en_grupo = pd.Series(True, index=g.index)
    g["elegible"] = (g["n_egresos"] >= cfg["min_egresos"]) & (g["esperado"] >= cfg["min_esperado"]) & en_grupo
    el = g[g["elegible"]].reset_index(drop=True)
    t2 = tau2(el["observado"].to_numpy(), el["esperado"].to_numpy(), disp, cfg["winsor"])
    c = clasificar(el["observado"].to_numpy(), el["esperado"].to_numpy(), t2, cfg["z_alerta"], cfg["z_senal"], disp)
    el = pd.concat([el, c], axis=1)
    if tarea == "mortalidad":
        el["ic_inf"], el["ic_sup"] = ic_poisson(el["observado"].to_numpy(), el["esperado"].to_numpy())
    else:
        s = np.sqrt(disp / el["esperado"].to_numpy())
        el["ic_inf"], el["ic_sup"] = np.clip(el["oe"] - 1.96 * s, 0, None), el["oe"] + 1.96 * s
    el["zona3"] = np.where(el["zona"].str.contains("baja"), "bajo", np.where(el["zona"].str.contains("alta"), "sobre", "dentro"))
    resumen = {"tau2": float(t2), "dispersion": disp, "n_elegibles": int(len(el)), "fuera_95": int((el["zona3"] != "dentro").sum()),
               "pct_fuera_95": float((el["zona3"] != "dentro").mean()) if len(el) else float("nan")}
    return el, resumen


def concordancia(base: pd.DataFrame, otra: pd.DataFrame) -> dict:
    """Cuánto cambia el indicador de un modelo (o variante) a otro: misma zona, kappa, Spearman y marcados que siguen marcados."""
    m = base[["h", "oe", "zona3"]].merge(otra[["h", "oe", "zona3"]], on="h", suffixes=("_b", "_o"))
    if m.empty:
        return {"hospitales": 0}
    misma = m["zona3_b"] == m["zona3_o"]
    marc_b = m["zona3_b"] != "dentro"
    siguen = marc_b & misma
    if m["zona3_b"].nunique() > 1 or m["zona3_o"].nunique() > 1:
        k = float(cohen_kappa_score(m["zona3_b"], m["zona3_o"]))
    else:
        k = 1.0 if misma.all() else float("nan")
    rho = float(spearmanr(m["oe_b"], m["oe_o"]).statistic) if len(m) > 2 else float("nan")
    return {"hospitales": int(len(m)), "pct_misma_zona": float(misma.mean()), "cambian_zona": int((~misma).sum()), "kappa": k, "rho": rho,
            "marcados_base": int(marc_b.sum()), "siguen_marcados": int(siguen.sum()),
            "fraccion_siguen_marcados": float(siguen.sum() / marc_b.sum()) if marc_b.sum() else float("nan"),
            "max_dif_oe": float(np.max(np.abs(m["oe_b"] - m["oe_o"])))}


def oe_por_grupo(hospital: np.ndarray, y: np.ndarray, e: np.ndarray, pares: pd.DataFrame) -> pd.DataFrame:
    """O/E agregado por grupo de pares (criterio V4 de la Fase 1 v1.1: entre 0,9 y 1,1)."""
    d = pd.DataFrame({"COD_HOSPITAL": np.asarray(hospital).astype(str), "y": np.asarray(y, float), "e": np.asarray(e, float)})
    d = d.merge(pares.astype({"COD_HOSPITAL": str}), on="COD_HOSPITAL", how="left")
    d["grupo_pares"] = d["grupo_pares"].fillna("Sin clasificar")
    g = d.groupby("grupo_pares").agg(hospitales=("COD_HOSPITAL", "nunique"), n_egresos=("y", "size"), observado=("y", "sum"), esperado=("e", "sum")).reset_index()
    g["oe"] = g["observado"] / g["esperado"]
    return g


# ------------------------------------------------------------------------------------------------ calibración por riesgo
def deciles(p: np.ndarray, nd: int = 10) -> np.ndarray:
    orden = np.argsort(p, kind="stable")
    g = np.empty(len(p), dtype=np.int64)
    g[orden] = np.arange(len(p)) * nd // len(p)
    return g


def tabla_deciles(y: np.ndarray, p: np.ndarray, nd: int = 10) -> pd.DataFrame:
    g = deciles(np.asarray(p, float), nd)
    d = pd.DataFrame({"decil": g + 1, "y": np.asarray(y, float), "p": np.asarray(p, float)})
    t = d.groupby("decil").agg(n=("y", "size"), observado=("y", "sum"), esperado=("p", "sum")).reset_index()
    t["razon_oe"] = t["observado"] / t["esperado"]
    return t


def error_por_deciles(y: np.ndarray, p: np.ndarray, nd: int = 10) -> float:
    """Suma de |esperado − observado| por decil de riesgo, dividida por el total observado: fracción de los eventos mal repartidos."""
    t = tabla_deciles(y, p, nd)
    return float(np.abs(t["esperado"] - t["observado"]).sum() / t["observado"].sum())


# ------------------------------------------------------------------------------------------------ intervalos por hospitales
def perdidas_por_fila(tarea: str, y: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    if tarea == "mortalidad":
        pc = np.clip(p, EPS, 1 - EPS)
        return {"log_loss": -(y * np.log(pc) + (1 - y) * np.log(1 - pc)), "brier": (pc - y) ** 2}
    mu = np.clip(p, 1e-6, None)
    dev = 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))
    return {"devianza_poisson": dev, "ecm": (y - mu) ** 2, "mae": np.abs(y - mu)}


def bootstrap_hospitales(tarea: str, y: np.ndarray, hospital: np.ndarray, preds: dict[str, np.ndarray], replicas: int, semilla: int) -> pd.DataFrame:
    """Remuestreo de hospitales completos: cada réplica sortea hospitales con reposición y cada egreso pesa cuántas veces salió su hospital.
    Mismos hospitales sorteados para todos los modelos en cada réplica (diferencias pareadas)."""
    y = np.asarray(y, float)
    _, inv = np.unique(np.asarray(hospital).astype(str), return_inverse=True)
    nh = int(inv.max()) + 1
    rng = np.random.default_rng(semilla)
    cuentas = np.stack([np.bincount(rng.integers(0, nh, nh), minlength=nh) for _ in range(replicas)]).astype(float)
    n_h = np.bincount(inv, minlength=nh).astype(float)
    salida = []
    for nombre, p in preds.items():
        p = np.asarray(p, float)
        res = {}
        for k, v in perdidas_por_fila(tarea, y, p).items():
            s_h = np.bincount(inv, weights=v, minlength=nh)
            val = (cuentas @ s_h) / (cuentas @ n_h)
            res["rmse" if k == "ecm" else k] = np.sqrt(val) if k == "ecm" else val
        if tarea == "mortalidad":
            res["pr_auc"], res["auc"] = _auc_ponderados(y, p, inv, cuentas)
        o_h = np.bincount(inv, weights=y, minlength=nh)
        e_h = np.bincount(inv, weights=p, minlength=nh)
        res["oe_global"] = (cuentas @ o_h) / (cuentas @ e_h)
        for r in range(replicas):
            salida.append({"replica": r, "modelo": nombre, **{k: float(v[r]) for k, v in res.items()}})
    return pd.DataFrame(salida)


def _auc_ponderados(y: np.ndarray, p: np.ndarray, inv: np.ndarray, cuentas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    orden = np.argsort(-p, kind="stable")
    yo, io = y[orden], inv[orden]
    asc = orden[::-1]
    ya, ia = y[asc], inv[asc]
    pr, auc = np.zeros(len(cuentas)), np.zeros(len(cuentas))
    for r, c in enumerate(cuentas):
        w = c[io]
        tp = np.cumsum(w * yo)
        tot = np.cumsum(w)
        pos = w * yo
        pr[r] = float(np.sum(np.divide(pos * tp, tot, out=np.zeros_like(tp), where=tot > 0)) / max(tp[-1], EPS))
        wa = c[ia]
        neg_antes = np.cumsum(wa * (1 - ya)) - wa * (1 - ya)
        auc[r] = float(np.sum(wa * ya * neg_antes) / max(np.sum(wa * ya) * np.sum(wa * (1 - ya)), EPS))
    return pr, auc


def ic(serie) -> tuple[float, float]:
    return float(np.quantile(serie, 0.025)), float(np.quantile(serie, 0.975))


# ------------------------------------------------------------------------------------------------ reescalado anual (DF4-2)
def reescalar(y: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, float]:
    """Multiplica el esperado de un año por observado/esperado nacional: el O/E nacional queda en 1 y cada hospital se compara con el promedio
    nacional del año. Devuelve el esperado reescalado y el factor (que es el O/E nacional antes de reescalar)."""
    f = float(np.sum(y) / np.sum(e))
    return np.asarray(e, float) * f, f
