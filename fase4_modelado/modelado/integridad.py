"""Controles de integridad de la Fase 4 v1.1: ¿se puede adivinar el hospital con los 34 predictores?, contribuciones por variable y
coherencia clínica (edad y número de comorbilidades de las 26 de Elixhauser).

F4-12: la prueba usa el log loss multiclase en 2023 y lo compara con un modelo que solo ve edad y sexo: cuánto MÁS informan los 34
predictores del modelo sobre el hospital. Se mide con y sin las variables condicionales.
"""
from __future__ import annotations

import inspect

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedShuffleSplit

from .config import Reglas
from .datos import CONDICIONALES, ELIX, PREDICTORES, X, submuestra

MULTI_TASA_APRENDIZAJE = 0.05
MULTI_NUM_HOJAS = 15
MULTI_MIN_HIJOS = 100
MULTI_REG_LAMBDA = 10.0
MULTI_MAX_DELTA_STEP = 1.0
MULTI_CAT_SMOOTH = 50.0
MULTI_SUBMUESTRA = 0.8
MULTI_COLSAMPLE = 0.8
MULTI_RONDAS_PARADA = 10
MULTI_FRAC_VALIDACION = 0.2
MULTI_LOG_TEMP_MIN = -2.0
MULTI_LOG_TEMP_MAX = 3.0


def _dividir_validacion_interna(ent: pd.DataFrame, semilla: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa ``ent`` (2019–2022) en entrenamiento y validación interna para parada temprana y calibración de temperatura, sin tocar 2023."""
    anios = sorted(ent["ANIO_EGRESO"].unique())
    if len(anios) >= 2:
        ult = anios[-1]
        m_val = ent["ANIO_EGRESO"].to_numpy() == ult
        tr, va = ent[~m_val], ent[m_val]
        if len(va) >= max(20, int(0.1 * len(ent))) and tr["COD_HOSPITAL"].nunique() == ent["COD_HOSPITAL"].nunique():
            return tr, va
    y = ent["COD_HOSPITAL"].astype(str).to_numpy()
    conteos = pd.Series(y).value_counts()
    if len(conteos) >= 2 and int(conteos.min()) >= 2:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=MULTI_FRAC_VALIDACION, random_state=semilla)
        idx_tr, idx_va = next(sss.split(np.zeros(len(ent)), y))
        return ent.iloc[idx_tr], ent.iloc[idx_va]
    rng = np.random.default_rng(semilla)
    orden = rng.permutation(len(ent))
    corte = max(1, int(len(ent) * (1.0 - MULTI_FRAC_VALIDACION)))
    return ent.iloc[orden[:corte]], ent.iloc[orden[corte:]]


def _logits_multiclase(modelo: lgb.LGBMClassifier, x: pd.DataFrame, n_clases: int) -> np.ndarray:
    bruto = np.asarray(modelo.predict(x, raw_score=True), dtype=float)
    if bruto.ndim == 1:
        bruto = np.column_stack([-bruto, bruto])
    if bruto.shape[1] != n_clases:
        raise RuntimeError(f"forma de logits inesperada: {bruto.shape} para {n_clases} clases")
    return bruto


def _ajustar_temperatura(logits_val: np.ndarray, y_val: np.ndarray, n_clases: int) -> float:
    etiquetas = list(range(n_clases))

    def objetivo(log_t: float) -> float:
        p = softmax(logits_val / float(np.exp(log_t)), axis=1)
        return float(log_loss(y_val, p, labels=etiquetas))

    res = minimize_scalar(objetivo, bounds=(MULTI_LOG_TEMP_MIN, MULTI_LOG_TEMP_MAX), method="bounded")
    return float(np.exp(res.x))


def _n_hilos(reglas: Reglas) -> int:
    if hasattr(reglas, "modelos") and "n_hilos" in reglas.modelos:
        return int(reglas.modelos["n_hilos"])
    if hasattr(reglas, "ajuste") and "n_hilos" in reglas.ajuste:
        return int(reglas.ajuste["n_hilos"])
    return 2


def _multiclase(ent: pd.DataFrame, cal: pd.DataFrame, cols: list[str], reglas: Reglas) -> tuple[float, float]:
    i = reglas.integridad
    semilla = reglas.semilla["maestra"]
    clases = sorted(ent["COD_HOSPITAL"].astype(str).unique())
    n_clases = len(clases)
    codigo = {c: k for k, c in enumerate(clases)}
    cal = cal[cal["COD_HOSPITAL"].astype(str).isin(codigo)]
    tr, va = _dividir_validacion_interna(ent, semilla)
    y_tr = tr["COD_HOSPITAL"].astype(str).map(codigo).to_numpy()
    y_va = va["COD_HOSPITAL"].astype(str).map(codigo).to_numpy()
    y_cal = cal["COD_HOSPITAL"].astype(str).map(codigo).to_numpy()
    min_hijos = min(MULTI_MIN_HIJOS, max(10, len(tr) // max(2 * n_clases, 1)))
    m = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=n_clases,
        n_estimators=i["iteraciones"],
        learning_rate=MULTI_TASA_APRENDIZAJE,
        num_leaves=MULTI_NUM_HOJAS,
        min_child_samples=min_hijos,
        reg_lambda=MULTI_REG_LAMBDA,
        max_delta_step=MULTI_MAX_DELTA_STEP,
        cat_smooth=MULTI_CAT_SMOOTH,
        subsample=MULTI_SUBMUESTRA,
        subsample_freq=1,
        colsample_bytree=MULTI_COLSAMPLE,
        n_jobs=_n_hilos(reglas),
        random_state=semilla,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )
    x_tr, x_va, x_cal = X(tr, cols), X(va, cols), X(cal, cols)
    evaluacion = {"eval_X": (x_va,), "eval_y": (y_va,)} if "eval_X" in inspect.signature(m.fit).parameters else {"eval_set": [(x_va, y_va)]}
    m.fit(x_tr, y_tr, **evaluacion, callbacks=[lgb.early_stopping(MULTI_RONDAS_PARADA, verbose=False)])
    temp = _ajustar_temperatura(_logits_multiclase(m, x_va, n_clases), y_va, n_clases)
    prob = softmax(_logits_multiclase(m, x_cal, n_clases) / temp, axis=1)
    return float(log_loss(y_cal, prob, labels=list(range(n_clases)))), float((prob.argmax(axis=1) == y_cal).mean())


def prueba_identificacion_hospital(df: pd.DataFrame, reglas: Reglas) -> pd.DataFrame:
    """Entrena con una muestra de 2019–2022 y mide en una muestra de 2023. Tres modelos auxiliares: solo edad y sexo (referencia), los 34
    predictores y los predictores sin las condicionales. ``ganancia_bits`` = cuánto baja el log loss frente a la referencia, en bits por egreso."""
    i = reglas.integridad
    semilla = reglas.semilla["maestra"]
    ent = df[df["ANIO_EGRESO"].isin(reglas.particion["anios_entrenamiento"])]
    cal = df[df["ANIO_EGRESO"] == reglas.particion["anio_calibracion"]]
    ent = ent[submuestra(len(ent), min(1.0, i["muestra_entrenamiento"] / len(ent)), semilla)]
    cal = cal[submuestra(len(cal), min(1.0, i["muestra_evaluacion"] / len(cal)), semilla + 1)]
    conocidos = set(ent["COD_HOSPITAL"].astype(str).unique())
    cal = cal[cal["COD_HOSPITAL"].astype(str).isin(conocidos)]
    filas = []
    ref = None
    for nombre, cols in (("solo edad y sexo", ["EDAD_ANIOS", "SEXO"]), ("34 predictores", PREDICTORES),
                         ("sin condicionales", [c for c in PREDICTORES if c not in CONDICIONALES])):
        ll, acc = _multiclase(ent, cal, cols, reglas)
        ref = ll if ref is None else ref
        filas.append({"modelo_auxiliar": nombre, "predictores_usados": len(cols), "log_loss_multiclase": ll, "exactitud_top1": acc,
                      "ganancia_bits": (ref - ll) / np.log(2)})
    t = pd.DataFrame(filas)
    t["n_hospitales"] = int(len(conocidos))
    t["n_evaluacion"] = int(len(cal))
    return t


def contribuciones(modelo, df: pd.DataFrame, n: int, semilla: int) -> pd.DataFrame:
    """Contribución media absoluta de cada variable (valores SHAP nativos de LightGBM; en los lineales, |coeficiente| × desviación de cada columna,
    repartiendo las interacciones entre las variables que las forman)."""
    muestra = df[submuestra(len(df), min(1.0, n / len(df)), semilla)]
    x = X(muestra, modelo.cols)
    if modelo.tipo == "lightgbm":
        c = modelo.objeto.predict(x, pred_contrib=True)[:, :-1]
        valores, nombres = np.abs(c).mean(axis=0), list(x.columns)
    else:
        pipe = modelo.objeto
        pre = pipe["pre"]
        z = pre.transform(x)
        z = z.tocsc() if hasattr(z, "tocsc") else z
        coef = pipe["m"].coef_.ravel()
        media = np.asarray(z.mean(axis=0)).ravel()
        cuad = np.asarray(z.multiply(z).mean(axis=0)).ravel() if hasattr(z, "multiply") else (np.asarray(z) ** 2).mean(axis=0)
        sd = np.sqrt(np.clip(cuad - media ** 2, 0, None))
        por_var: dict[str, float] = {}
        origenes = getattr(pre, "origen_columnas_", None)
        if origenes is not None and len(origenes) == len(coef):
            for vars_col, c_, s_ in zip(origenes, coef, sd):
                peso = abs(float(c_)) * float(s_)
                if not vars_col:
                    continue
                parte = peso / len(vars_col)
                for var in vars_col:
                    por_var[var] = por_var.get(var, 0.0) + parte
        else:
            for nombre, c_, s_ in zip(pre.get_feature_names_out(), coef, sd):
                base = nombre.split("__", 1)[1]
                var = next((p for p in modelo.cols if base == p or base.startswith(p + "_")), base)
                por_var[var] = por_var.get(var, 0.0) + abs(float(c_)) * float(s_)
        nombres, valores = list(por_var), np.array(list(por_var.values()), dtype=float)
    t = pd.DataFrame({"variable": nombres, "contribucion_media_abs": valores}).sort_values("contribucion_media_abs", ascending=False)
    total = float(t["contribucion_media_abs"].sum())
    t["proporcion"] = t["contribucion_media_abs"] / total if total > 0 else 0.0
    return t.reset_index(drop=True)


def coherencia(df: pd.DataFrame, pred: np.ndarray, minimo: int = 10) -> dict[str, pd.DataFrame]:
    """Observado y predicho por tramo de edad y por número de condiciones de Elixhauser (de las 26 sin sospechosas; sin celdas de menos de ``minimo`` egresos)."""
    d = pd.DataFrame({"y": df["y"].to_numpy(), "pred": pred, "edad": df["EDAD_ANIOS"].to_numpy()})
    cols_elix = [c for c in ELIX if c in df.columns]
    d["n_elix"] = df[cols_elix].sum(axis=1).to_numpy()
    d["tramo_edad"] = pd.cut(d["edad"], [17, 29, 39, 49, 59, 69, 79, 89, 250], labels=["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89", "90+"])
    d["n_condiciones"] = pd.cut(d["n_elix"], [-1, 0, 1, 2, 3, 100], labels=["0", "1", "2", "3", "4 o más"])
    salida = {}
    for nombre, col in (("edad", "tramo_edad"), ("comorbilidad", "n_condiciones")):
        t = d.groupby(col, observed=True).agg(n=("y", "size"), observado=("y", "sum"), esperado=("pred", "sum")).reset_index().rename(columns={col: "grupo"})
        t = t[t["n"] >= minimo]
        t["razon_oe"] = t["observado"] / t["esperado"]
        salida[nombre] = t
    return salida
