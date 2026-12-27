"""Candidatos de la Fase 4 v1.1: logística/Poisson simple y ampliada (con 10 combinaciones) y LightGBM para sensibilidad.

Los codificadores lineales (``logistica_simple``, ``logistica_ampliada``, ``poisson_simple``, ``poisson_ampliada``) se portan
exactamente de las rondas exploratorias 3 y 6 (matrices CSR float64, mismo orden de columnas y mismos parámetros de sklearn):
  - ``logistica_simple`` (= L2s): base + curva de edad x tipo de ingreso + NCOM (tope 4) + NCOM x tipo de ingreso; LogisticRegression(max_iter=3000).
  - ``logistica_ampliada`` (= L5s_K10): ``logistica_simple`` + 10 combinaciones de variables; LogisticRegression(max_iter=3000).
  - ``poisson_simple`` (= P0s): solo preproceso base (sin interacciones ni NCOM); PoissonRegressor(max_iter=2000).
  - ``poisson_ampliada`` (= P5s_K10): base + curva de edad x tipo de ingreso + NCOM (tope 4) + NCOM x tipo de ingreso + 10 combinaciones; PoissonRegressor(max_iter=2000).
  - ``lightgbm``: sensibilidad con 34 predictores e hiperparámetros de la v1.0.
"""
from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from .datos import BINARIAS_FASE1, CATEGORICAS, NUMERICAS, PREDICTORES, X

TIPOS_LINEALES = ("logistica_simple", "logistica_ampliada", "poisson_simple", "poisson_ampliada")
SIMPLE = {"mortalidad": "logistica_simple", "estadia": "poisson_simple"}
AMPLIADA = {"mortalidad": "logistica_ampliada", "estadia": "poisson_ampliada"}
CON_FALTANTES = ("NIVEL_CUIDADO_INGRESO",)          # binaria que puede venir vacía (solo en S2)

_CAT_SET = set(CATEGORICAS)
_NUM_SET = set(NUMERICAS)
_BIN_SET = set(BINARIAS_FASE1) | set(CON_FALTANTES)


class ConvergenciaError(RuntimeError):
    """Un modelo lineal no convergió dentro de ``max_iter``."""


def preproceso_lineal(cols: list[str]) -> ColumnTransformer:
    """Codificación base para los modelos lineales. Todo lo que se aprende (categorías, nudos de la curva de edad) se aprende al ajustar, solo
    con el entrenamiento. Las binarias que pueden venir vacías se imputan con 0 y llevan una marca de faltante."""
    cat = [c for c in CATEGORICAS if c in cols]
    num = [c for c in NUMERICAS if c in cols]
    falt = [c for c in CON_FALTANTES if c in cols]
    binr = [c for c in cols if c not in cat and c not in num and c not in falt]
    partes = [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32), cat)] if cat else []
    if num:
        partes += [("edad_lineal", StandardScaler(), num),
                   ("edad_curva", SplineTransformer(n_knots=6, degree=3, include_bias=False, extrapolation="constant"), num)]
    if falt:
        partes.append(("faltante", SimpleImputer(strategy="constant", fill_value=0, add_indicator=True), falt))
    if binr:
        partes.append(("bin", "passthrough", binr))
    return ColumnTransformer(partes, sparse_threshold=1.0)


def _codificar_cat(serie: pd.Series, mapa: dict[str, int]) -> np.ndarray:
    if isinstance(serie.dtype, pd.CategoricalDtype):
        lut = np.array([mapa.get(str(c), -1) for c in serie.cat.categories], dtype=np.int32)
        cod = serie.cat.codes.to_numpy()
        out = np.full(len(cod), -1, dtype=np.int32)
        ok = cod >= 0
        out[ok] = lut[cod[ok]]
        return out
    return serie.astype(str).map(mapa).fillna(-1).to_numpy(dtype=np.int32)


def _interaccion_spline_cat(S: np.ndarray, serie_cat: pd.Series, mapa: dict[str, int]) -> sparse.csr_matrix:
    n, b = S.shape
    k = len(mapa)
    if k == 0 or n == 0:
        return sparse.csr_matrix((n, k * b), dtype=np.float64)
    codes = _codificar_cat(serie_cat, mapa)
    valid = codes >= 0
    n_valid = int(valid.sum())
    idx_dtype = np.int32 if (n_valid * b < 2_000_000_000) else np.int64
    counts = np.where(valid, b, 0).astype(idx_dtype)
    indptr = np.empty(n + 1, dtype=idx_dtype)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    if n_valid == 0:
        return sparse.csr_matrix((n, k * b), dtype=np.float64)
    base = (codes[valid].astype(np.int32) * b)[:, None]
    indices = (base + np.arange(b, dtype=np.int32)[None, :]).ravel()
    data = np.ascontiguousarray(S[valid], dtype=np.float64).ravel()
    mat = sparse.csr_matrix((data, indices, indptr), shape=(n, k * b), dtype=np.float64)
    mat.eliminate_zeros()
    return mat


def _interaccion_spline_bin(S: np.ndarray, serie_bin: pd.Series) -> sparse.csr_matrix:
    n, b = S.shape
    if n == 0:
        return sparse.csr_matrix((0, b), dtype=np.float64)
    v = serie_bin.to_numpy(dtype=np.float64)
    valid = v != 0.0
    n_valid = int(valid.sum())
    idx_dtype = np.int32 if (n_valid * b < 2_000_000_000) else np.int64
    counts = np.where(valid, b, 0).astype(idx_dtype)
    indptr = np.empty(n + 1, dtype=idx_dtype)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    if n_valid == 0:
        return sparse.csr_matrix((n, b), dtype=np.float64)
    indices = np.tile(np.arange(b, dtype=np.int32), n_valid)
    data = np.ascontiguousarray(S[valid] * v[valid, None], dtype=np.float64).ravel()
    mat = sparse.csr_matrix((data, indices, indptr), shape=(n, b), dtype=np.float64)
    mat.eliminate_zeros()
    return mat


def _combo_str(a: pd.Series, b: pd.Series) -> np.ndarray:
    return (a.astype(str) + "|" + b.astype(str)).to_numpy(dtype=object).reshape(-1, 1)


def _tipo_var(v: str) -> str:
    if v in _NUM_SET:
        return "num"
    if v in _CAT_SET:
        return "cat"
    if v in _BIN_SET:
        return "bin"
    raise ValueError(f"tipo de variable desconocido: {v}")


class CodificadorLineal(BaseEstimator, TransformerMixin):
    """Codificador CSR float64 unificado para ``logistica_simple`` (L2s), ``logistica_ampliada`` (L5s_K10),
    ``poisson_simple`` (P0s) y ``poisson_ampliada`` (P5s_K10).

    Calcula NCOM (tope 4) internamente a partir de las columnas ``ELIX_*`` presentes en ``cols_base``.
    Cuando una variante de sensibilidad omite columnas, se omiten limpiamente los términos e interacciones que las usan
    y se registran en ``terminos_omitidos_`` y ``pares_omitidos_``.
    """

    def __init__(
        self,
        cols_base: list[str],
        incluir_base_ampliada: bool = True,
        pares_extra: list[tuple[str, str]] | None = None,
        frecuencia_minima: int = 200,
    ):
        self.cols_base = list(cols_base)
        self.incluir_base_ampliada = bool(incluir_base_ampliada)
        self.pares_extra = [tuple(p) for p in pares_extra] if pares_extra else []
        self.frecuencia_minima = int(frecuencia_minima)

    def _calcular_ncom(self, X_df: pd.DataFrame) -> pd.Series:
        suma = np.clip(X_df[self.cols_elix_].to_numpy(dtype=np.int16).sum(axis=1), 0, 4).astype(np.int8)
        return pd.Series(suma, index=X_df.index, name="NCOM")

    def fit(self, X_df: pd.DataFrame, y=None):
        cols_set = set(self.cols_base)
        self.feature_names_in_ = np.asarray(self.cols_base, dtype=object)
        self.cols_elix_ = [c for c in self.cols_base if c.startswith("ELIX_")]
        self.base_ = preproceso_lineal(self.cols_base)
        self.base_.fit(X_df[self.cols_base])

        self.terminos_omitidos_: list[str] = []
        self.pares_usados_: list[tuple[str, str]] = []
        self.pares_omitidos_: list[tuple[str, str]] = []

        self.usa_spline_edad_ = False
        self.usa_edad_tipo_ = False
        self.usa_ncom_ = False
        self.usa_ncom_tipo_ = False
        self.extra_ops_: list[tuple] = []

        # Origen de cada columna base (para contribuciones por variable)
        origen_base: list[tuple[str, ...]] = []
        nombres_out: list[str] = list(self.base_.get_feature_names_out())
        for nom in nombres_out:
            suf = nom.split("__", 1)[1]
            if suf.startswith("missingindicator_"):
                var = suf[len("missingindicator_"):]
            else:
                var = next((p for p in self.cols_base if suf == p or suf.startswith(p + "_")), suf)
            origen_base.append((var,))

        if self.incluir_base_ampliada:
            tiene_edad = "EDAD_ANIOS" in cols_set
            tiene_tipo = "TIPO_INGRESO" in cols_set
            tiene_ncom = len(self.cols_elix_) > 0

            # Necesitamos spline de edad si existe EDAD_ANIOS y hay interacción edad x tipo o algún par con EDAD_ANIOS
            pares_activos_con_edad = any(
                (a in cols_set and b in cols_set) and ("EDAD_ANIOS" in (a, b)) for a, b in self.pares_extra
            )
            if tiene_edad and (tiene_tipo or pares_activos_con_edad):
                self.spline_edad_ = SplineTransformer(
                    n_knots=6, degree=3, include_bias=False, extrapolation="constant"
                )
                self.spline_edad_.fit(X_df[["EDAD_ANIOS"]])
                self.n_spline_edad_ = int(self.spline_edad_.n_features_out_)
                self.usa_spline_edad_ = True

            if tiene_edad and tiene_tipo:
                self.cats_tipo_ = sorted(X_df["TIPO_INGRESO"].astype(str).unique().tolist())
                self.map_tipo_ = {c: i for i, c in enumerate(self.cats_tipo_)}
                self.usa_edad_tipo_ = True
                for cat in self.cats_tipo_:
                    for j in range(self.n_spline_edad_):
                        nombres_out.append(f"inter__EDAD_ANIOS_x_TIPO_INGRESO_{cat}_sp{j}")
                        origen_base.append(("EDAD_ANIOS", "TIPO_INGRESO"))
            else:
                self.terminos_omitidos_.append("EDAD_ANIOS x TIPO_INGRESO")

            if tiene_ncom:
                ncom = self._calcular_ncom(X_df)
                self.ohe_ncom_ = OneHotEncoder(
                    categories=[[0, 1, 2, 3, 4]],
                    handle_unknown="ignore",
                    sparse_output=True,
                    dtype=np.float64,
                )
                self.ohe_ncom_.fit(ncom.to_frame())
                self.usa_ncom_ = True
                for k in range(5):
                    nombres_out.append(f"ncom__NCOM_{k}")
                    origen_base.append(tuple(self.cols_elix_))

                if tiene_tipo:
                    c_nt = _combo_str(ncom, X_df["TIPO_INGRESO"])
                    self.ohe_ncom_tipo_ = OneHotEncoder(
                        handle_unknown="ignore", sparse_output=True, dtype=np.float64
                    )
                    self.ohe_ncom_tipo_.fit(c_nt)
                    del c_nt
                    self.usa_ncom_tipo_ = True
                    for nom_nt in self.ohe_ncom_tipo_.get_feature_names_out(["NCOM_x_TIPO_INGRESO"]):
                        nombres_out.append(f"inter__{nom_nt}")
                        origen_base.append(("TIPO_INGRESO", *self.cols_elix_))
                else:
                    self.terminos_omitidos_.append("NCOM x TIPO_INGRESO")
            else:
                self.terminos_omitidos_.append("NCOM")
                self.terminos_omitidos_.append("NCOM x TIPO_INGRESO")

            for a, b in self.pares_extra:
                if a not in cols_set or b not in cols_set:
                    self.pares_omitidos_.append((a, b))
                    self.terminos_omitidos_.append(f"{a} x {b}")
                    continue
                ta, tb = _tipo_var(a), _tipo_var(b)
                if {ta, tb} == {"cat"} or {ta, tb} == {"cat", "bin"}:
                    c_ab = _combo_str(X_df[a], X_df[b])
                    ohe = OneHotEncoder(
                        min_frequency=self.frecuencia_minima,
                        handle_unknown="infrequent_if_exist",
                        sparse_output=True,
                        dtype=np.float64,
                    )
                    ohe.fit(c_ab)
                    del c_ab
                    self.extra_ops_.append(("ohe_combo", a, b, ohe))
                    for nom_ab in ohe.get_feature_names_out([f"{a}_x_{b}"]):
                        nombres_out.append(f"par__{nom_ab}")
                        origen_base.append((a, b))
                elif {ta, tb} == {"cat", "num"}:
                    v_cat = a if ta == "cat" else b
                    cats = sorted(X_df[v_cat].astype(str).unique().tolist())
                    self.extra_ops_.append(("spline_cat", v_cat, None, {c: i for i, c in enumerate(cats)}))
                    for cat in cats:
                        for j in range(self.n_spline_edad_):
                            nombres_out.append(f"par__EDAD_ANIOS_x_{v_cat}_{cat}_sp{j}")
                            origen_base.append(("EDAD_ANIOS", v_cat))
                elif {ta, tb} == {"bin", "num"}:
                    v_bin = a if ta == "bin" else b
                    self.extra_ops_.append(("spline_bin", v_bin, None, None))
                    for j in range(self.n_spline_edad_):
                        nombres_out.append(f"par__EDAD_ANIOS_x_{v_bin}_sp{j}")
                        origen_base.append(("EDAD_ANIOS", v_bin))
                elif {ta, tb} == {"bin"}:
                    self.extra_ops_.append(("prod_bin", a, b, None))
                    nombres_out.append(f"par__{a}_x_{b}")
                    origen_base.append((a, b))
                else:
                    raise ValueError(f"tipo de interacción no soportado: {(a, b)} ({ta}, {tb})")
                self.pares_usados_.append((a, b))

        self.nombres_out_ = np.asarray(nombres_out, dtype=object)
        self.origen_columnas_ = origen_base
        return self

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return self.nombres_out_

    def transform(self, X_df: pd.DataFrame) -> sparse.csr_matrix:
        x_base = self.base_.transform(X_df[self.cols_base])
        if not sparse.isspmatrix_csr(x_base):
            x_base = sparse.csr_matrix(x_base)
        x_base = x_base.astype(np.float64, copy=False)
        partes = [x_base]

        s_edad = None
        if self.incluir_base_ampliada:
            if self.usa_spline_edad_:
                s_edad = self.spline_edad_.transform(X_df[["EDAD_ANIOS"]]).astype(np.float64, copy=False)
            if self.usa_edad_tipo_:
                partes.append(_interaccion_spline_cat(s_edad, X_df["TIPO_INGRESO"], self.map_tipo_))
            if self.usa_ncom_:
                ncom = self._calcular_ncom(X_df)
                partes.append(self.ohe_ncom_.transform(ncom.to_frame()).tocsr().astype(np.float64, copy=False))
                if self.usa_ncom_tipo_:
                    c_nt = _combo_str(ncom, X_df["TIPO_INGRESO"])
                    partes.append(self.ohe_ncom_tipo_.transform(c_nt).tocsr().astype(np.float64, copy=False))
                    del c_nt

            for tipo_op, a, b, obj in self.extra_ops_:
                if tipo_op == "ohe_combo":
                    c_ab = _combo_str(X_df[a], X_df[b])
                    partes.append(obj.transform(c_ab).tocsr().astype(np.float64, copy=False))
                    del c_ab
                elif tipo_op == "spline_cat":
                    partes.append(_interaccion_spline_cat(s_edad, X_df[a], obj))
                elif tipo_op == "spline_bin":
                    partes.append(_interaccion_spline_bin(s_edad, X_df[a]))
                elif tipo_op == "prod_bin":
                    prod = X_df[a].to_numpy(dtype=np.float64) * X_df[b].to_numpy(dtype=np.float64)
                    col = sparse.csr_matrix(prod.reshape(-1, 1), dtype=np.float64)
                    col.eliminate_zeros()
                    partes.append(col)

        del s_edad
        out = sparse.hstack(partes, format="csr", dtype=np.float64)
        out.eliminate_zeros()
        return out


@dataclass
class Modelo:
    tarea: str
    tipo: str
    params: dict
    objeto: Any
    n_arboles: int | None = None
    cols: list[str] = field(default_factory=lambda: list(PREDICTORES))
    extra: dict = field(default_factory=dict)

    def predecir(self, df: pd.DataFrame) -> np.ndarray:
        """Probabilidad de morir (mortalidad) o estadía esperada en días (estadía), sin recalibrar."""
        if self.tipo == "constante":
            return np.full(len(df), self.objeto, dtype=np.float64)
        x = X(df, self.cols)
        if self.tipo in ("logistica_simple", "logistica_ampliada") or (self.tipo == "lightgbm" and self.tarea == "mortalidad"):
            return np.asarray(self.objeto.predict_proba(x)[:, 1], dtype=np.float64)
        return np.asarray(self.objeto.predict(x), dtype=np.float64)


def estimador_lightgbm(tarea: str, p: dict, semilla: int, n_hilos: int, n_arboles: int):
    comunes = dict(n_estimators=int(n_arboles), learning_rate=p["learning_rate"], num_leaves=int(p["num_leaves"]),
                   min_child_samples=int(p["min_child_samples"]), colsample_bytree=p["colsample"], subsample=p["subsample"], subsample_freq=1,
                   reg_alpha=p["reg_alpha"], reg_lambda=p["reg_lambda"], n_jobs=n_hilos, random_state=semilla, deterministic=True,
                   force_row_wise=True, verbose=-1)
    if tarea == "mortalidad":
        return lgb.LGBMClassifier(objective="binary", **comunes)
    extra = {"tweedie_variance_power": p["potencia"]} if p.get("objetivo") == "tweedie" else {}
    return lgb.LGBMRegressor(objective=p.get("objetivo", "poisson"), **extra, **comunes)


def entrenar(
    tipo: str,
    tarea: str,
    df: pd.DataFrame,
    params: dict,
    semilla: int,
    n_hilos: int = 2,
    n_arboles: int | None = None,
    validacion: pd.DataFrame | None = None,
    rondas: int = 50,
    max_arboles: int = 4000,
    cols: list[str] | None = None,
    combinaciones: list[tuple[str, str]] | None = None,
    frecuencia_minima: int = 200,
) -> Modelo:
    """Entrena un candidato de la Fase 4 v1.1. Los modelos lineales verifican convergencia y lanzan ``ConvergenciaError`` si no convergen."""
    cols = list(cols) if cols is not None else list(PREDICTORES)
    if tipo == "constante":
        return Modelo(tarea, tipo, {}, float(df["y"].to_numpy(dtype=np.float64).mean()), cols=cols)

    x = X(df, cols)

    if tipo in TIPOS_LINEALES:
        es_log = tipo in ("logistica_simple", "logistica_ampliada")
        incluir_amp = tipo != "poisson_simple"
        pares = combinaciones if combinaciones is not None else params.get("combinaciones")
        pares_use = [tuple(p) for p in pares] if (tipo in ("logistica_ampliada", "poisson_ampliada") and pares) else None
        min_freq = int(params.get("frecuencia_minima", frecuencia_minima))

        cod = CodificadorLineal(
            cols,
            incluir_base_ampliada=incluir_amp,
            pares_extra=pares_use,
            frecuencia_minima=min_freq,
        )
        x_tr = cod.fit_transform(x)
        if es_log:
            y_tr = df["y"].to_numpy(dtype=np.int8)
            est = LogisticRegression(C=float(params["C"]), solver="lbfgs", max_iter=3000)
        else:
            y_tr = df["y"].to_numpy(dtype=np.float64)
            est = PoissonRegressor(alpha=float(params["alpha"]), max_iter=2000)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            est.fit(x_tr, y_tr)
            adv = [str(m.message) for m in w]
        n_iter = int(np.max(est.n_iter_))
        max_iter = int(est.max_iter)
        convergio = (len(adv) == 0) and (n_iter < max_iter)
        extra = {
            "n_iter": n_iter,
            "max_iter": max_iter,
            "convergio": convergio,
            "n_columnas": int(x_tr.shape[1]),
            "terminos_omitidos": list(cod.terminos_omitidos_),
            "combinaciones_usadas": [list(p) for p in cod.pares_usados_],
            "combinaciones_omitidas": [list(p) for p in cod.pares_omitidos_],
        }
        if not convergio:
            raise ConvergenciaError(f"{tipo} ({tarea}) no convergió tras {n_iter}/{max_iter} iteraciones: {adv}")
        pipe = Pipeline([("pre", cod), ("m", est)])
        return Modelo(tarea, tipo, dict(params), pipe, cols=cols, extra=extra)

    if tipo != "lightgbm":
        raise ValueError(f"candidato desconocido: {tipo}")

    y = df["y"].to_numpy()
    if validacion is not None:
        est = estimador_lightgbm(tarea, params, semilla, n_hilos, max_arboles)
        xv, yv = X(validacion, cols), validacion["y"].to_numpy()
        evaluacion = {"eval_X": (xv,), "eval_y": (yv,)} if "eval_X" in inspect.signature(est.fit).parameters else {"eval_set": [(xv, yv)]}
        est.fit(x, y, **evaluacion, callbacks=[lgb.early_stopping(rondas, verbose=False)])
        return Modelo(tarea, tipo, dict(params), est, n_arboles=int(est.best_iteration_ or max_arboles), cols=cols)

    est = estimador_lightgbm(tarea, params, semilla, n_hilos, int(n_arboles))
    est.fit(x, y)
    return Modelo(tarea, tipo, dict(params), est, n_arboles=int(n_arboles), cols=cols)
