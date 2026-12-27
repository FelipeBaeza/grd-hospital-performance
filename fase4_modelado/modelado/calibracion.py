"""Recalibración global con el año de calibración (2023). Nunca por hospital: el recalibrador solo recibe la predicción del modelo
(y la edad en ``CurvaRiesgoEdad``).

Observación 3 del profesor: toda cifra de 2023 sale de predicciones recalibradas FUERA DE MUESTRA (5 bloques contiguos por fecha de
ingreso; cada bloque se recalibra con los otros cuatro). El recalibrador final se ajusta con todo 2023 y es el que se aplica en el año de prueba.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.preprocessing import SplineTransformer

from .metricas import EPS, _logit, _sigmoid, metricas_estadia, metricas_mortalidad, pendiente_calibracion


class FueraDeAnio(ValueError):
    """El recalibrador recibió filas que no son del año de calibración."""


def exigir_anio(anios, anio: int) -> None:
    if set(np.unique(anios)) != {anio}:
        raise FueraDeAnio(f"el recalibrador solo se ajusta con filas de {anio}")


class Platt:
    """p' = sigmoide(a + b · logit(p)): dos parámetros."""
    nombre = "platt"

    def fit(self, p, y, edad=None):
        self.b, self.a = pendiente_calibracion(np.asarray(y, float), np.asarray(p, float))
        return self

    def transformar(self, p, edad=None):
        return _sigmoid(self.a + self.b * _logit(np.asarray(p, float)))


class IsotonicaProb:
    nombre = "isotonica"

    def fit(self, p, y, edad=None):
        self.iso = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip", increasing=True).fit(np.asarray(p, float), np.asarray(y, float))
        return self

    def transformar(self, p, edad=None):
        return self.iso.predict(np.asarray(p, float))


class CurvaRiesgoEdad:
    """Recalibración de mortalidad v1.1 (E1 de la ronda 8): curva spline cúbica del logit(p) (5 nudos cuantílicos,
    extrapolación lineal) + logit(p) lineal + indicadoras para 18–29 y 30–39 años; LogisticRegression(C=1e6, lbfgs, max_iter=2000).
    Recibe únicamente la predicción cruda y la edad; nunca el hospital."""
    nombre = "curva_riesgo_edad"

    @staticmethod
    def _logit_clip(p: np.ndarray) -> np.ndarray:
        pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return np.log(pc / (1.0 - pc)).reshape(-1, 1)

    @staticmethod
    def _indicadoras_joven(edad: np.ndarray) -> np.ndarray:
        e = np.asarray(edad, dtype=np.float64).reshape(-1)
        i_18_29 = ((e > 17.0) & (e <= 29.0)).astype(np.float64)
        i_30_39 = ((e > 29.0) & (e <= 39.0)).astype(np.float64)
        return np.column_stack([i_18_29, i_30_39])

    def fit(self, p, y, edad=None):
        if edad is None:
            raise ValueError("CurvaRiesgoEdad requiere el vector de edad")
        z = self._logit_clip(p)
        self.sp_ = SplineTransformer(
            n_knots=5, degree=3, knots="quantile", include_bias=False, extrapolation="linear"
        )
        b = self.sp_.fit_transform(z)
        ind = self._indicadoras_joven(edad)
        x = np.hstack([z, b, ind])
        self.clf_ = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            self.clf_.fit(x, np.asarray(y, dtype=np.int8))
            self.advertencias_ = [str(m.message) for m in w]
        self.n_iter_ = int(np.max(self.clf_.n_iter_))
        self.max_iter_ = int(self.clf_.max_iter)
        self.convergio_ = (len(self.advertencias_) == 0) and (self.n_iter_ < self.max_iter_)
        return self

    def transformar(self, p, edad=None) -> np.ndarray:
        if edad is None:
            raise ValueError("CurvaRiesgoEdad requiere el vector de edad")
        z = self._logit_clip(p)
        b = self.sp_.transform(z)
        ind = self._indicadoras_joven(edad)
        x = np.hstack([z, b, ind])
        return self.clf_.predict_proba(x)[:, 1].astype(np.float64)


class FactorUnico:
    """mu' = f · mu, con f = suma observada / suma predicha."""
    nombre = "factor"

    def fit(self, mu, y, edad=None):
        self.f = float(np.sum(y) / np.sum(mu))
        return self

    def transformar(self, mu, edad=None):
        return np.asarray(mu, float) * self.f


class IsotonicaMedia:
    nombre = "isotonica"

    def fit(self, mu, y, edad=None):
        self.iso = IsotonicRegression(y_min=0.05, out_of_bounds="clip", increasing=True).fit(np.asarray(mu, float), np.asarray(y, float))
        return self

    def transformar(self, mu, edad=None):
        return self.iso.predict(np.asarray(mu, float))


class CurvaMedia:
    """Recalibración de estadía v1.1 (R2_Curva de la ronda 6): regresión de Poisson sobre base spline cúbica
    (5 nudos cuantílicos, extrapolación lineal) de log(mu) + log(mu) lineal; PoissonRegressor(alpha=1e-6, max_iter=2000)."""
    nombre = "curva_media"

    @staticmethod
    def _log_clip(mu: np.ndarray) -> np.ndarray:
        return np.log(np.clip(np.asarray(mu, dtype=np.float64), 1e-6, None)).reshape(-1, 1)

    def fit(self, mu, y, edad=None):
        z = self._log_clip(mu)
        self.sp_ = SplineTransformer(
            n_knots=5, degree=3, knots="quantile", include_bias=False, extrapolation="linear"
        )
        b = self.sp_.fit_transform(z)
        x = np.hstack([z, b])
        self.reg_ = PoissonRegressor(alpha=1e-6, max_iter=2000)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            self.reg_.fit(x, np.asarray(y, dtype=np.float64))
            self.advertencias_ = [str(m.message) for m in w]
        self.n_iter_ = int(np.max(self.reg_.n_iter_))
        self.max_iter_ = int(self.reg_.max_iter)
        self.convergio_ = (len(self.advertencias_) == 0) and (self.n_iter_ < self.max_iter_)
        return self

    def transformar(self, mu, edad=None) -> np.ndarray:
        z = self._log_clip(mu)
        x = np.hstack([z, self.sp_.transform(z)])
        return np.clip(np.asarray(self.reg_.predict(x), dtype=np.float64), 1e-6, None)


METODOS = {
    "mortalidad": [Platt, IsotonicaProb, CurvaRiesgoEdad],
    "estadia": [FactorUnico, IsotonicaMedia, CurvaMedia],
}


def clase_metodo(tarea: str, nombre: str):
    return next(c for c in METODOS[tarea] if c.nombre == nombre)


def bloques_temporales(fechas, k: int) -> np.ndarray:
    """k bloques contiguos de igual tamaño según la fecha de ingreso (empates por orden de fila; una fecha faltante va al último bloque)."""
    orden = pd.Series(np.asarray(fechas)).rank(method="first", na_option="bottom")
    return pd.qcut(orden, k, labels=False).to_numpy()


def fuera_de_muestra(
    pred: np.ndarray,
    y: np.ndarray,
    bloques: np.ndarray,
    clase,
    edad: np.ndarray | None = None,
) -> np.ndarray:
    """Ajusta con k-1 bloques y predice el restante: todas las predicciones resultantes son fuera de muestra."""
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    bloques = np.asarray(bloques)
    edad_arr = None if edad is None else np.asarray(edad, dtype=np.float64)
    oof = np.zeros(len(pred), dtype=np.float64)
    for b in np.unique(bloques):
        fuera = bloques == b
        cal = clase()
        if edad_arr is None:
            cal.fit(pred[~fuera], y[~fuera])
            oof[fuera] = cal.transformar(pred[fuera])
        else:
            cal.fit(pred[~fuera], y[~fuera], edad_arr[~fuera])
            oof[fuera] = cal.transformar(pred[fuera], edad_arr[fuera])
    return oof


def metricas(tarea: str, y, p) -> dict:
    return metricas_mortalidad(y, p) if tarea == "mortalidad" else metricas_estadia(y, p)


def comparar_metodos(tarea: str, pred: np.ndarray, y: np.ndarray, bloques: np.ndarray, empate: float) -> dict:
    """Mide Platt/factor e isotónica fuera de muestra (y «sin calibrar»). Gana el de mejor Brier (mortalidad) o devianza (estadía);
    si la mejora relativa del más complejo no supera ``empate``, se queda el más simple."""
    clave = "brier" if tarea == "mortalidad" else "devianza_poisson"
    resultados = {"sin_calibrar": metricas(tarea, y, pred)}
    oofs = {}
    par = METODOS[tarea][:2]
    for clase in par:
        oofs[clase.nombre] = fuera_de_muestra(pred, y, bloques, clase)
        resultados[clase.nombre] = metricas(tarea, y, oofs[clase.nombre])
    simple, complejo = (c.nombre for c in par)
    s, c = resultados[simple][clave], resultados[complejo][clave]
    elegido = complejo if (s - c) / s > empate else simple
    return {"metricas": resultados, "elegido": elegido, "oof": oofs}


def ajustar_final(
    tarea: str,
    nombre: str,
    pred: np.ndarray,
    y: np.ndarray,
    anios: np.ndarray,
    anio_calibracion: int,
    edad: np.ndarray | None = None,
):
    """Recalibrador definitivo: se ajusta con todo el año de calibración y solo con él."""
    exigir_anio(anios, anio_calibracion)
    cal = clase_metodo(tarea, nombre)()
    if edad is None:
        return cal.fit(pred, y)
    return cal.fit(pred, y, edad)
