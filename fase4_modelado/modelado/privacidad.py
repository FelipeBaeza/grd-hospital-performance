"""Escaneo de privacidad de las salidas (criterio DT04 de la Fase 2): sin valores con forma de RUT, sin fechas completas y sin celdas de 1 a 9 casos."""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

RE_RUT = re.compile(r"\b\d{1,2}\.?\d{3}\.?\d{3}-[\dkK]\b")
RE_FECHA = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{2}-\d{2}-\d{4}|\d{2}/\d{2}/\d{4})\b")
EXTENSIONES = {".csv", ".json", ".md", ".sql", ".txt"}
COLUMNAS_CONTEO = re.compile(
    r"^(n|n_.*|.*_n|casos|conteo|filas.*|hospitales.*|observado|observados|observada|observadas|muertes|fallecidos|egresos|.*_egresos|egresos_.*|eventos)$",
    re.I,
)
# Conteos de establecimientos (no son conteos de personas; DT04 se aplica a personas)
COLUMNAS_ESTABLECIMIENTOS = frozenset({"n_dif_005", "n_dif_010"})
_COLS_RAZON = ("razon_oe", "oe")


def _parse_numero(valor: str) -> float | None:
    s = valor.strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _es_conteo_pequeno(valor: str, minimo: int = 10) -> bool:
    """Verdadero si el texto representa un entero entre 1 y ``minimo - 1`` (acepta tanto «2» como «2.0»). El cero no se marca."""
    v = _parse_numero(valor)
    return v is not None and v.is_integer() and 1 <= int(v) < minimo


def escanear_texto(texto: str) -> dict[str, int]:
    return {"rut": len(RE_RUT.findall(texto)), "fechas": len(RE_FECHA.findall(texto))}


def hallazgos_celdas_csv(ruta: Path, minimo: int = 10, excluir: tuple[str, ...] = ()) -> list[dict]:
    """Lista cada celda con conteo entre 1 y ``minimo - 1`` (entero o decimal entero) o reconstruible por ``razon_oe * esperado``."""
    encontrados: list[dict] = []
    excluir_set = set(excluir) | COLUMNAS_ESTABLECIMIENTOS
    with open(ruta, newline="", encoding="utf8") as f:
        lector = csv.reader(f)
        try:
            cab = next(lector)
        except StopIteration:
            return []
        idx = [i for i, c in enumerate(cab) if COLUMNAS_CONTEO.match(c) and c not in excluir_set]
        pos = {c.lower(): i for i, c in enumerate(cab)}
        i_obs = pos.get("observado") if "observado" in pos else pos.get("observadas")
        i_esp = pos.get("esperado") if "esperado" in pos else pos.get("esperadas")
        i_raz = next((pos[k] for k in _COLS_RAZON if k in pos), None)
        for num_fila, fila in enumerate(lector, start=2):
            for i in idx:
                if i < len(fila) and _es_conteo_pequeno(fila[i], minimo):
                    encontrados.append({"fila": num_fila, "columna": cab[i], "valor": fila[i], "motivo": "celda_pequena"})
            if i_obs is not None and i_esp is not None and i_raz is not None and max(i_obs, i_esp, i_raz) < len(fila):
                if _parse_numero(fila[i_obs]) is None and _parse_numero(fila[i_esp]) is not None and _parse_numero(fila[i_raz]) is not None:
                    encontrados.append({"fila": num_fila, "columna": cab[i_raz], "valor": fila[i_raz], "motivo": "reconstruible_por_razon"})
    return encontrados


def celdas_pequenas_csv(ruta: Path, minimo: int = 10, excluir: tuple[str, ...] = ()) -> int:
    """Cuenta celdas de conteo entre 1 y minimo-1 (enteras o decimales enteras) y fugas derivadas en un CSV."""
    return len(hallazgos_celdas_csv(ruta, minimo, excluir))


def suprimir_tabla_conteos(
    df: pd.DataFrame,
    col_conteo: str = "observado",
    dependientes: tuple[str, ...] = ("razon_oe", "oe"),
    minimo: int = 10,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Aplica supresión primaria, complementaria y de columnas dependientes (criterio DT04 / regla de la Fase 2).

    - Primaria: anula (``NaN``) las celdas de ``col_conteo`` con ``1 <= valor < minimo`` (el 0 se conserva).
    - Complementaria: si queda una sola celda oculta, o varias celdas ocultas cuya suma es ``1 <= suma < minimo`` (deducible si el lector
      conoce el total), oculta además la celda visible positiva de menor valor hasta que ninguna celda pequeña sea despejable por resta.
    - Dependientes: en toda fila con ``col_conteo`` oculto, anula ``dependientes`` (p. ej. ``razon_oe``) para evitar reconstruir ``observado = razon_oe * esperado``.
    """
    out = df.copy()
    if col_conteo not in out.columns or out.empty:
        return out, {"primarias": 0, "complementarias": 0}
    vals = pd.to_numeric(out[col_conteo], errors="coerce").to_numpy(dtype=float)
    validos = ~np.isnan(vals)
    primaria = validos & (vals >= 1) & (vals < minimo)
    if not primaria.any():
        return out, {"primarias": 0, "complementarias": 0}
    oculta = primaria.copy()
    complementarias = 0
    n_validos = int(validos.sum())
    while True:
        k = int(oculta.sum())
        if k >= n_validos:
            break
        suma_oculta = float(vals[oculta].sum())
        necesita = (k == 1 and n_validos >= 2) or (k >= 2 and 1 <= suma_oculta < minimo)
        if not necesita:
            break
        visibles = np.flatnonzero(validos & ~oculta)
        if len(visibles) == 0:
            break
        positivos = [i for i in visibles if vals[i] > 0]
        candidatos = positivos if positivos else list(visibles)
        elegida = min(candidatos, key=lambda i: (vals[i], i))
        oculta[elegida] = True
        complementarias += 1
    out[col_conteo] = out[col_conteo].astype(float)
    out.loc[oculta, col_conteo] = np.nan
    for dep in dependientes:
        if dep in out.columns:
            out[dep] = out[dep].astype(float)
            out.loc[oculta, dep] = np.nan
    return out, {"primarias": int(primaria.sum()), "complementarias": complementarias}


def escanear_carpeta(raiz: Path | str, minimo: int = 10, excluir_archivos: tuple[str, ...] = ()) -> list[dict]:
    """Una fila por archivo con hallazgos de RUT, fechas completas o celdas pequeñas."""
    hallazgos = []
    for ruta in sorted(Path(raiz).rglob("*")):
        if not ruta.is_file() or ruta.suffix.lower() not in EXTENSIONES or ruta.name in excluir_archivos:
            continue
        texto = ruta.read_text(encoding="utf8", errors="replace")
        r = escanear_texto(texto)
        pequenas = celdas_pequenas_csv(ruta, minimo) if ruta.suffix.lower() == ".csv" else 0
        if r["rut"] or r["fechas"] or pequenas:
            hallazgos.append({"archivo": str(ruta.relative_to(raiz)), "rut": r["rut"], "fechas": r["fechas"], "celdas_pequenas": pequenas})
    return hallazgos
