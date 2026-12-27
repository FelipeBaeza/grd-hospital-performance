import os

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_v] = "2"

import hashlib
from pathlib import Path

import pytest

REGISTRO_REAL_FASE3 = Path(__file__).resolve().parents[2] / "fase3_preparacion" / "salidas" / "tablas" / "registro_accesos.csv"


def _sha256_si_existe(ruta: Path) -> str | None:
    return hashlib.sha256(ruta.read_bytes()).hexdigest() if ruta.exists() else None


@pytest.fixture(scope="session", autouse=True)
def proteger_registro_real_fase3():
    """Falla la sesión de pruebas de la Fase 4 si cualquier prueba o fixture altera registro_accesos.csv de la Fase 3."""
    antes = _sha256_si_existe(REGISTRO_REAL_FASE3)
    yield
    despues = _sha256_si_existe(REGISTRO_REAL_FASE3)
    assert despues == antes, (
        f"Las pruebas de la Fase 4 modificaron {REGISTRO_REAL_FASE3} (SHA-256 antes={antes}, después={despues})."
    )
