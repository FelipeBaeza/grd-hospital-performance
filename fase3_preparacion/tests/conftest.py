import hashlib
import sys
from pathlib import Path

import pytest

RAIZ_FASE3 = Path(__file__).resolve().parents[1]
REGISTRO_REAL = RAIZ_FASE3 / "salidas" / "tablas" / "registro_accesos.csv"
sys.path.insert(0, str(RAIZ_FASE3))


def _sha256_si_existe(ruta: Path) -> str | None:
    return hashlib.sha256(ruta.read_bytes()).hexdigest() if ruta.exists() else None


@pytest.fixture(scope="session", autouse=True)
def proteger_registro_real():
    """Falla la sesión de pruebas si cualquier prueba o fixture altera el registro de accesos real de la Fase 3."""
    antes = _sha256_si_existe(REGISTRO_REAL)
    yield
    despues = _sha256_si_existe(REGISTRO_REAL)
    assert despues == antes, (
        f"Las pruebas modificaron {REGISTRO_REAL} (SHA-256 antes={antes}, después={despues}): "
        "todos los fixtures y pruebas deben aislar FASE3_REGISTRO_ACCESOS en una ruta temporal."
    )


@pytest.fixture(autouse=True)
def registro_temporal(tmp_path, monkeypatch):
    """El registro de accesos de cada prueba vive en una carpeta temporal y la autorización de 2024 nunca está activa."""
    monkeypatch.setenv("FASE3_REGISTRO_ACCESOS", str(tmp_path / "registro_accesos.csv"))
    monkeypatch.delenv("FASE3_AUTORIZA_DESENLACE_2024", raising=False)
