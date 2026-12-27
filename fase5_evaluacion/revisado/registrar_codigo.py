"""Genera ``registro_codigo.json`` con el SHA-256 de cada archivo ``.py`` de la evaluación revisada.

Se ejecuta una vez aprobado el código y antes de correr ``run_fase5_revisado.py --modo oficial``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ / "fase5_evaluacion") not in sys.path:
    sys.path.insert(0, str(RAIZ / "fase5_evaluacion"))

from revisado.bloqueos import generar_registro_codigo  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Registra las huellas SHA-256 del código de la Fase 5 revisada")
    ap.add_argument(
        "--destino",
        type=Path,
        default=RAIZ / "fase5_evaluacion" / "revisado" / "registro_codigo.json",
        help="ruta donde escribir registro_codigo.json",
    )
    a = ap.parse_args(argv)
    reg = generar_registro_codigo(RAIZ, a.destino)
    print(json.dumps(reg, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
