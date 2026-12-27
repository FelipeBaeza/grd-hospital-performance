"""Punto de entrada de la Fase 4 v1.1: python run_fase4.py --capas <capas de la Fase 3 v1.0> --trabajo <carpeta de trabajo> [--etapas ...]
Ver GUIA_FASE4.md."""
import sys

from modelado import orquestador

if __name__ == "__main__":
    sys.exit(orquestador.main())
