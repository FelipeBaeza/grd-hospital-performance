"""Fase 2, versión 1.0 (enfoque revisado): tablas descriptivas que respaldan la Fase 1 v1.1 (revisión senior del 04-12-2026).

Uso (después de la corrida principal, para reutilizar la caché Parquet):

    python run_fase2_v1.py --fuente completo --data-root <carpeta data seminario_full>

Salidas en ``salidas/fase2_v1/<fuente>/`` (tablas y registros, con su propio registro de accesos). No toca las salidas de la corrida principal:
son análisis descriptivos agregados después de abrir 2024 y se declaran así. El desenlace de 2024 no se lee.
La tabla ``v1_hospital_indicador.csv`` lleva códigos DEIS de hospital y es de uso interno (Fase 1 v1.1, decisión D9).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from eda import fase2_v1, privacidad, rutas
from eda.contexto import Contexto


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fase 2 v1.0: cohorte del enfoque revisado, medida de balance y condiciones de lectura")
    p.add_argument("--fuente", choices=rutas.FUENTES_VALIDAS, default="completo")
    p.add_argument("--data-root", type=Path, default=None, help="carpeta con los archivos de egresos (obligatoria con --fuente completo)")
    p.add_argument("--salida-base", type=Path, default=rutas.DIR_SALIDAS / "fase2_v1")
    a = p.parse_args(argv)
    if a.fuente == "completo" and a.data_root is None:
        p.error("--data-root es obligatorio con --fuente completo")
    t0 = time.time()
    ctx = Contexto.crear(a.fuente, data_root=a.data_root, dir_salida_base=a.salida_base)
    fase2_v1.ejecutar(ctx)
    ctx.escribir_registros()
    esc = privacidad.escanear_salidas(ctx.dir_salida, ctx.indice_tablas(), ctx.celda_minima)
    n = privacidad.total_violaciones(esc)
    bloqueos = ctx.cortafuegos.registro().filter(ctx.cortafuegos.registro()["decision"] == "BLOQUEADO").height
    print(f"Fase 2 v1.0, fuente {a.fuente}: {len(ctx.indice_tablas())} tablas en {ctx.dir_salida}")
    print(f"Privacidad: {n} violaciones. Accesos bloqueados: {bloqueos}. Tiempo: {time.time() - t0:,.0f} s".replace(",", "."))
    if n:
        print(esc.filter(esc["n_violaciones"] > 0))
    return 0 if n == 0 and bloqueos == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
