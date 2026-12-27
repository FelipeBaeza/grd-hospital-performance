"""Runner de la Fase 3 v1.0 (enfoque revisado; única versión vigente). Uso:
python run_fase3.py --data-root RUTA --capas RUTA [--etapas bronce,plata,cohortes,oro,hospital,catalogo,verificacion] [--anios 2019,2020]"""
import sys

from prep import orquestador

if __name__ == "__main__":
    sys.exit(orquestador.main())
