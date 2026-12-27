"""Rutas y umbrales de la Fase 3 v1.0 (enfoque revisado; única versión vigente)."""
from __future__ import annotations

import tomllib
from pathlib import Path

RAIZ: Path = Path(__file__).resolve().parents[1]
RAIZ_PROYECTO: Path = RAIZ.parent
DIR_CONFIG: Path = RAIZ / "config"
DIR_SALIDAS: Path = RAIZ / "salidas"
ANIOS = (2019, 2020, 2021, 2022, 2023, 2024)
ANIOS_RESULTADO = (2019, 2020, 2021, 2022, 2023)   # años con desenlace libre
ANIO_SELLADO = 2024
VERSION_FASE = "1.0"
RUTA_ROLES = DIR_CONFIG / "tipoalta_roles.csv"       # copia idéntica de docs/fase1_comprension_dominio/tipoalta_roles_v1.0.csv (prueba)
SPLITS = ("entrenamiento", "calibracion", "prueba")


class Umbrales:
    def __init__(self, datos: dict):
        self.datos = datos
        self.particion = datos["particion"]
        self.sensibles = datos["sensibles"]
        self.referencias = datos["referencias"]
        self.cohorte = datos.get("cohorte", {})

    def __getitem__(self, nombre: str):
        return self.datos["umbral"][nombre]["valor"]

    @property
    def anios_aprendizaje(self) -> list[int]:
        """Años con los que se aprenden los vocabularios y el tope de estadía (2019 a 2022)."""
        return [int(a) for a in self.particion["anios_aprendizaje"]]


def cargar_umbrales(ruta: Path | str | None = None) -> Umbrales:
    with open(Path(ruta) if ruta else DIR_CONFIG / "umbrales_fase3.toml", "rb") as f:
        return Umbrales(tomllib.load(f))


def anio_split(anio: int, u: Umbrales | None = None) -> str:
    """Conjunto al que pertenece un año de egreso (entrenamiento 2019–2022, calibracion 2023, prueba 2024). Solo por el año, nunca al azar."""
    u = u or cargar_umbrales()
    p = u.particion
    if anio in p["anios_aprendizaje"]:
        return "entrenamiento"
    if anio == p["anio_calibracion"]:
        return "calibracion"
    if anio == p["anio_prueba"]:
        return "prueba"
    raise ValueError(f"año fuera de la partición: {anio}")
