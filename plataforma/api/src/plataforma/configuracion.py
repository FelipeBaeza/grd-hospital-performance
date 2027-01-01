"""Configuración de la aplicación, leída de variables de entorno y validada al arrancar."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Configuracion(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="PLATAFORMA_", extra="ignore")

    entorno: Literal["desarrollo", "pruebas", "produccion"] = "desarrollo"
    url_base_datos: str = "postgresql+psycopg://plataforma:plataforma@localhost:5432/plataforma"

    # La consulta es abierta (decisión D7). Solo la administración usa sesión.
    cookie_segura: bool = True
    horas_sesion: int = Field(default=8, ge=1, le=8)
    limite_sesion_por_minuto: int = Field(default=20, ge=1)  # por dirección, además del bloqueo por cuenta

    nivel_registro: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


@lru_cache(maxsize=1)
def obtener_configuracion() -> Configuracion:
    return Configuracion()
