"""Entidades del dominio. No dependen de la web ni de la base de datos."""

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID


@dataclass(frozen=True, slots=True)
class Administrador:
    id: UUID
    usuario: str
    activo: bool
    debe_cambiar_clave: bool
    creado_en: datetime
    creado_por: str | None  # nulo si se creó desde la consola del servidor


@dataclass(frozen=True, slots=True)
class SesionActiva:
    administrador: Administrador
    token: str  # solo vive en la cookie y en esta petición; la base guarda su huella
    vence_en: datetime


@dataclass(frozen=True, slots=True)
class Accion:
    momento: datetime
    usuario: str
    accion: str
    detalle: str | None
