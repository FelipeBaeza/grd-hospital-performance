"""Esquemas de entrada y salida. Siguen ``contratos/openapi.yaml``; una prueba comprueba que coinciden."""

from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

NombreUsuario = Annotated[
    str, StringConstraints(strip_whitespace=True, to_lower=True, min_length=3, max_length=60)
]
Clave = Annotated[str, StringConstraints(min_length=12, max_length=128)]


class Esquema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Error(Esquema):
    """Respuesta de error. Nombra los campos, pero nunca repite los valores enviados."""

    codigo: str
    mensaje: str
    campos: list[str] = Field(default_factory=list)


class Salud(Esquema):
    estado: str
    version_datos: str
    version_modelos: str


class Credenciales(Esquema):
    usuario: NombreUsuario
    clave: Clave


class Sesion(Esquema):
    usuario: str
    vence_en: datetime
    csrf: str
    debe_cambiar_clave: bool


class CambioClave(Esquema):
    clave_actual: Clave
    clave_nueva: Clave


class Administrador(Esquema):
    id: UUID
    usuario: str
    activo: bool
    creado_en: datetime
    creado_por: str | None


class NuevoAdministrador(Esquema):
    usuario: NombreUsuario


class AdministradorCreado(Esquema):
    administrador: Administrador
    clave_temporal: str


class CambioEstado(Esquema):
    activo: bool


class Accion(Esquema):
    momento: datetime
    usuario: str
    accion: str
    detalle: str | None
