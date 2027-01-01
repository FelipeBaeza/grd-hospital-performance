"""Dependencias de las rutas: base de datos, sesión, permisos y protección CSRF."""

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Cookie, Depends, Header, Request
from sqlalchemy.ext.asyncio import AsyncSession

from plataforma.aplicacion.acceso import ServicioAcceso
from plataforma.configuracion import Configuracion
from plataforma.dominio.errores import DebeCambiarClave, NoAutenticado, Prohibido
from plataforma.dominio.modelos import SesionActiva
from plataforma.infraestructura.bd.repositorios import RepositorioAcceso, RepositorioAcciones
from plataforma.infraestructura.seguridad import claves

COOKIE_SESION = "sesion"
CABECERA_CSRF = "X-CSRF-Token"


def configuracion(request: Request) -> Configuracion:
    return request.app.state.configuracion  # type: ignore[no-any-return]


async def sesion_bd(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.fabrica_sesiones() as sesion:
        try:
            yield sesion
            await sesion.commit()
        except Exception:
            await sesion.rollback()
            raise


# scope="function": la transacción se confirma antes de enviar la respuesta, de modo que el cliente nunca recibe
# un 200 por algo que después no se guardó.
SesionBD = Annotated[AsyncSession, Depends(sesion_bd, scope="function")]
Config = Annotated[Configuracion, Depends(configuracion)]


def servicio_acceso(sesion: SesionBD, config: Config) -> ServicioAcceso:
    return ServicioAcceso(RepositorioAcceso(sesion), RepositorioAcciones(sesion), config.horas_sesion)


Acceso = Annotated[ServicioAcceso, Depends(servicio_acceso)]


async def con_sesion(
    acceso: Acceso, sesion: Annotated[str | None, Cookie(alias=COOKIE_SESION)] = None
) -> SesionActiva:
    actual = await acceso.sesion_actual(sesion)
    if actual is None:
        raise NoAutenticado("Inicie sesión.")
    return actual


ConSesion = Annotated[SesionActiva, Depends(con_sesion)]


async def administrador(sesion: ConSesion) -> SesionActiva:
    """Exige además haber cambiado la clave inicial."""
    if sesion.administrador.debe_cambiar_clave:
        raise DebeCambiarClave("Antes de continuar, cambie su clave inicial.")
    return sesion


async def csrf(
    sesion: ConSesion, recibido: Annotated[str | None, Header(alias=CABECERA_CSRF)] = None
) -> None:
    if not claves.coincide(recibido, claves.token_csrf(sesion.token)):
        raise Prohibido("La solicitud no se pudo verificar. Recargue la página.")


def direccion_cliente(request: Request) -> str:
    return request.client.host if request.client else "desconocida"


Administra = Annotated[SesionActiva, Depends(administrador)]
