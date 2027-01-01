"""Sesión, clave propia, administradores y registro de acciones."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response, status

from plataforma.dominio.modelos import Administrador, SesionActiva
from plataforma.infraestructura.bd.repositorios import RepositorioAcceso, RepositorioAcciones
from plataforma.infraestructura.seguridad import claves

from . import esquemas as e
from .dependencias import (
    COOKIE_SESION,
    Acceso,
    Administra,
    Config,
    ConSesion,
    SesionBD,
    administrador,
    csrf,
    direccion_cliente,
)

router = APIRouter()
# Toda ruta de este grupo exige sesión y clave ya cambiada, aunque quien la escriba olvide pedirlo.
admin = APIRouter(prefix="/administracion", dependencies=[Depends(administrador)])


def _sesion(s: SesionActiva) -> e.Sesion:
    return e.Sesion(
        usuario=s.administrador.usuario,
        vence_en=s.vence_en,
        csrf=claves.token_csrf(s.token),
        debe_cambiar_clave=s.administrador.debe_cambiar_clave,
    )


def _administrador(a: Administrador) -> e.Administrador:
    return e.Administrador(
        id=a.id, usuario=a.usuario, activo=a.activo, creado_en=a.creado_en, creado_por=a.creado_por
    )


@router.post("/sesion")
async def iniciar_sesion(
    credenciales: e.Credenciales,
    request: Request,
    response: Response,
    acceso: Acceso,
    config: Config,
    direccion: Annotated[str, Depends(direccion_cliente)],
) -> e.Sesion:
    request.app.state.limite_sesion.registrar(direccion)
    sesion = await acceso.iniciar_sesion(credenciales.usuario, credenciales.clave)
    response.set_cookie(
        COOKIE_SESION,
        sesion.token,
        expires=sesion.vence_en,
        httponly=True,
        secure=config.cookie_segura,
        samesite="strict",
        path="/api",
    )
    return _sesion(sesion)


@router.get("/sesion")
async def ver_sesion(sesion: ConSesion) -> e.Sesion:
    return _sesion(sesion)


@router.delete("/sesion", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(csrf)])
async def cerrar_sesion(sesion: ConSesion, response: Response, acceso: Acceso, config: Config) -> None:
    await acceso.cerrar_sesion(sesion)
    response.delete_cookie(
        COOKIE_SESION, path="/api", httponly=True, secure=config.cookie_segura, samesite="strict"
    )


@router.put("/cuenta/clave", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(csrf)])
async def cambiar_clave(datos: e.CambioClave, sesion: ConSesion, acceso: Acceso) -> None:
    await acceso.cambiar_clave(sesion, datos.clave_actual, datos.clave_nueva)


@admin.get("/administradores")
async def administradores(bd: SesionBD) -> list[e.Administrador]:
    return [_administrador(a) for a in await RepositorioAcceso(bd).administradores()]


@admin.post("/administradores", status_code=status.HTTP_201_CREATED, dependencies=[Depends(csrf)])
async def crear_administrador(
    datos: e.NuevoAdministrador, sesion: Administra, acceso: Acceso
) -> e.AdministradorCreado:
    nuevo, temporal = await acceso.crear_administrador(datos.usuario, sesion.administrador.usuario)
    return e.AdministradorCreado(administrador=_administrador(nuevo), clave_temporal=temporal)


@admin.patch("/administradores/{id}", dependencies=[Depends(csrf)])
async def cambiar_administrador(
    id: UUID, cambio: e.CambioEstado, sesion: Administra, acceso: Acceso
) -> e.Administrador:
    return _administrador(await acceso.cambiar_estado(sesion, id, cambio.activo))


@admin.get("/registro")
async def registro(bd: SesionBD, limite: Annotated[int, Query(ge=1, le=500)] = 100) -> list[e.Accion]:
    return [
        e.Accion(momento=a.momento, usuario=a.usuario, accion=a.accion, detalle=a.detalle)
        for a in await RepositorioAcciones(bd).ultimas(limite)
    ]
