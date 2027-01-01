"""Crea un administrador desde la consola del servidor y muestra su clave temporal una sola vez.

Sirve para la primera cuenta, o si nadie recuerda su clave.
Uso (desde ``api/``):  python -m herramientas.crear_administrador nombre.usuario
"""

import argparse
import asyncio

from plataforma.aplicacion.acceso import ServicioAcceso, normalizar
from plataforma.configuracion import obtener_configuracion
from plataforma.dominio.errores import ErrorDominio
from plataforma.infraestructura.bd.conexion import crear_fabrica, crear_motor
from plataforma.infraestructura.bd.repositorios import RepositorioAcceso, RepositorioAcciones


async def crear(usuario: str) -> str:
    config = obtener_configuracion()
    motor = crear_motor(config.url_base_datos)
    try:
        async with crear_fabrica(motor)() as sesion, sesion.begin():
            servicio = ServicioAcceso(
                RepositorioAcceso(sesion), RepositorioAcciones(sesion), config.horas_sesion
            )
            _, clave = await servicio.crear_administrador(usuario, None)
            return clave
    finally:
        await motor.dispose()


def main() -> None:
    p = argparse.ArgumentParser(description="Crea un administrador de la plataforma.")
    p.add_argument("usuario")
    usuario = normalizar(p.parse_args().usuario)
    if not 3 <= len(usuario) <= 60:
        raise SystemExit("El usuario debe tener entre 3 y 60 caracteres.")
    try:
        clave = asyncio.run(crear(usuario))
    except ErrorDominio as error:
        raise SystemExit(str(error)) from error
    print(f"Administrador creado: {usuario}\nClave temporal: {clave}\nDebe cambiarla en el primer ingreso.")


if __name__ == "__main__":
    main()
