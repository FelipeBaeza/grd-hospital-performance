"""Entorno de migraciones. Toma la URL de la configuración de la plataforma."""

import asyncio

from alembic import context
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from plataforma.configuracion import obtener_configuracion
from plataforma.infraestructura.bd.tablas import Base

metadatos = Base.metadata
url = context.config.get_main_option("sqlalchemy.url") or obtener_configuracion().url_base_datos


def _migrar(conexion: Connection) -> None:
    context.configure(connection=conexion, target_metadata=metadatos, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


async def en_linea() -> None:
    motor = create_async_engine(url)
    async with motor.connect() as conexion:
        await conexion.run_sync(_migrar)
    await motor.dispose()


if context.is_offline_mode():
    context.configure(url=url, target_metadata=metadatos, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    asyncio.run(en_linea())
