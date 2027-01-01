"""Base de pruebas: la aplicación completa sobre una base creada con las migraciones reales.

Por defecto usa SQLite. Con PLATAFORMA_PRUEBAS_URL se repite todo en PostgreSQL; esa base se vacía, así que su
nombre debe terminar en ``_pruebas``. Solo hay datos inventados.
"""

import os
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from itertools import count
from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config as ConfigAlembic

from plataforma.configuracion import Configuracion
from plataforma.infraestructura.bd.conexion import crear_fabrica, crear_motor
from plataforma.infraestructura.bd.repositorios import RepositorioAcceso
from plataforma.infraestructura.seguridad import claves
from plataforma.principal import crear_aplicacion

API = Path(__file__).resolve().parents[1]
CLAVE = "clave-de-prueba-larga"
CONTADOR = count(1)


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="session")
def config(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Configuracion]:
    url = (
        os.environ.get("PLATAFORMA_PRUEBAS_URL")
        or f"sqlite+aiosqlite:///{tmp_path_factory.mktemp('bd') / 'p.db'}"
    )
    if not url.startswith("sqlite") and not url.split("?")[0].endswith("_pruebas"):
        pytest.exit("La base de PLATAFORMA_PRUEBAS_URL se vacía: su nombre debe terminar en _pruebas.")
    alembic = ConfigAlembic(str(API / "alembic.ini"))
    alembic.set_main_option("script_location", str(API / "alembic"))
    alembic.set_main_option("sqlalchemy.url", url)
    command.upgrade(alembic, "head")
    command.downgrade(alembic, "base")
    command.upgrade(alembic, "head")
    command.check(alembic)  # las tablas del código y las de la migración son las mismas
    yield Configuracion(
        entorno="pruebas", url_base_datos=url, cookie_segura=False, limite_sesion_por_minuto=100_000
    )
    command.downgrade(alembic, "base")


@asynccontextmanager
async def cliente_de(configuracion: Configuracion) -> AsyncIterator[httpx.AsyncClient]:
    app = crear_aplicacion(configuracion)
    async with app.router.lifespan_context(app):
        transporte = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transporte, base_url="http://prueba/api/v1") as cliente:
            yield cliente


async def crear_cuenta(config: Configuracion, debe_cambiar: bool = False) -> str:
    from datetime import UTC, datetime

    usuario, motor = f"prueba.{next(CONTADOR)}", crear_motor(config.url_base_datos)
    async with crear_fabrica(motor)() as sesion, sesion.begin():
        await RepositorioAcceso(sesion).crear(
            usuario, claves.cifrar_clave(CLAVE), debe_cambiar, datetime.now(UTC), None
        )
    await motor.dispose()
    return usuario


async def entrar(cliente: httpx.AsyncClient, usuario: str, clave: str = CLAVE) -> httpx.Response:
    """Inicia sesión y deja el token CSRF puesto en las siguientes solicitudes."""
    r = await cliente.post("/sesion", json={"usuario": usuario, "clave": clave})
    if r.status_code == 200:
        cliente.headers["X-CSRF-Token"] = r.json()["csrf"]
    return r


@pytest.fixture
async def anonimo(config: Configuracion) -> AsyncIterator[httpx.AsyncClient]:
    async with cliente_de(config) as c:
        yield c


@pytest.fixture
async def admin(config: Configuracion) -> AsyncIterator[httpx.AsyncClient]:
    async with cliente_de(config) as c:
        assert (await entrar(c, await crear_cuenta(config))).status_code == 200
        yield c
