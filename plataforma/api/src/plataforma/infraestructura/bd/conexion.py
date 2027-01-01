"""Motor y sesiones asíncronas de SQLAlchemy."""

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine


def crear_motor(url: str) -> AsyncEngine:
    # hide_parameters: un error de la base nunca lleva los valores de la consulta a los registros.
    if url.startswith("sqlite"):
        return create_async_engine(url, hide_parameters=True)
    return create_async_engine(url, hide_parameters=True, pool_size=5, max_overflow=5, pool_pre_ping=True)


def crear_fabrica(motor: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(motor, expire_on_commit=False)
