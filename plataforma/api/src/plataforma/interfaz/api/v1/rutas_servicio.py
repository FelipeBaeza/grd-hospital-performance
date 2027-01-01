"""Estado del servicio."""

from fastapi import APIRouter
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from plataforma.dominio.errores import NoDisponible

from . import esquemas as e
from .dependencias import SesionBD

router = APIRouter()


@router.get("/salud")
async def ver_salud(bd: SesionBD) -> e.Salud:
    try:
        await bd.execute(text("SELECT 1 FROM administrador LIMIT 1"))
    except (SQLAlchemyError, OSError) as error:
        raise NoDisponible("La base de datos no responde.") from error
    # Etapa 3: aquí se informará la versión publicada. Mientras no haya datos, el servicio no está listo.
    raise NoDisponible("Todavía no hay datos publicados.")
