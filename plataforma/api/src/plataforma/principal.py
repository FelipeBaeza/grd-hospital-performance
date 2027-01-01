"""Arranque de la aplicación: configuración, base de datos, rutas, errores y cabeceras."""

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException

from plataforma import __version__
from plataforma.configuracion import Configuracion, obtener_configuracion
from plataforma.dominio import errores
from plataforma.infraestructura.bd.conexion import crear_fabrica, crear_motor
from plataforma.infraestructura.observabilidad.registros import configurar_registros, registro
from plataforma.infraestructura.seguridad.limites import LimitadorPorMinuto
from plataforma.interfaz.api.v1 import esquemas as e
from plataforma.interfaz.api.v1 import rutas_acceso, rutas_servicio

PREFIJO = "/api/v1"
ESTADOS: dict[type[errores.ErrorDominio], int] = {
    errores.NoEncontrado: 404,
    errores.NoAutenticado: 401,
    errores.Prohibido: 403,
    errores.DemasiadosIntentos: 429,
    errores.DatosInvalidos: 422,
    errores.NoDisponible: 503,
    errores.ErrorDominio: 409,
}


def _error(estado: int, codigo: str, mensaje: str, campos: list[str] | None = None) -> JSONResponse:
    cuerpo = e.Error(codigo=codigo, mensaje=mensaje, campos=campos or [])
    return JSONResponse(status_code=estado, content=cuerpo.model_dump())


def crear_aplicacion(config: Configuracion | None = None) -> FastAPI:
    config = config or obtener_configuracion()
    configurar_registros(config.nivel_registro, legible=config.entorno == "desarrollo")

    @asynccontextmanager
    async def vida(app: FastAPI) -> AsyncIterator[None]:
        app.state.motor_bd = crear_motor(config.url_base_datos)
        app.state.fabrica_sesiones = crear_fabrica(app.state.motor_bd)
        registro.info("aplicacion_lista", version=__version__)
        yield
        await app.state.motor_bd.dispose()

    # La documentación de la API es contratos/openapi.yaml; no se publica una segunda versión generada.
    app = FastAPI(title="Indicadores hospitalarios", version=__version__, lifespan=vida, openapi_url=None)
    app.state.configuracion = config
    app.state.limite_sesion = LimitadorPorMinuto(config.limite_sesion_por_minuto)

    @app.middleware("http")
    async def observar(request: Request, siguiente: Callable[[Request], Awaitable[Response]]) -> Response:
        inicio, id_peticion = time.perf_counter(), uuid.uuid4().hex[:16]
        structlog.contextvars.bind_contextvars(peticion=id_peticion)
        try:
            respuesta = await siguiente(request)
        except Exception:
            registro.exception("error_no_controlado", metodo=request.method)
            respuesta = _error(500, "error_interno", "Ocurrió un error. Vuelva a intentar.")
        respuesta.headers["X-Id-Peticion"] = id_peticion
        respuesta.headers["X-Content-Type-Options"] = "nosniff"
        respuesta.headers["Referrer-Policy"] = "no-referrer"
        respuesta.headers.setdefault("Cache-Control", "no-store")
        registro.info(
            "peticion",
            metodo=request.method,
            ruta=_plantilla(request),
            estado=respuesta.status_code,
            ms=round((time.perf_counter() - inicio) * 1000, 1),
        )
        structlog.contextvars.clear_contextvars()
        return respuesta

    @app.exception_handler(RequestValidationError)
    async def validacion(_: Request, exc: RequestValidationError) -> JSONResponse:
        """Nombra los campos conocidos. El nombre de un campo sobrante lo escribió el cliente: no se repite."""
        campos = {
            "(campo no permitido)"
            if err["type"] == "extra_forbidden"
            else ".".join(str(x) for x in err["loc"][1:])
            for err in exc.errors()
            if err["type"] != "json_invalid"
        }
        return _error(422, "datos_invalidos", "Revise los datos ingresados.", sorted(campos - {""}))

    @app.exception_handler(errores.ErrorDominio)
    async def dominio(_: Request, exc: errores.ErrorDominio) -> JSONResponse:
        estado = next(codigo for tipo, codigo in ESTADOS.items() if isinstance(exc, tipo))
        campos = exc.campos if isinstance(exc, errores.DatosInvalidos) else None
        respuesta = _error(estado, exc.codigo, str(exc), campos)
        if isinstance(exc, errores.DemasiadosIntentos):
            respuesta.headers["Retry-After"] = str(exc.esperar_segundos)
        return respuesta

    @app.exception_handler(HTTPException)
    async def http(_: Request, exc: HTTPException) -> JSONResponse:
        if exc.status_code == 404:
            return _error(404, "no_encontrado", "Esta dirección no existe.")
        respuesta = _error(exc.status_code, "solicitud_no_valida", "La solicitud no es válida.")
        respuesta.headers.update(exc.headers or {})
        return respuesta

    v1 = APIRouter(prefix=PREFIJO)
    v1.include_router(rutas_servicio.router)
    v1.include_router(rutas_acceso.router)
    v1.include_router(rutas_acceso.admin)
    app.include_router(v1)
    return app


def _plantilla(request: Request) -> str:
    """Ruta con cada parámetro reemplazado por su nombre: los registros no dicen qué se consultó."""
    if request.scope.get("route") is None:
        return "(desconocida)"
    ruta = request.url.path
    for nombre, valor in request.scope.get("path_params", {}).items():
        ruta = ruta.replace(f"/{valor}", f"/{{{nombre}}}", 1)
    return ruta


def aplicacion() -> FastAPI:
    """Fábrica para uvicorn: ``uvicorn plataforma.principal:aplicacion --factory``."""
    return crear_aplicacion()
