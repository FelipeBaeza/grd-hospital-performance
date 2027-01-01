"""Casos de uso de acceso: sesión, clave propia y cuentas de administrador. Cada acción queda registrada."""

from datetime import UTC, datetime, timedelta
from uuid import UUID

from anyio import to_thread
from sqlalchemy.exc import IntegrityError

from plataforma.dominio.errores import (
    Conflicto,
    DatosInvalidos,
    DemasiadosIntentos,
    NoAutenticado,
    NoEncontrado,
)
from plataforma.dominio.modelos import Administrador, SesionActiva
from plataforma.infraestructura.bd.repositorios import RepositorioAcceso, RepositorioAcciones
from plataforma.infraestructura.seguridad import claves

INTENTOS_MAXIMOS = 5
ESPERA = timedelta(minutes=15)


def normalizar(usuario: str) -> str:
    return usuario.strip().lower()


class ServicioAcceso:
    def __init__(self, repo: RepositorioAcceso, acciones: RepositorioAcciones, horas_sesion: int) -> None:
        self._repo = repo
        self._acciones = acciones
        self._duracion = timedelta(hours=horas_sesion)

    async def _comprobar_clave(self, usuario: str, clave_hash: str | None, clave: str) -> bool:
        """Revisa la clave contando el intento. El intento se guarda antes de revisar, para que
        varias solicitudes simultáneas no superen el máximo."""
        ahora, cuenta = datetime.now(UTC), claves.huella_token(usuario)
        propio = await self._repo.anotar_intento(cuenta, ahora)
        await self._repo.confirmar()
        previos = await self._repo.intentos_previos(cuenta, propio)
        if previos and max(previos) + ESPERA <= ahora:
            await self._repo.borrar_intentos(cuenta, antes=propio)
            previos = []
        if len(previos) >= INTENTOS_MAXIMOS:
            await self._repo.borrar_intentos(cuenta, solo=propio)
            await self._repo.confirmar()
            espera = int((max(previos) + ESPERA - ahora).total_seconds()) + 1
            raise DemasiadosIntentos("Demasiados intentos fallidos. Espere 15 minutos.", espera)
        correcta = await to_thread.run_sync(claves.verificar_clave, clave_hash, clave)
        if correcta:
            await self._repo.borrar_intentos(cuenta)
        await self._repo.confirmar()
        return correcta

    async def iniciar_sesion(self, usuario: str, clave: str) -> SesionActiva:
        usuario = normalizar(usuario)
        encontrado = await self._repo.por_usuario(usuario)
        cuenta, clave_hash = encontrado if encontrado else (None, None)
        # Una cuenta desactivada se trata igual que una inexistente.
        vigente = clave_hash if cuenta is not None and cuenta.activo else None
        if not await self._comprobar_clave(usuario, vigente, clave) or cuenta is None:
            raise NoAutenticado("El usuario o la clave no son correctos.")
        ahora = datetime.now(UTC)
        await self._repo.limpiar(ahora)
        token, vence = claves.nuevo_token(), ahora + self._duracion
        await self._repo.abrir_sesion(claves.huella_token(token), cuenta.id, vence)
        await self._acciones.registrar(ahora, cuenta.usuario, "inició sesión")
        return SesionActiva(cuenta, token, vence)

    async def sesion_actual(self, token: str | None) -> SesionActiva | None:
        if not token:
            return None
        encontrada = await self._repo.sesion(claves.huella_token(token), datetime.now(UTC))
        return SesionActiva(encontrada[0], token, encontrada[1]) if encontrada else None

    async def cerrar_sesion(self, sesion: SesionActiva) -> None:
        await self._repo.cerrar_sesion(claves.huella_token(sesion.token))
        await self._acciones.registrar(datetime.now(UTC), sesion.administrador.usuario, "cerró sesión")

    async def cambiar_clave(self, sesion: SesionActiva, actual: str, nueva: str) -> None:
        yo = sesion.administrador
        encontrado = await self._repo.por_usuario(yo.usuario)
        if not await self._comprobar_clave(yo.usuario, encontrado[1] if encontrado else None, actual):
            raise DatosInvalidos("La clave actual no es correcta.", ["clave_actual"])
        if nueva == actual:
            raise DatosInvalidos("La clave nueva debe ser distinta de la actual.", ["clave_nueva"])
        nuevo_hash = await to_thread.run_sync(claves.cifrar_clave, nueva)
        await self._repo.cambiar_clave(yo.id, nuevo_hash, debe_cambiar=False)
        await self._repo.cerrar_otras(yo.id, claves.huella_token(sesion.token))
        await self._acciones.registrar(datetime.now(UTC), yo.usuario, "cambió su clave")

    async def crear_administrador(self, usuario: str, creador: str | None) -> tuple[Administrador, str]:
        """Devuelve la cuenta y su clave temporal, que no se puede volver a consultar."""
        usuario, ahora, temporal = normalizar(usuario), datetime.now(UTC), claves.clave_temporal()
        if await self._repo.por_usuario(usuario):
            raise Conflicto("Ya existe un administrador con ese usuario.")
        clave_hash = await to_thread.run_sync(claves.cifrar_clave, temporal)
        try:
            nuevo = await self._repo.crear(usuario, clave_hash, True, ahora, creador)
        except IntegrityError as error:  # otra persona lo creó en el mismo instante
            raise Conflicto("Ya existe un administrador con ese usuario.") from error
        await self._acciones.registrar(ahora, creador or "consola", "creó un administrador", usuario)
        return nuevo, temporal

    async def cambiar_estado(self, sesion: SesionActiva, id_: UUID, activo: bool) -> Administrador:
        yo = sesion.administrador
        if not activo:
            if id_ == yo.id:
                raise Conflicto("No puede desactivar su propia cuenta.")
            if not await self._repo.activos_bloqueados() - {id_}:
                raise Conflicto("Debe quedar al menos un administrador activo.")
        cambiado = await self._repo.cambiar_estado(id_, activo)
        if cambiado is None:
            raise NoEncontrado("El administrador no existe.")
        accion = "activó un administrador" if activo else "desactivó un administrador"
        await self._acciones.registrar(datetime.now(UTC), yo.usuario, accion, cambiado.usuario)
        return cambiado
