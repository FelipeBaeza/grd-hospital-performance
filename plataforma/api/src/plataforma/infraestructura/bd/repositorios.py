"""Repositorios: traducen filas de la base a entidades del dominio."""

from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from plataforma.dominio.modelos import Accion, Administrador

from .tablas import AccionTabla, AdministradorTabla, IntentoTabla, SesionTabla


def _administrador(f: AdministradorTabla) -> Administrador:
    return Administrador(f.id, f.usuario, f.activo, f.debe_cambiar_clave, f.creado_en, f.creado_por)


class RepositorioAcceso:
    def __init__(self, sesion: AsyncSession) -> None:
        self._s = sesion

    async def confirmar(self) -> None:
        await self._s.commit()

    # ------------------------------------------------------------ cuentas
    async def por_usuario(self, usuario: str) -> tuple[Administrador, str] | None:
        f = await self._s.scalar(select(AdministradorTabla).where(AdministradorTabla.usuario == usuario))
        return (_administrador(f), f.clave_hash) if f else None

    async def administradores(self) -> list[Administrador]:
        filas = await self._s.scalars(select(AdministradorTabla).order_by(AdministradorTabla.usuario))
        return [_administrador(f) for f in filas]

    async def crear(
        self, usuario: str, clave_hash: str, debe_cambiar: bool, creado_en: datetime, creado_por: str | None
    ) -> Administrador:
        fila = AdministradorTabla(
            usuario=usuario,
            clave_hash=clave_hash,
            activo=True,
            debe_cambiar_clave=debe_cambiar,
            creado_en=creado_en,
            creado_por=creado_por,
        )
        self._s.add(fila)
        await self._s.flush()
        return _administrador(fila)

    async def activos_bloqueados(self) -> set[UUID]:
        """Administradores activos, con sus filas tomadas hasta confirmar: dos desactivaciones no se cruzan."""
        consulta = (
            select(AdministradorTabla.id)
            .where(AdministradorTabla.activo.is_(True))
            .order_by(AdministradorTabla.id)
            .with_for_update()
        )
        return set(await self._s.scalars(consulta))

    async def cambiar_estado(self, id_: UUID, activo: bool) -> Administrador | None:
        fila = await self._s.get(AdministradorTabla, id_, populate_existing=True)
        if fila is None:
            return None
        fila.activo = activo
        if not activo:
            await self._s.execute(delete(SesionTabla).where(SesionTabla.administrador_id == id_))
        await self._s.flush()
        return _administrador(fila)

    async def cambiar_clave(self, id_: UUID, clave_hash: str, debe_cambiar: bool) -> None:
        fila = await self._s.get_one(AdministradorTabla, id_)
        fila.clave_hash, fila.debe_cambiar_clave = clave_hash, debe_cambiar

    # ------------------------------------------------------------ sesiones
    async def abrir_sesion(self, token_hash: str, id_: UUID, vence_en: datetime) -> None:
        self._s.add(SesionTabla(token_hash=token_hash, administrador_id=id_, vence_en=vence_en))

    async def sesion(self, token_hash: str, ahora: datetime) -> tuple[Administrador, datetime] | None:
        fila = (
            await self._s.execute(
                select(AdministradorTabla, SesionTabla.vence_en)
                .join(SesionTabla, SesionTabla.administrador_id == AdministradorTabla.id)
                .where(
                    SesionTabla.token_hash == token_hash,
                    SesionTabla.vence_en > ahora,
                    AdministradorTabla.activo.is_(True),
                )
            )
        ).one_or_none()
        return (_administrador(fila[0]), fila[1]) if fila else None

    async def cerrar_sesion(self, token_hash: str) -> None:
        await self._s.execute(delete(SesionTabla).where(SesionTabla.token_hash == token_hash))

    async def cerrar_otras(self, id_: UUID, token_hash: str) -> None:
        await self._s.execute(
            delete(SesionTabla).where(
                SesionTabla.administrador_id == id_, SesionTabla.token_hash != token_hash
            )
        )

    async def limpiar(self, ahora: datetime) -> None:
        """Quita sesiones vencidas e intentos de hace más de un día."""
        await self._s.execute(delete(SesionTabla).where(SesionTabla.vence_en <= ahora))
        await self._s.execute(delete(IntentoTabla).where(IntentoTabla.momento < ahora - timedelta(days=1)))

    # ------------------------------------------------------------ intentos
    async def anotar_intento(self, cuenta_hash: str, ahora: datetime) -> int:
        fila = IntentoTabla(cuenta_hash=cuenta_hash, momento=ahora)
        self._s.add(fila)
        await self._s.flush()
        return fila.id

    async def intentos_previos(self, cuenta_hash: str, id_: int) -> list[datetime]:
        consulta = select(IntentoTabla.momento).where(
            IntentoTabla.cuenta_hash == cuenta_hash, IntentoTabla.id < id_
        )
        return list(await self._s.scalars(consulta))

    async def borrar_intentos(
        self, cuenta_hash: str, solo: int | None = None, antes: int | None = None
    ) -> None:
        consulta = delete(IntentoTabla).where(IntentoTabla.cuenta_hash == cuenta_hash)
        if solo is not None:
            consulta = consulta.where(IntentoTabla.id == solo)
        if antes is not None:
            consulta = consulta.where(IntentoTabla.id < antes)
        await self._s.execute(consulta)


class RepositorioAcciones:
    def __init__(self, sesion: AsyncSession) -> None:
        self._s = sesion

    async def registrar(
        self, momento: datetime, usuario: str, accion: str, detalle: str | None = None
    ) -> None:
        self._s.add(AccionTabla(momento=momento, usuario=usuario, accion=accion, detalle=detalle))

    async def ultimas(self, limite: int) -> list[Accion]:
        filas = await self._s.scalars(select(AccionTabla).order_by(AccionTabla.id.desc()).limit(limite))
        return [Accion(f.momento, f.usuario, f.accion, f.detalle) for f in filas]
