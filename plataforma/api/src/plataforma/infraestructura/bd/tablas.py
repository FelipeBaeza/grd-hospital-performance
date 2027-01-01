"""Esquema de la base: por ahora, cuentas de administrador, sesiones y registro de acciones.

Las tablas de resultados llegan en la etapa 3. Ninguna tabla guarda datos de pacientes.
"""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import Boolean, DateTime, Dialect, ForeignKey, Index, Integer, String, Text, Uuid
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import TypeDecorator


class Momento(TypeDecorator[datetime]):
    """Fecha y hora en UTC. SQLite, que solo se usa en pruebas, no guarda la zona: se repone al leer."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        return value.replace(tzinfo=UTC) if value is not None and value.tzinfo is None else value


class Base(DeclarativeBase):
    pass


class AdministradorTabla(Base):
    __tablename__ = "administrador"
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    usuario: Mapped[str] = mapped_column(String(60), unique=True)
    clave_hash: Mapped[str] = mapped_column(Text)
    activo: Mapped[bool] = mapped_column(Boolean)
    debe_cambiar_clave: Mapped[bool] = mapped_column(Boolean)
    creado_en: Mapped[datetime] = mapped_column(Momento)
    creado_por: Mapped[str | None] = mapped_column(String(60))


class SesionTabla(Base):
    __tablename__ = "sesion"
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)  # SHA-256; el token va en la cookie
    administrador_id: Mapped[UUID] = mapped_column(ForeignKey("administrador.id", ondelete="CASCADE"))
    vence_en: Mapped[datetime] = mapped_column(Momento)


class IntentoTabla(Base):
    """Ingresos fallidos. La cuenta se guarda como huella: se cuentan igual las que existen y las que no."""

    __tablename__ = "intento"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cuenta_hash: Mapped[str] = mapped_column(String(64))
    momento: Mapped[datetime] = mapped_column(Momento)

    __table_args__ = (Index("ix_intento_cuenta", "cuenta_hash"),)


class AccionTabla(Base):
    __tablename__ = "accion"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    momento: Mapped[datetime] = mapped_column(Momento)
    usuario: Mapped[str] = mapped_column(String(60))
    accion: Mapped[str] = mapped_column(String(60))
    detalle: Mapped[str | None] = mapped_column(String(200))
