"""cuentas de administrador, sesiones, intentos y acciones

Revisión: 0001
Anterior:
"""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

MOMENTO = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "administrador",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("usuario", sa.String(60), nullable=False, unique=True),
        sa.Column("clave_hash", sa.Text(), nullable=False),
        sa.Column("activo", sa.Boolean(), nullable=False),
        sa.Column("debe_cambiar_clave", sa.Boolean(), nullable=False),
        sa.Column("creado_en", MOMENTO, nullable=False),
        sa.Column("creado_por", sa.String(60)),
    )
    op.create_table(
        "sesion",
        sa.Column("token_hash", sa.String(64), primary_key=True),
        sa.Column(
            "administrador_id",
            sa.Uuid(),
            sa.ForeignKey("administrador.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("vence_en", MOMENTO, nullable=False),
    )
    op.create_table(
        "intento",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("cuenta_hash", sa.String(64), nullable=False),
        sa.Column("momento", MOMENTO, nullable=False),
    )
    op.create_index("ix_intento_cuenta", "intento", ["cuenta_hash"])
    op.create_table(
        "accion",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("momento", MOMENTO, nullable=False),
        sa.Column("usuario", sa.String(60), nullable=False),
        sa.Column("accion", sa.String(60), nullable=False),
        sa.Column("detalle", sa.String(200)),
    )


def downgrade() -> None:
    for tabla in ("accion", "intento", "sesion", "administrador"):
        op.drop_table(tabla)
