"""Registros estructurados en JSON. Nunca se registra el cuerpo de una petición."""

import logging
import sys

import structlog


def configurar_registros(nivel: str = "INFO", legible: bool = False) -> None:
    procesadores: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.format_exc_info,
        structlog.dev.ConsoleRenderer() if legible else structlog.processors.JSONRenderer(ensure_ascii=False),
    ]
    structlog.configure(
        processors=procesadores,
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(nivel)),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )


registro = structlog.get_logger("plataforma")
