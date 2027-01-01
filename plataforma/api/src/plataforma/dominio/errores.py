"""Errores del dominio. La interfaz los traduce a respuestas HTTP con el formato del contrato."""


class ErrorDominio(Exception):
    """Base de los errores esperables. ``codigo`` es estable; el mensaje es para la persona."""

    codigo = "error"

    def __init__(self, mensaje: str) -> None:
        super().__init__(mensaje)


class NoEncontrado(ErrorDominio):
    codigo = "no_encontrado"


class DatosInvalidos(ErrorDominio):
    codigo = "datos_invalidos"

    def __init__(self, mensaje: str, campos: list[str]) -> None:
        super().__init__(mensaje)
        self.campos = campos


class NoAutenticado(ErrorDominio):
    codigo = "no_autenticado"


class Prohibido(ErrorDominio):
    codigo = "prohibido"


class DebeCambiarClave(Prohibido):
    codigo = "debe_cambiar_clave"


class Conflicto(ErrorDominio):
    codigo = "conflicto"


class DemasiadosIntentos(ErrorDominio):
    codigo = "demasiados_intentos"

    def __init__(self, mensaje: str, esperar_segundos: int) -> None:
        super().__init__(mensaje)
        self.esperar_segundos = max(1, esperar_segundos)


class NoDisponible(ErrorDominio):
    codigo = "no_disponible"
