"""Contraseñas (Argon2id) y tokens de sesión."""

import hashlib
import secrets

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

_hasher = PasswordHasher()
# Hash de relleno para que verificar un usuario inexistente tarde lo mismo que uno real.
_HASH_RELLENO = _hasher.hash(secrets.token_urlsafe(16))
LARGO_MINIMO_CLAVE = 12


def cifrar_clave(clave: str) -> str:
    return _hasher.hash(clave)


def verificar_clave(clave_hash: str | None, clave: str) -> bool:
    try:
        return _hasher.verify(clave_hash or _HASH_RELLENO, clave) and clave_hash is not None
    except (VerificationError, InvalidHashError):
        return False


def requiere_recifrado(clave_hash: str) -> bool:
    return _hasher.check_needs_rehash(clave_hash)


def nuevo_token() -> str:
    return secrets.token_urlsafe(32)


def huella_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def clave_temporal() -> str:
    """Clave inicial de una cuenta. Se muestra una sola vez y debe cambiarse en el primer ingreso."""
    return secrets.token_urlsafe(12)


def token_csrf(token: str) -> str:
    """Se deriva de la sesión: no se guarda y solo lo conoce quien puede leer la respuesta de la API."""
    return hashlib.sha256(f"csrf:{token}".encode()).hexdigest()


def coincide(recibido: str | None, esperado: str) -> bool:
    return recibido is not None and secrets.compare_digest(recibido.encode(), esperado.encode())
