"""Límite de peticiones por clave en ventana deslizante de un minuto (en memoria, un solo proceso)."""

import time
from collections import defaultdict, deque

from plataforma.dominio.errores import DemasiadosIntentos


class LimitadorPorMinuto:
    def __init__(self, maximo: int, ventana_segundos: float = 60.0) -> None:
        self._maximo = maximo
        self._ventana = ventana_segundos
        self._visitas: defaultdict[str, deque[float]] = defaultdict(deque)

    def registrar(self, clave: str) -> None:
        ahora = time.monotonic()
        cola = self._visitas[clave]
        while cola and ahora - cola[0] > self._ventana:
            cola.popleft()
        if len(cola) >= self._maximo:
            raise DemasiadosIntentos(
                "Demasiadas solicitudes. Espere un minuto.", int(self._ventana - (ahora - cola[0])) + 1
            )
        cola.append(ahora)
        if len(self._visitas) > 10_000:  # evita que crezca sin límite
            for k in [k for k, v in self._visitas.items() if not v or ahora - v[-1] > self._ventana]:
                del self._visitas[k]
