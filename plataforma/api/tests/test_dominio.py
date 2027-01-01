"""Reglas puras: privacidad, límites y claves."""

import pytest

from plataforma.dominio import privacidad
from plataforma.dominio.errores import DemasiadosIntentos
from plataforma.infraestructura.seguridad import claves
from plataforma.infraestructura.seguridad.limites import LimitadorPorMinuto


@pytest.mark.parametrize(
    ("texto", "rut", "fechas"),
    [
        ("sin nada", 0, 0),
        ("RUT 12.345.678-5", 1, 0),
        ("ingreso 2024-03-15", 0, 1),
        ("15/03/2024 y 9876543-K", 1, 1),
    ],
)
def test_detecta_rut_y_fechas(texto: str, rut: int, fechas: int) -> None:
    assert privacidad.contar_patrones(texto) == {"rut": rut, "fechas": fechas}


@pytest.mark.parametrize(
    ("valor", "hallazgos"), [(0, 0), (1, 1), (9, 1), (10, 0), ("7", 1), ("", 0), (None, 0), (3.5, 0)]
)
def test_celdas_pequenas_en_columnas_de_conteo(valor: object, hallazgos: int) -> None:
    assert privacidad.celdas_pequenas([{"n": valor}]) == hallazgos
    assert privacidad.celdas_pequenas([{"n_egresos": valor}]) == hallazgos
    assert privacidad.celdas_pequenas([{"oe": valor}]) == 0  # una razón no es un conteo


@pytest.mark.parametrize(("valor", "esperado"), [(0, 0), (4, 0), (5, 10), (14, 10), (12365, 12370)])
def test_redondeo_a_la_decena(valor: int, esperado: int) -> None:
    assert privacidad.redondear_a_decena(valor) == esperado


def test_limitador_corta_al_superar_el_maximo() -> None:
    limite = LimitadorPorMinuto(3)
    for _ in range(3):
        limite.registrar("a")
    with pytest.raises(DemasiadosIntentos) as error:
        limite.registrar("a")
    assert 1 <= error.value.esperar_segundos <= 61
    limite.registrar("b")  # otra dirección no se ve afectada


def test_claves() -> None:
    cifrada = claves.cifrar_clave("una-clave-larga-123")
    assert claves.verificar_clave(cifrada, "una-clave-larga-123")
    assert not claves.verificar_clave(cifrada, "otra")
    assert not claves.verificar_clave(None, "cualquiera")
    assert not claves.coincide(None, "x") and claves.token_csrf("t") != claves.huella_token("t")
