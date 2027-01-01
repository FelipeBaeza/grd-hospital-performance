"""La API cumple ``contratos/openapi.yaml``: rutas, códigos de respuesta y forma de cada cuerpo."""

from pathlib import Path
from typing import Any

import httpx
import jsonschema
import pytest
import yaml

from plataforma.configuracion import Configuracion
from plataforma.principal import PREFIJO, crear_aplicacion

from .conftest import CLAVE, cliente_de, crear_cuenta, entrar

pytestmark = pytest.mark.anyio
RAIZ = Path(__file__).resolve().parents[2]
CONTRATO = yaml.safe_load((RAIZ / "contratos" / "openapi.yaml").read_text(encoding="utf8"))


def operaciones() -> list[tuple[str, str]]:
    rutas = crear_aplicacion(Configuracion(entorno="pruebas")).openapi()["paths"]
    return [(m, r.removeprefix(PREFIJO)) for r, ms in rutas.items() for m in ms]


def validar(metodo: str, ruta: str, respuesta: httpx.Response) -> None:
    definida = CONTRATO["paths"][ruta][metodo]["responses"][str(respuesta.status_code)]
    if "$ref" in definida:
        definida = CONTRATO["components"]["responses"][definida["$ref"].rsplit("/", 1)[1]]
    for cabecera in definida.get("headers", {}):
        assert cabecera in respuesta.headers
    if "content" not in definida:
        assert respuesta.content == b""
        return
    esquema = {**definida["content"]["application/json"]["schema"], "components": CONTRATO["components"]}
    jsonschema.Draft202012Validator(esquema, format_checker=jsonschema.FormatChecker()).validate(
        respuesta.json()
    )


def test_toda_ruta_esta_en_el_contrato() -> None:
    hechas = operaciones()
    assert len(hechas) == 9
    for metodo, ruta in hechas:
        assert metodo in CONTRATO["paths"][ruta], (metodo, ruta)


def test_el_contrato_es_el_del_plan() -> None:
    plan = RAIZ.parent / "docs" / "fase6_despliegue" / "planificacion" / "contratos"
    if not plan.exists():
        pytest.skip("el plan no está en esta copia")
    for archivo in sorted(plan.iterdir()):
        assert archivo.read_bytes() == (RAIZ / "contratos" / archivo.name).read_bytes(), archivo.name


async def test_las_respuestas_cumplen_el_contrato(config: Configuracion) -> None:
    async with cliente_de(config) as c:
        usuario, nueva = await crear_cuenta(config), "otra-clave-bien-larga"
        vistas: set[tuple[str, str, int]] = set()

        async def pedir(metodo: str, ruta: str, estado: int, url: str | None = None, **kw: Any) -> Any:
            r = await c.request(metodo, url or ruta, **kw)
            assert r.status_code == estado, (metodo, ruta, r.text)
            validar(metodo, ruta, r)
            vistas.add((metodo, ruta, estado))
            return r.json() if r.content else None

        await pedir("get", "/salud", 503)
        await pedir("get", "/sesion", 401)
        await pedir("post", "/sesion", 401, json={"usuario": usuario, "clave": "clave-equivocada"})
        await pedir("post", "/sesion", 422, json={"usuario": usuario})
        await pedir("post", "/sesion", 200, json={"usuario": usuario, "clave": CLAVE})
        await pedir("delete", "/sesion", 403)
        await entrar(c, usuario)
        await pedir("get", "/sesion", 200)
        await pedir("put", "/cuenta/clave", 422, json={"clave_actual": CLAVE, "clave_nueva": "corta"})
        await pedir("put", "/cuenta/clave", 204, json={"clave_actual": CLAVE, "clave_nueva": nueva})
        admins, uno = "/administracion/administradores", "/administracion/administradores/{id}"
        creado = await pedir("post", admins, 201, json={"usuario": f"{usuario}.b"})
        await pedir("post", admins, 409, json={"usuario": f"{usuario}.b"})
        await pedir("post", admins, 422, json={"usuario": "x"})
        await pedir("get", admins, 200)
        url = f"{admins}/{creado['administrador']['id']}"
        await pedir("patch", uno, 200, url, json={"activo": False})
        await pedir("patch", uno, 422, url, json={"activo": "quizás"})
        await pedir(
            "patch", uno, 404, f"{admins}/00000000-0000-0000-0000-000000000000", json={"activo": True}
        )
        await pedir("get", "/administracion/registro", 200)
        await pedir("get", "/administracion/registro", 422, "/administracion/registro?limite=0")
        await pedir("delete", "/sesion", 204)
    assert {(m, r) for m, r, _ in vistas} == set(operaciones())


async def test_direcciones_y_metodos_que_no_existen(anonimo: httpx.AsyncClient) -> None:
    for r in (
        await anonimo.get("/no-existe"),
        await anonimo.put("/salud"),
        await anonimo.get("/openapi.json"),
    ):
        assert r.status_code in (404, 405)
        assert set(r.json()) == {"codigo", "mensaje", "campos"}
