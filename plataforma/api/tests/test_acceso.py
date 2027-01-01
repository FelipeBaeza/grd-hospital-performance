"""Sesión, bloqueo, clave inicial, administradores y registro (RF16 a RF18, RF24, RNF07 a RNF09)."""

import asyncio
import logging
from datetime import timedelta
from uuid import UUID

import httpx
import pytest
from herramientas.crear_administrador import crear
from sqlalchemy import select, update

from plataforma.configuracion import Configuracion, obtener_configuracion
from plataforma.infraestructura.bd.conexion import crear_fabrica, crear_motor
from plataforma.infraestructura.bd.tablas import AdministradorTabla, IntentoTabla, SesionTabla

from .conftest import CLAVE, cliente_de, crear_cuenta, entrar
from .test_contrato import operaciones

pytestmark = pytest.mark.anyio
ADMINS = "/administracion/administradores"


async def _ejecutar(config: Configuracion, consulta) -> list:  # type: ignore[no-untyped-def,type-arg]
    motor = crear_motor(config.url_base_datos)
    async with crear_fabrica(motor)() as s, s.begin():
        r = await s.execute(consulta)
        filas = [tuple(f) for f in r] if consulta.is_select else []
    await motor.dispose()
    return filas


# ------------------------------------------------------------------ permisos
@pytest.mark.parametrize(("metodo", "ruta"), [o for o in operaciones() if o[1].startswith("/administracion")])
async def test_la_administracion_siempre_exige_sesion(
    anonimo: httpx.AsyncClient, config: Configuracion, metodo: str, ruta: str
) -> None:
    url = ruta.replace("{id}", "00000000-0000-0000-0000-000000000000")
    assert (await anonimo.request(metodo, url, json={})).status_code == 401
    anonimo.cookies.set("sesion", "token-inventado")
    assert (await anonimo.request(metodo, url, json={})).status_code == 401
    async with cliente_de(config) as c:  # con clave inicial solo se puede cambiar la clave
        await entrar(c, await crear_cuenta(config, debe_cambiar=True))
        r = await c.request(metodo, url, json={})
        assert r.status_code == 403 and r.json()["codigo"] == "debe_cambiar_clave"


async def test_toda_accion_exige_el_token_csrf(admin: httpx.AsyncClient) -> None:
    id_ = "00000000-0000-0000-0000-000000000000"
    for token in (None, "x" * 64, "ñ" * 32):
        admin.headers.pop("X-CSRF-Token", None)
        cabecera = {} if token is None else {"X-CSRF-Token": token.encode()}
        for metodo, url, cuerpo in (
            ("DELETE", "/sesion", None),
            ("PUT", "/cuenta/clave", {"clave_actual": CLAVE, "clave_nueva": "otra-clave-bien-larga"}),
            ("POST", ADMINS, {"usuario": "no.debe.existir"}),
            ("PATCH", f"{ADMINS}/{id_}", {"activo": True}),
        ):
            assert (await admin.request(metodo, url, json=cuerpo, headers=cabecera)).status_code == 403, url
    assert "no.debe.existir" not in (await admin.get(ADMINS)).text


async def test_un_formulario_ajeno_no_inicia_sesion(anonimo: httpx.AsyncClient) -> None:
    r = await anonimo.post(
        "/sesion", content='{"usuario":"abc","clave":"123456789012"}', headers={"Content-Type": "text/plain"}
    )
    assert r.status_code == 422


# ------------------------------------------------------------------ sesión
async def test_la_cookie_es_segura(config: Configuracion) -> None:
    usuario = await crear_cuenta(config)
    for segura in (False, True):
        async with cliente_de(config.model_copy(update={"cookie_segura": segura})) as c:
            r = await entrar(c, usuario.upper())  # mayúsculas y minúsculas son la misma cuenta
            cookie = r.headers["set-cookie"].lower()
            assert "httponly" in cookie and "samesite=strict" in cookie and "path=/api" in cookie
            assert ("secure" in cookie) is segura
            assert CLAVE not in r.text and c.cookies.get("sesion", "x") not in r.text


async def test_cerrar_sesion_la_invalida(config: Configuracion) -> None:
    async with cliente_de(config) as c:
        await entrar(c, await crear_cuenta(config))
        token = c.cookies.get("sesion") or ""
        assert (await c.delete("/sesion")).status_code == 204
        c.cookies.set("sesion", token, path="/api")  # una cookie copiada deja de servir
        assert (await c.get("/sesion")).status_code == 401


async def test_la_sesion_vence(admin: httpx.AsyncClient, config: Configuracion) -> None:
    usuario = (await admin.get("/sesion")).json()["usuario"]
    yo = select(AdministradorTabla.id).where(AdministradorTabla.usuario == usuario).scalar_subquery()
    (fila,) = await _ejecutar(config, select(SesionTabla.vence_en).where(SesionTabla.administrador_id == yo))
    vencida = fila[0] - timedelta(hours=9)
    await _ejecutar(
        config, update(SesionTabla).where(SesionTabla.administrador_id == yo).values(vence_en=vencida)
    )
    assert (await admin.get("/sesion")).status_code == 401


# ------------------------------------------------------------------ bloqueo
@pytest.mark.parametrize("existe", [True, False])
async def test_cinco_fallos_bloquean_quince_minutos(config: Configuracion, existe: bool) -> None:
    usuario = await crear_cuenta(config) if existe else "nadie.con.este.nombre"
    async with cliente_de(config) as c:
        respuestas = [await entrar(c, usuario, "clave-equivocada") for _ in range(7)]
        assert [r.status_code for r in respuestas] == [401] * 5 + [429] * 2
        # La respuesta no revela si la cuenta existe.
        assert respuestas[0].json()["mensaje"] == "El usuario o la clave no son correctos."
        assert 800 < int(respuestas[-1].headers["Retry-After"]) <= 901
        assert (await entrar(c, usuario)).status_code == 429  # ni con la clave correcta
        momentos = await _ejecutar(config, select(IntentoTabla.id, IntentoTabla.momento))
        for id_, momento in momentos:
            atras = momento - timedelta(minutes=16)
            await _ejecutar(config, update(IntentoTabla).where(IntentoTabla.id == id_).values(momento=atras))
        assert (await entrar(c, usuario)).status_code == (200 if existe else 401)


async def test_intentos_simultaneos_no_superan_el_maximo(config: Configuracion) -> None:
    usuario = await crear_cuenta(config)
    async with cliente_de(config) as c:
        rs = await asyncio.gather(*(entrar(c, usuario, "clave-equivocada") for _ in range(10)))
    assert sum(r.status_code == 401 for r in rs) <= 5
    assert {r.status_code for r in rs} <= {401, 429}


async def test_un_ingreso_correcto_reinicia_la_cuenta(config: Configuracion) -> None:
    usuario = await crear_cuenta(config)
    async with cliente_de(config) as c:
        for _ in range(2):
            for _ in range(4):
                assert (await entrar(c, usuario, "clave-equivocada")).status_code == 401
            assert (await entrar(c, usuario)).status_code == 200


async def test_limite_por_direccion(config: Configuracion) -> None:
    async with cliente_de(config.model_copy(update={"limite_sesion_por_minuto": 2})) as c:
        rs = [await entrar(c, f"inventado.{i}", "clave-equivocada") for i in range(3)]
        assert [r.status_code for r in rs] == [401, 401, 429] and "Retry-After" in rs[2].headers


# ------------------------------------------------------------------ cuentas
async def test_recorrido_de_un_administrador_nuevo(config: Configuracion, admin: httpx.AsyncClient) -> None:
    creador = (await admin.get("/sesion")).json()["usuario"]
    r = (await admin.post(ADMINS, json={"usuario": "  Persona.Nueva "})).json()
    temporal, cuenta = r["clave_temporal"], r["administrador"]
    assert cuenta["usuario"] == "persona.nueva" and cuenta["creado_por"] == creador and len(temporal) >= 16
    assert temporal not in (await admin.get(ADMINS)).text + (await admin.get("/administracion/registro")).text
    async with cliente_de(config) as c, cliente_de(config) as otra:
        assert (await entrar(c, "persona.nueva", temporal)).json()["debe_cambiar_clave"] is True
        await entrar(otra, "persona.nueva", temporal)
        assert (await c.get(ADMINS)).status_code == 403
        mala = await c.put("/cuenta/clave", json={"clave_actual": "no-es-la-clave", "clave_nueva": CLAVE})
        assert mala.status_code == 422 and mala.json()["campos"] == ["clave_actual"]
        igual = await c.put("/cuenta/clave", json={"clave_actual": temporal, "clave_nueva": temporal})
        assert igual.status_code == 422 and igual.json()["campos"] == ["clave_nueva"]
        assert (
            await c.put("/cuenta/clave", json={"clave_actual": temporal, "clave_nueva": CLAVE})
        ).status_code == 204
        assert (await c.get(ADMINS)).status_code == 200
        assert (await otra.get("/sesion")).status_code == 401  # las demás sesiones se cierran
        assert (await entrar(otra, "persona.nueva", temporal)).status_code == 401
        # Al desactivarla, su sesión se corta y no puede volver a entrar.
        assert (await admin.patch(f"{ADMINS}/{cuenta['id']}", json={"activo": False})).status_code == 200
        assert (await c.get(ADMINS)).status_code == 401
        assert (await entrar(c, "persona.nueva")).status_code == 401
        assert (await admin.patch(f"{ADMINS}/{cuenta['id']}", json={"activo": True})).json()["activo"] is True
        assert (await entrar(c, "persona.nueva")).status_code == 200


async def test_la_clave_se_guarda_con_argon2id(config: Configuracion) -> None:
    usuario = await crear_cuenta(config)
    consulta = select(AdministradorTabla.clave_hash).where(AdministradorTabla.usuario == usuario)
    ((guardada,),) = await _ejecutar(config, consulta)
    assert guardada.startswith("$argon2id$")


async def test_nadie_se_desactiva_a_si_mismo(admin: httpx.AsyncClient) -> None:
    yo = (await admin.get("/sesion")).json()["usuario"]
    mi_id = next(a["id"] for a in (await admin.get(ADMINS)).json() if a["usuario"] == yo)
    assert (await admin.patch(f"{ADMINS}/{mi_id}", json={"activo": False})).status_code == 409


async def test_dos_administradores_no_se_desactivan_a_la_vez(config: Configuracion) -> None:
    """Aunque lo pidan en el mismo instante, siempre queda al menos uno activo."""
    if config.url_base_datos.startswith("sqlite"):
        pytest.skip("SQLite no bloquea filas; esta prueba corre en PostgreSQL")
    a, b = await crear_cuenta(config), await crear_cuenta(config)
    await _ejecutar(
        config,
        update(AdministradorTabla).where(AdministradorTabla.usuario.not_in([a, b])).values(activo=False),
    )
    ids = dict(await _ejecutar(config, select(AdministradorTabla.usuario, AdministradorTabla.id)))
    async with cliente_de(config) as ca, cliente_de(config) as cb:
        await entrar(ca, a)
        await entrar(cb, b)
        await asyncio.gather(
            ca.patch(f"{ADMINS}/{ids[b]}", json={"activo": False}),
            cb.patch(f"{ADMINS}/{ids[a]}", json={"activo": False}),
        )
    activos = select(AdministradorTabla.usuario).where(AdministradorTabla.activo.is_(True))
    assert len(await _ejecutar(config, activos)) == 1


async def test_cuenta_creada_desde_la_consola(config: Configuracion, monkeypatch: pytest.MonkeyPatch) -> None:
    obtener_configuracion.cache_clear()
    monkeypatch.setenv("PLATAFORMA_URL_BASE_DATOS", config.url_base_datos)
    temporal = await crear("primera.cuenta")
    obtener_configuracion.cache_clear()
    async with cliente_de(config) as c:
        assert (await entrar(c, "primera.cuenta", temporal)).json()["debe_cambiar_clave"] is True


# ------------------------------------------------------------------ registro y privacidad
async def test_el_registro_dice_quien_y_que(admin: httpx.AsyncClient) -> None:
    yo = (await admin.get("/sesion")).json()["usuario"]
    id_ = (await admin.post(ADMINS, json={"usuario": f"{yo}.r"})).json()["administrador"]["id"]
    assert UUID(id_)
    await admin.patch(f"{ADMINS}/{id_}", json={"activo": False})
    filas = (await admin.get("/administracion/registro?limite=3")).json()
    assert [(f["usuario"], f["accion"], f["detalle"]) for f in filas] == [
        (yo, "desactivó un administrador", f"{yo}.r"),
        (yo, "creó un administrador", f"{yo}.r"),
        (yo, "inició sesión", None),
    ]


async def test_los_errores_no_repiten_lo_enviado(anonimo: httpx.AsyncClient) -> None:
    r = await anonimo.post("/sesion", json={"usuario": "secreto.usuario", "clave": "corta", "rut 1-9": 1})
    assert r.status_code == 422 and r.json()["campos"] == ["(campo no permitido)", "clave"]
    assert "secreto" not in r.text and "corta" not in r.text and "1-9" not in r.text


async def test_los_registros_tecnicos_no_guardan_claves(
    config: Configuracion, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    usuario = await crear_cuenta(config)
    async with cliente_de(config) as c:
        await entrar(c, usuario, "clave-equivocada")
        await entrar(c, usuario)
        token = c.cookies.get("sesion") or "?"
        await c.patch(f"{ADMINS}/00000000-0000-0000-0000-000000000000", json={"activo": True})
    # Solo los registros de la plataforma; httpx es el cliente de la prueba y aiosqlite no se usa en producción.
    propios = [r.getMessage() for r in caplog.records if r.name.split(".")[0] not in ("httpx", "aiosqlite")]
    salida = "".join(capsys.readouterr()) + "\n".join(propios)
    assert "/administracion/administradores/{id}" in salida
    for secreto in (CLAVE, "clave-equivocada", token, usuario, "00000000-0000"):
        assert secreto not in salida
