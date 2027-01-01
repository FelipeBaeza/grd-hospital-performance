# Plataforma de indicadores hospitalarios ajustados por riesgo

Fase 6 de la tesis. El plan está en `docs/fase6_despliegue/planificacion/Plan_Software_Fase6.md`.

**Estado:** etapa 2, base. Funcionan el sitio, el ingreso y las cuentas de administrador. Todavía no hay indicadores ni datos.

| Carpeta | Contenido |
|---|---|
| `api/` | API en Python 3.12 con FastAPI, y sus pruebas |
| `web/` | Sitio en Vue 3 con TypeScript, y sus pruebas |
| `contratos/` | Contrato de la API y del paquete de datos. Primero se cambia el contrato y después el código |
| `despliegue/` | Docker Compose, ejemplo de configuración y revisión automática |

## Abrirla en su computador

Solo necesita Docker. Desde esta carpeta:

```bash
cp despliegue/.env.example despliegue/.env     # escriba una clave en POSTGRES_PASSWORD
docker compose -f despliegue/docker-compose.yml up -d --build
docker compose -f despliegue/docker-compose.yml exec api python -m herramientas.crear_administrador su.usuario
```

El último comando muestra una clave temporal. Abra <http://127.0.0.1:8080>, entre en «Administración» y cámbiela.

Para apagarla, sin perder las cuentas: `docker compose -f despliegue/docker-compose.yml down`.

Si el único administrador olvida su clave, cree otra cuenta con el mismo comando y desactive la anterior.

## Pruebas

```bash
cd api && uv sync && uv run ruff check . && uv run mypy && uv run pytest --cov
cd web && npm ci && npm run build && npm test          # Node 22 o superior
```

Las pruebas de la API usan SQLite. Para repetirlas en PostgreSQL, defina `PLATAFORMA_PRUEBAS_URL`. Esa base se vacía, y su nombre debe terminar en `_pruebas`. La prueba de dos administradores simultáneos solo corre ahí.

Si cambia `contratos/openapi.yaml`, actualice los tipos de la web con `npm run api`.

## Reglas

- Nunca se sube `despliegue/.env`, datos de pacientes ni modelos.
- Quien consulta no necesita cuenta. Toda la administración exige sesión, y lo revisa el servidor.
- Las versiones de `numpy`, `pandas`, `scipy`, `scikit-learn` y `joblib` son las que crearon los modelos de la Fase 4: no se actualizan.
