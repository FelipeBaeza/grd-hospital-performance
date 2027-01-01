# API. Se construye desde api/. Dos etapas: uv instala las versiones fijas y se copia solo el entorno final.
FROM python:3.12-slim AS construccion
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/entorno UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project
COPY src ./src
RUN uv sync --frozen --no-default-groups --no-editable

FROM python:3.12-slim
RUN useradd --system --uid 10001 --no-create-home plataforma
ENV PATH=/opt/entorno/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PLATAFORMA_ENTORNO=produccion
WORKDIR /app
COPY --from=construccion /opt/entorno /opt/entorno
COPY alembic.ini ./
COPY alembic ./alembic
COPY herramientas ./herramientas
RUN chmod -R a+rX /app
USER plataforma
EXPOSE 8000
# Revisa que el proceso atienda. Si hay datos publicados lo dice /api/v1/salud, que responde 503 mientras no los haya.
HEALTHCHECK --interval=10s --timeout=3s --retries=6 CMD python -c "import socket; socket.create_connection(('127.0.0.1', 8000), 2)"
# Sin registro de uvicorn: el de la aplicación guarda la ruta sin los datos consultados.
CMD ["uvicorn", "plataforma.principal:aplicacion", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--proxy-headers", "--forwarded-allow-ips", "*"]
