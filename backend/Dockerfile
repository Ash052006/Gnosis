FROM ghcr.io/astral-sh/uv:0.5.11 AS uv

FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY --from=uv /uv /uvx /bin/

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY alembic.ini ./
COPY migrations ./migrations
COPY src ./src
RUN uv sync --frozen --no-dev

RUN groupadd --system gnosis && useradd --system --gid gnosis --create-home gnosis \
    && chown -R gnosis:gnosis /app

USER gnosis

EXPOSE 8000

CMD ["uvicorn", "gnosis.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
