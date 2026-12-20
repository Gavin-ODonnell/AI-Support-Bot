FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.25 /uv /usr/local/bin/uv

ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Editable install: seed.py finds data/help relative to the source tree.
COPY src ./src
COPY scripts ./scripts
COPY data/help ./data/help
RUN uv sync --frozen --no-dev

# /data holds the database and the Hugging Face cache; a named volume copies this ownership.
RUN useradd --create-home app && mkdir /data && chown app:app /data
USER app

EXPOSE 8000
CMD ["supportbot"]
