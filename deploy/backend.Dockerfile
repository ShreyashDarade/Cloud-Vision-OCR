# API, worker and caller. The same image runs all three.
FROM python:3.11-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /usr/local/bin/uv
WORKDIR /srv/foliotext/backend
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY backend/ ./
# Runs from this folder, where the engine settings and database changes are too.
RUN uv sync --frozen --no-dev

FROM python:3.11-slim
# bubblewrap gives uploaded files and engines a process without network or other files.
# PaddleOCR and docTR load libgl1 and libglib, though nothing is ever shown on a screen.
RUN apt-get update \
 && apt-get install -y --no-install-recommends bubblewrap tesseract-ocr tesseract-ocr-osd libgomp1 \
      libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 10001 --create-home foliotext \
 && mkdir -p /data /vault && chown foliotext /data /vault && chmod 700 /vault
COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /usr/local/bin/uv
COPY --from=build /srv/foliotext /srv/foliotext
ENV PATH=/srv/foliotext/backend/.venv/bin:$PATH \
    FOLIOTEXT_DATA_FOLDER=/data FOLIOTEXT_API_HOST=0.0.0.0
WORKDIR /srv/foliotext/backend
USER foliotext
EXPOSE 8000
CMD ["foliotext", "api"]
