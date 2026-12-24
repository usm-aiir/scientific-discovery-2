# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:0.14.0-trixie-slim AS build

ENV UV_PYTHON_INSTALL_DIR=/python UV_PYTHON_PREFERENCE=only-managed UV_NO_CACHE=1
RUN uv venv --python 3.14.11 /venv

COPY requirements.txt /requirements.txt
RUN uv pip install --python /venv --requirements /requirements.txt

FROM gcr.io/distroless/cc-debian13:nonroot AS release

COPY --from=build /python /python
COPY --from=build /venv /venv

WORKDIR /app
COPY shared shared
COPY router router
COPY table_retrieval table_retrieval
COPY figure_retrieval figure_retrieval
COPY text_retrieval text_retrieval
COPY orchestrator orchestrator
COPY generation generation
COPY backend backend

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp HF_HOME=/huggingface
EXPOSE 8000/tcp

HEALTHCHECK --interval=30s --timeout=5s --start-period=30m --retries=3 CMD ["/venv/bin/python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/v1/health', timeout=4)"]

ENTRYPOINT ["/venv/bin/python"]
CMD ["-m", "uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
