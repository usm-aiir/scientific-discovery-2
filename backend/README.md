# Backend

Keeps every model loaded and answers questions over HTTP, for the web app. It runs the same code
as the command line, with the same settings: [router/](../router/README.md),
[orchestrator/](../orchestrator/README.md), then [generation/](../generation/README.md).

```text
browser ──► frontend ──► api-gateway ──► backend ──► router ──► orchestrator ──► generation
```

| | |
|---|---|
| `POST /v1/search` | everything the search found, each source's best item first |
| `POST /v1/answer` | the kept items, then the answer, as one JSON object per line |
| `GET /v1/figures/<image id>` | a figure from the index, at most 1024 pixels wide or tall |
| `GET /v1/health` | answers once the models are loaded |

Both `POST` requests take `{"query": "..."}`.

## Run it with Docker

This needs Docker with the NVIDIA Container Toolkit, the models and search files from the root
README, and two GPUs. From the repository folder:

```sh
export HF_HOME=/mnt/netstore1_home/<your user>/HF
export BACKEND_USER="$(id -u):$(id -g)"    # so the container can read your files
docker compose up --build
```

The web app is then on port 3000. Until the models are loaded, it says that an internal service is
unavailable.

`router/model` and `table_retrieval/model` must exist in this folder (the `assets download`
commands put them there).

## Run it without Docker

Run each part in its own terminal, from the repository folder. The last two need
[Bun](https://bun.com), and `bun install` once:

```sh
python -m uvicorn backend.api:app --port 8000
PORT=3001 BACKEND_URL=http://localhost:8000 bun api-gateway/src/index.ts
cd frontend && bun run dev
```

An environment made before the web app was added still needs `fastapi` and `uvicorn`, at the
versions in `requirements.txt`.

## GPUs

The command line loads one stage after the other, but here all models stay loaded, so they are
split over two GPUs:

| Variable | Default | What runs there |
|---|---|---|
| `SEARCH_DEVICE` | `cuda:0` | the router model and the three searches |
| `MODEL_DEVICE` | the last GPU | the judge (23 GB) and the answer model (17 GB) |

These replace the devices in `router/settings.json` and `orchestrator/settings.json`, which the
command line still uses. Questions take turns on each GPU.

## Tests

```sh
python -m pytest backend/tests    # fake models, no GPU, a few seconds
```
