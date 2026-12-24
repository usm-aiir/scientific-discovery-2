"""The HTTP API of the question answering system. api-gateway/ is its only client.

    python -m uvicorn backend.api:app --port 8000

The models load before the first request is accepted, which takes several minutes.
"""

import io
import json
import logging
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, StringConstraints

from orchestrator.relevance import load_figure

from .pipeline import Pipeline, SearchError

logging.basicConfig(level=logging.INFO)


class Question(BaseModel):
    """The body of a search or answer request."""

    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)
    ]


class Health(BaseModel):
    """The service is ready."""

    status: Literal["OK"] = "OK"


def create_app(load=Pipeline.load):
    """Build the API; load() returns the Pipeline when the server starts."""

    @asynccontextmanager
    async def lifespan(app):
        app.state.pipeline = load()
        yield

    app = FastAPI(title="Scientific Discovery", lifespan=lifespan)

    @app.get("/v1/health")
    def health() -> Health:
        return Health()

    @app.post("/v1/search")
    def search(question: Question, request: Request):
        try:
            return {"items": request.app.state.pipeline.candidates(question.query)}
        except SearchError as error:
            raise HTTPException(503, str(error)) from error

    @app.post("/v1/answer")
    def answer(question: Question, request: Request):
        events = request.app.state.pipeline.answer_events(question.query)
        lines = (json.dumps(event, ensure_ascii=False) + "\n" for event in events)
        return StreamingResponse(lines, media_type="application/x-ndjson")

    @app.get("/v1/figures/{image_id}")
    def figure(image_id: str, request: Request):
        path = request.app.state.pipeline.images.get(image_id)
        if path is None:
            raise HTTPException(404, "Figure not found.")
        try:
            image = load_figure(path)
        except OSError as error:
            raise HTTPException(404, "Figure not found.") from error
        # As the models see it: at most 1024 pixels, since some files are 180 megapixels.
        png = io.BytesIO()
        with image:
            image.save(png, "PNG")
        return Response(png.getvalue(), media_type="image/png")

    return app


app = create_app()
