"""The HTTP API (backend/) with fake models: what the web app receives for a question.

python -m pytest backend/tests
"""

import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api import create_app
from backend.pipeline import Pipeline
from router.search import RoutedSearch, UnavailableRetriever


def item(modality, item_id, rank, **content):
    return {
        "item_id": item_id,
        "modality": modality,
        "rank": rank,
        "score": 1 / rank,
        "content": content,
        "source": {"paper_id": item_id.split("_")[0], "paper_title": "A paper"},
    }


class FakeRouter:
    def route(self, query):
        return {"route": ["table", "figure", "text"]}


class FakeSource:
    def __init__(self, *items):
        self.items, self.searches, self.fail = list(items), 0, False

    def search(self, query, *, query_id=None):
        self.searches += 1
        if self.fail:
            raise RuntimeError("out of memory")
        return {
            "status": "complete",
            "items": self.items,
            "provenance": {},
            "timings": {},
            "errors": [],
        }


class FakeJudge:
    model_path = "fake"
    error = None

    def score(self, question, entry):
        if self.error:
            raise self.error
        # Keeps the text first, then the table, and drops the rest.
        kept = {"2503.00003_7": 0.9, "2503.00001_4": 0.5}
        return {"p_yes": kept.get(entry["item_id"], 0.0)}


class FakeWriter:
    hit_token_limit = False

    def answer(self, selected):
        cited = [e["citation_id"] for e in selected["evidence"]]
        return {
            "answer": f"A wins [{', '.join(cited)}].",
            "hit_token_limit": self.hit_token_limit,
        }


@pytest.fixture
def pipeline(tmp_path):
    image = tmp_path / "2503.00002_3_a.png"
    Image.new("RGB", (3000, 1500), "white").save(image)
    figure = item(
        "figure",
        "2503.00002_3",
        1,
        caption="Figure 3: Loss",
        image_path=str(image),
        matched_images=[
            {"image_id": "2503.00002_3", "image_path": None, "score": 1.0},
            {"image_id": "2503.00002_3_a", "image_path": str(image), "score": 0.9},
        ],
    )
    table = item(
        "table",
        "2503.00001_4",
        1,
        caption="Table 4: F1",
        sub_caption=None,
        rows=[["", "SQuAD"], ["Model", "F1"], ["A", None]],
        columns=["Model", "SQuAD > F1"],
        header_rows=2,
    )
    sources = {
        "table": FakeSource(table, item("table", "2503.00001_5", 2, rows=[["x"]])),
        "figure": FakeSource(figure),
        "text": FakeSource(item("text", "2503.00003_7", 1, text="A is best.")),
    }
    engine = RoutedSearch(FakeRouter(), sources)
    return Pipeline(
        engine, FakeJudge(), 0.1, FakeWriter(), {"2503.00002_3_a": str(image)}
    )


@pytest.fixture
def client(pipeline):
    with TestClient(create_app(lambda: pipeline)) as client:
        yield client


def ask(client, query="Which model wins?"):
    response = client.post("/v1/answer", json={"query": query})
    assert response.headers["content-type"].startswith("application/x-ndjson")
    return [json.loads(line) for line in response.text.splitlines()]


def test_results_mix_the_sources_by_rank(client):
    items = client.post("/v1/search", json={"query": "q"}).json()["items"]
    assert [i["id"] for i in items] == [
        "2503.00001_T_4",
        "2503.00002_F_3",
        "2503.00003_7",
        "2503.00001_T_5",
    ]
    assert items[0]["columns"] == ["Model", "SQuAD > F1"]
    assert items[0]["rows"] == [["A", ""]]  # without the header rows
    assert items[0]["content"] == "Table 4: F1"
    assert items[3]["columns"] is None and items[3]["rows"] == [["x"]]
    assert items[1]["image_id"] == "2503.00002_3_a"  # the image with a file
    assert items[2]["content"] == "A is best."


def test_sources_are_in_the_order_the_answer_cites_them(client):
    sources, delta, done = ask(client)
    assert [s["id"] for s in sources["sources"]] == ["2503.00003_7", "2503.00001_T_4"]
    assert delta == {"type": "delta", "text": "A wins [E1, E2]."}
    assert done == {"type": "done"}


def test_results_and_answer_share_one_search(client, pipeline):
    client.post("/v1/search", json={"query": "same"})
    ask(client, " same ")
    assert pipeline.engine.retrievers["table"].searches == 1


def test_a_search_with_a_failed_source_is_shown_but_not_saved(client, pipeline):
    text = pipeline.engine.retrievers["text"]
    text.fail = True
    assert len(client.post("/v1/search", json={"query": "q"}).json()["items"]) == 3
    text.fail = False
    assert len(client.post("/v1/search", json={"query": "q"}).json()["items"]) == 4


def test_failures_are_reported(client, pipeline):
    pipeline.writer.hit_token_limit = True
    assert ask(client)[-1]["type"] == "error"
    # A full GPU must not quietly answer from less evidence.
    pipeline.judge.error = RuntimeError("CUDA out of memory")
    assert [event["type"] for event in ask(client)] == ["error"]
    for source in pipeline.engine.retrievers.values():
        source.fail = True
    assert client.post("/v1/search", json={"query": "new"}).status_code == 503
    assert [event["type"] for event in ask(client, "new")] == ["error"]


def test_unavailable_searches_are_named(client, pipeline):
    pipeline.engine.router.route = lambda query: {"route": ["figure", "text"]}
    for source in ("figure", "text"):
        pipeline.engine.retrievers[source] = UnavailableRetriever("missing files")
    response = client.post("/v1/search", json={"query": "q"})
    assert response.status_code == 503
    assert "figure and text search" in response.json()["detail"]
    assert ask(client, "q") == [{"type": "error", "message": response.json()["detail"]}]


def test_a_judge_that_always_fails_is_an_error_not_missing_evidence(client, pipeline):
    pipeline.judge.error = ValueError("broken")
    assert [event["type"] for event in ask(client)] == ["error"]


def test_figures_are_small_png_files_from_the_index_only(client):
    response = client.get("/v1/figures/2503.00002_3_a")
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG") and len(response.content) < 100_000
    assert client.get("/v1/figures/2503.00002_3").status_code == 404
    assert client.get("/v1/figures/..%2F..%2Fsecret").status_code == 404


@pytest.mark.parametrize("query", ["", "   ", "x" * 513])
def test_empty_and_long_questions_are_refused(client, query):
    assert client.post("/v1/search", json={"query": query}).status_code == 422
