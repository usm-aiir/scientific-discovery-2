"""Keep every model loaded and answer questions with the same code as the command line.

search() is router/search.py, and answer_events() adds orchestrator/select_evidence.py and
generation/generate_answer.py, with their own settings. Only the GPUs are chosen here, because
the command line loads one stage after the other and the web app needs all of them at once.
"""

import logging
import os
import threading

from orchestrator.select_evidence import select_evidence
from router.contract import mixed_id

SEARCH_DEVICE = "cuda:0"
MAX_SAVED_SEARCHES = 128

SEARCH_FAILED = "The search failed."
SEARCH_UNAVAILABLE = "This question needs {} search, which is not available right now."
ANSWER_FAILED = "The answer could not be written."
ANSWER_CUT_OFF = "The answer was cut off because it reached the length limit."

log = logging.getLogger(__name__)


class SearchError(Exception):
    """No source could be searched."""


def to_candidate(item):
    """Turn a retrieved item (router/contract.py) into what the web app shows."""
    content = item["content"]
    paper_id = item["item_id"].split("_", 1)[0]
    candidate = {
        "id": mixed_id(item),
        "type": item["modality"],
        "document_id": paper_id,
        "document_title": item["source"].get("paper_title") or f"arXiv:{paper_id}",
        "score": item["score"],
    }
    if item["modality"] == "text":
        return {**candidate, "content": content.get("text") or ""}
    captions = [content.get("caption")]
    if item["modality"] == "figure":
        # The image the judge and the answer model see: the best one that has a file.
        image_id = next(
            (
                image["image_id"]
                for image in content.get("matched_images") or []
                if image["image_path"] == content["image_path"]
            ),
            None,
        )
        details = {"image_id": image_id if content["image_path"] else None}
    else:
        captions.append(content.get("sub_caption"))
        rows = content.get("rows") or []
        columns = content.get("columns")
        if columns:
            rows = rows[content.get("header_rows", 0) :]
        details = {
            "columns": columns,
            "rows": [
                ["" if cell is None else str(cell) for cell in row] for row in rows
            ],
        }
    return {**candidate, "content": " ".join(filter(None, captions)), **details}


def interleave(package):
    """List the items of all sources: every source's first, then every second, and so on.

    Scores are only comparable within one source, so they cannot order the whole list.
    """
    items = [i for result in package["modalities"].values() for i in result["items"]]
    return sorted(items, key=lambda item: item["rank"])


class Pipeline:
    """The loaded search, judge and answer models. One question at a time uses each GPU."""

    def __init__(self, engine, judge, keep_threshold, writer, images=None):
        """
        Keep the loaded models together.

        Parameters
        ----------
        engine : router.search.RoutedSearch
        judge : orchestrator.relevance.RelevanceJudge
        keep_threshold : float
            From orchestrator/settings.json.
        writer : generation.generate_answer.AnswerWriter
        images : dict, optional
            {image id: file} of every image in the figure index.
        """
        self.engine, self.judge, self.writer = engine, judge, writer
        self.keep_threshold = keep_threshold
        self.images = images or {}
        self._search_lock, self._model_lock = threading.Lock(), threading.Lock()
        self._saved = {}

    @classmethod
    def load(cls):
        """Load everything. SEARCH_DEVICE and MODEL_DEVICE choose the GPUs."""
        import torch

        from generation.generate_answer import MODEL, REVISION, AnswerWriter
        from orchestrator.relevance import RelevanceJudge
        from orchestrator.select_evidence import load_judge_settings
        from router.search import RoutedSearch, load_config
        from shared.downloads import hf_model

        search_device = os.environ.get("SEARCH_DEVICE") or SEARCH_DEVICE
        last_gpu = max(torch.cuda.device_count() - 1, 0)
        model_device = os.environ.get("MODEL_DEVICE") or f"cuda:{last_gpu}"

        config = load_config()
        for section in (config, config["figure"], config["text"]):
            section["device"] = search_device
        log.info("Loading the searches on %s", search_device)
        engine = RoutedSearch.from_config(config)
        figures = getattr(engine.retrievers["figure"], "searcher", None)
        images = {i: p for i, p in figures.index.images if p} if figures else {}

        log.info("Loading the judge and the answer model on %s", model_device)
        settings = load_judge_settings()
        judge = RelevanceJudge(
            hf_model(settings["model"], settings["revision"]), model_device
        )
        writer = AnswerWriter(hf_model(MODEL, REVISION), model_device)
        return cls(engine, judge, settings["keep_threshold"], writer, images)

    def search(self, query):
        """
        Return the retrieval package of a question.

        The web app asks for the results and the answer at the same time, so the last searches
        are saved and the second request does not search again.
        """
        with self._search_lock:
            if query in self._saved:
                return self._saved[query]
            package = self.engine.search(query)
            for source, result in package["modalities"].items():
                for error in result["errors"]:
                    log.warning("%s search: %s", source, error["error"])
            if package["status"] == "error":
                results = package["modalities"]
                if all(r["status"] == "unavailable" for r in results.values()):
                    raise SearchError(SEARCH_UNAVAILABLE.format(" and ".join(results)))
                raise SearchError(SEARCH_FAILED)
            if all(r["status"] != "error" for r in package["modalities"].values()):
                if len(self._saved) >= MAX_SAVED_SEARCHES:
                    del self._saved[next(iter(self._saved))]
                self._saved[query] = package
            return package

    def candidates(self, query):
        """Return everything the search found, for the list of results."""
        return [to_candidate(item) for item in interleave(self.search(query))]

    def answer_events(self, query):
        """
        Yield the kept evidence, then the answer.

        Source number n is the item the answer cites as [En].

        Yields
        ------
        dict
            {"type": "sources", "sources": [...]}, {"type": "delta", "text": ...}, then
            {"type": "done"} or {"type": "error", "message": ...}.
        """
        try:
            package = self.search(query)
            with self._model_lock:
                # Otherwise a full GPU would silently leave evidence out.
                selected = select_evidence(
                    package, self.judge, self.keep_threshold, stop_if_full=True
                )
            for error in selected["judge_errors"]:
                log.warning("Judging %s: %s", error["item_id"], error["error"])
            if selected["judge_errors"] and not (
                selected["evidence"] or selected["rejected"]
            ):
                # Otherwise the answer would say that nothing relevant was found.
                raise RuntimeError("The judge failed on every item")
            sources = [to_candidate(item) for item in selected["evidence"]]
            yield {"type": "sources", "sources": sources}
            with self._model_lock:
                answer = self.writer.answer(selected)
            yield {"type": "delta", "text": answer["answer"]}
        except SearchError as error:
            yield {"type": "error", "message": str(error)}
        except Exception:
            log.exception("Answering failed")
            yield {"type": "error", "message": ANSWER_FAILED}
        else:
            if answer["hit_token_limit"]:
                yield {"type": "error", "message": ANSWER_CUT_OFF}
            else:
                yield {"type": "done"}
