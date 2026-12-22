"""Helpers shared by the scrapers in this folder."""

import csv
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path
from typing import Callable, Collection, List, Optional, Tuple

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

# Retry settings for transient network errors
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 5.0

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Networking helpers
# ---------------------------------------------------------------------------


def fetch_soup(url: str, max_retries: int = MAX_RETRIES) -> Optional[BeautifulSoup]:
    """
    Download `url` and return a BeautifulSoup parse tree.

    Makes up to `max_retries` attempts on connection problems and on any HTTP
    error except 404.

    Returns
    -------
    BeautifulSoup or None
        The parse tree, or None if the page does not exist (404) or if
        every attempt fails.
    """
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            return BeautifulSoup(response.text, "html.parser")

        except requests.exceptions.HTTPError as exc:
            # "is not None" matters: a Response is falsy for any 4xx/5xx status.
            status = exc.response.status_code if exc.response is not None else "?"
            if status == 404:
                log.debug("404 – paper does not exist: %s", url)
                return None
            log.warning(
                "HTTP %s on attempt %d/%d for %s", status, attempt, max_retries, url
            )

        except requests.exceptions.RequestException as exc:
            log.warning(
                "Request error on attempt %d/%d for %s: %s",
                attempt,
                max_retries,
                url,
                exc,
            )

        if attempt < max_retries:
            time.sleep(RETRY_BACKOFF_SECONDS)

    log.error("All %d attempts failed for %s", max_retries, url)
    return None


def download_image(url: str, dest_path: Path) -> bool:
    """
    Download a binary resource (image) from `url` and save it to `dest_path`.

    Creates parent directories as needed.

    Returns
    -------
    bool
        True on success, False on failure.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        response = requests.get(url, timeout=30, stream=True)
        response.raise_for_status()
        with open(dest_path, "wb") as fh:
            for chunk in response.iter_content(chunk_size=8192):
                fh.write(chunk)
        return True
    except requests.exceptions.RequestException as exc:
        log.warning("Could not download image %s: %s", url, exc)
        return False


# ---------------------------------------------------------------------------
# Text, math, and footnote extraction
# ---------------------------------------------------------------------------


def extract_text_with_math(element) -> str:
    """
    Recursively extract text from a BeautifulSoup element.

    LaTeX math tags are rendered as inline ``$...$`` expressions rather than
    discarded.
    """
    if isinstance(element, NavigableString):
        return str(element)
    if element.name == "math":
        alt = element.get("alttext", "")
        return f"${alt}$" if alt else element.get_text()
    return "".join(extract_text_with_math(child) for child in element.children)


def _flatten_nested_table(table_tag: Tag) -> str:
    """
    Flatten a ``<table>`` that appears inside a cell into a single readable string.

    ar5iv occasionally uses a tiny nested table to render a multi-line header
    (e.g. "Alpha on" / "Sequence" stacked vertically).
    """
    parts = []
    for cell in table_tag.find_all(["td", "th"]):
        txt = " ".join(cell.get_text().split())
        if txt:
            parts.append(txt)
    return " ".join(parts)


def extract_text_and_footnotes(element) -> Tuple[str, List[dict]]:
    """
    Walk `element` recursively, collecting its text and footnotes.

    Returns
    -------
    clean_text : str
        Has math rendered as ``$...$`` and inline footnote spans replaced
        with lightweight ``[^N]`` markers.
    footnotes : List[dict]
        A list of ``{"marker": "N", "text": "..."}`` dicts pulled from any
        ``ltx_note ltx_role_footnote`` spans found inside `element` (these
        appear in both captions and cells in ar5iv HTML).
    """
    footnotes: List[dict] = []

    def _walk(el) -> str:
        if isinstance(el, NavigableString):
            return str(el)

        classes = el.get("class", []) if isinstance(el, Tag) else []

        if el.name == "math":
            alt = el.get("alttext", "")
            return f"${alt}$" if alt else el.get_text()

        if el.name == "table":
            return _flatten_nested_table(el)

        if "ltx_note" in classes and "ltx_role_footnote" in classes:
            mark_sup = el.find("sup", class_="ltx_note_mark")
            marker = mark_sup.get_text(strip=True) if mark_sup else "?"

            content_span = el.find("span", class_="ltx_note_content")
            note_text = ""
            if content_span is not None:
                inner = []
                for child in content_span.children:
                    if isinstance(child, NavigableString):
                        inner.append(str(child))
                        continue
                    child_classes = (
                        child.get("class", []) if isinstance(child, Tag) else []
                    )
                    if child.name == "sup" and "ltx_note_mark" in child_classes:
                        continue
                    if "ltx_tag_note" in child_classes:
                        continue
                    inner.append(_walk(child))
                note_text = " ".join("".join(inner).split())

            footnotes.append({"marker": marker, "text": note_text})
            return f"[^{marker}]"

        return "".join(_walk(child) for child in el.children)

    raw_text = _walk(element)
    clean_text = " ".join(raw_text.split())
    return clean_text, footnotes


def dedupe_footnotes(footnotes: List[dict]) -> List[dict]:
    """Remove duplicate footnotes (same marker + text), keeping their order."""
    return list({(fn["marker"], fn["text"]): fn for fn in footnotes}.values())


def split_subcaptions(caption: str) -> List[Tuple[str, str]]:
    """
    Split a compound figure caption into labeled sub-panel entries.

    Example input:  "Figure 1: (a) First panel. (b) Second panel."
    Example output: [("a", "First panel."), ("b", "Second panel.")]

    Returns
    -------
    List[Tuple[str, str]]
        One (letter, text) pair per sub-panel, or an empty list if no
        sub-panel labels are found.
    """
    pattern = re.compile(r"\(([a-z])\)\s*([^)]*?)(?=\s*\([a-z]\)|$)")
    matches = pattern.findall(caption)
    return [(letter, text.strip()) for letter, text in matches]


# ---------------------------------------------------------------------------
# Grid extraction (handles thead/tbody, rowspan, colspan, nested tables)
# ---------------------------------------------------------------------------


def _iter_top_level_rows(table_tag: Tag) -> List[Tag]:
    """
    Return this table's own ``<tr>`` elements in document order.

    Does not descend into any nested ``<table>`` that might live inside a cell.
    """
    rows: List[Tag] = []
    for child in table_tag.find_all(["thead", "tbody", "tfoot", "tr"], recursive=False):
        if child.name == "tr":
            rows.append(child)
        else:
            rows.extend(child.find_all("tr", recursive=False))
    return rows


def extract_table_grid(table_tag: Tag) -> Tuple[List[dict], int, int, List[dict]]:
    """
    Build the full cell grid for `table_tag`.

    Tracks occupied positions so each cell gets correct ``(row, col)``
    coordinates even when rowspan/colspan is used.

    Each cell dict contains ``row``, ``col``, ``text``, ``is_header``, and
    optionally ``rowspan`` / ``colspan`` when greater than 1. Only the
    origin (top-left) cell of a span is emitted — cells merged into it are
    not duplicated.

    Returns
    -------
    tuple
        ``(cells, n_rows, n_cols, footnotes)``.
    """
    cells: List[dict] = []
    footnotes: List[dict] = []
    occupied = set()  # (row, col)

    row_idx = 0
    for tr in _iter_top_level_rows(table_tag):
        col_idx = 0
        row_had_cells = False

        for cell_tag in tr.find_all(["th", "td"], recursive=False):
            row_had_cells = True
            while (row_idx, col_idx) in occupied:
                col_idx += 1

            colspan = int(cell_tag.get("colspan", 1) or 1)
            rowspan = int(cell_tag.get("rowspan", 1) or 1)

            text, cell_footnotes = extract_text_and_footnotes(cell_tag)
            footnotes.extend(cell_footnotes)

            cell: dict = {
                "row": row_idx,
                "col": col_idx,
                "text": text,
                "is_header": cell_tag.name == "th",
            }
            if colspan > 1:
                cell["colspan"] = colspan
            if rowspan > 1:
                cell["rowspan"] = rowspan
            cells.append(cell)

            occupied.update(
                product(
                    range(row_idx, row_idx + rowspan), range(col_idx, col_idx + colspan)
                )
            )

            col_idx += colspan

        if row_had_cells:
            row_idx += 1

    n_rows = row_idx
    n_cols = max((c for _, c in occupied), default=-1) + 1
    return cells, n_rows, n_cols, footnotes


# ---------------------------------------------------------------------------
# Title / abstract
# ---------------------------------------------------------------------------


# Matches non-title metadata that ar5iv sometimes appends to the title element:
# journal names, conference classifications (CCS:), footnotes (Thanks:, Note:),
# and paper notes (This is a preprint..., This material is based...).
_TITLE_NOISE = re.compile(
    r"\s*(?:Journal|Conference|CCS|Thanks|Note|Price|DOI|ISBN)\s*:"
    r"|This\s+(?:is\s+a\s+preprint|material\s+is\s+based|work\s+was\s+supported)",
    re.IGNORECASE,
)


def _clean_title(title: str) -> str:
    """Strip journal names, conference metadata, and footnotes from a raw title string."""
    match = _TITLE_NOISE.search(title)
    if match:
        title = title[: match.start()].strip()
    return title


def parse_title_abstract(soup: BeautifulSoup, clean: bool = True) -> tuple[str, str]:
    """
    Extract the paper title and abstract from a parsed arXiv HTML page.

    The raw title from ar5iv sometimes contains journal names, conference
    classification tags, or footnotes appended directly to the title text.
    ``_clean_title`` strips these before returning, unless `clean` is False.

    Returns
    -------
    tuple[str, str]
        ``(title, abstract)``. Either value is an empty string when the
        expected element cannot be found.
    """
    title_tag = soup.find("h1", class_="ltx_title_document")
    title = ""
    if title_tag:
        title = " ".join(extract_text_with_math(title_tag).split())
        if clean:
            title = _clean_title(title)

    abstract_div = soup.find("div", class_="ltx_abstract")
    abstract = ""
    if abstract_div:
        abstract_p = abstract_div.find("p", class_="ltx_p")
        if abstract_p:
            abstract = " ".join(extract_text_with_math(abstract_p).split())

    return title, abstract


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def tsv_writer(path: Path, fieldnames: list[str]) -> tuple:
    """
    Open `path` for appending in TSV mode and return ``(file_handle, writer)``.

    Creates parent directories as needed. Writes the header row only when the
    file does not yet exist (i.e. on the very first append).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    fh = open(path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
    if is_new:
        writer.writeheader()
    return fh, writer


def write_tables_jsonl(records: List[dict], path: Path) -> None:
    """
    Append `records` to a JSONL file at `path` (one JSON object per line).

    Creates parent directories as needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def caption_and_footnotes(tag: Tag) -> Tuple[str, List[dict]]:
    """
    Extract the top-level caption of a figure or table, or of one of their panels.

    Only looks at direct ``<figcaption class="ltx_caption">`` children to
    avoid picking up sub-panel captions.

    Returns
    -------
    tuple
        ``(caption_text, footnotes)``.
    """
    for child in tag.children:
        if (
            isinstance(child, Tag)
            and child.name == "figcaption"
            and "ltx_caption" in child.get("class", [])
        ):
            return extract_text_and_footnotes(child)
    return "", []


def parse_categories(paper_id: str) -> List[str]:
    """
    Extract arXiv subject categories via the official arXiv API.

    Categories are missing from the raw ar5iv HTML body. Only those with a "."
    are kept; figure_scraper.py and table_scraper.py have their own version,
    which also keeps the ones without.
    """
    categories: List[str] = []
    try:
        log.info("Fetching categories via arXiv API for ID: %s", paper_id)
        api_url = f"https://export.arxiv.org/api/query?id_list={paper_id}"
        api_resp = requests.get(api_url, timeout=10)

        if api_resp.status_code == 200:
            root = ET.fromstring(api_resp.content)
            categories = list(
                dict.fromkeys(
                    tag.get("term")
                    for tag in root.findall(".//{http://www.w3.org/2005/Atom}category")
                    if "." in tag.get("term", "")
                )
            )
    except Exception as exc:
        log.warning("arXiv API category lookup failed: %s", exc)

    return categories


# ---------------------------------------------------------------------------
# Month loop
# ---------------------------------------------------------------------------


def scrape_papers(
    process_paper: Callable[[str, str, str, Path], bool],
    year: str,
    month: str,
    output_dir: Path,
    max_papers: Optional[int],
    start_id: int,
    delay: float,
    already_scraped: Collection[str] = (),
) -> None:
    """
    Call `process_paper` for every paper ID of a month, starting at `start_id`.

    IDs in `already_scraped` are skipped. IDs with no paper are skipped too, not
    treated as the end of the month: it stops only at `max_papers` or after ID 99999.
    """
    processed = 0

    for numeric_id in range(start_id, 100_000):
        paper_id = f"{numeric_id:05d}"
        full_id = f"{year}{month}.{paper_id}"

        if full_id in already_scraped:
            log.debug("Skipping %s – already scraped.", full_id)
            continue

        found = process_paper(paper_id, year, month, output_dir)

        if not found:
            log.info("No paper at id %s – continuing to next.", paper_id)
            time.sleep(delay)
            continue

        processed += 1
        if max_papers is not None and processed >= max_papers:
            log.info("Reached max_papers limit (%d). Stopping.", max_papers)
            break

        time.sleep(delay)

    log.info("Done. Processed %d paper(s) for %s/%s.", processed, year, month)
