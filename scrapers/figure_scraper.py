"""
figure_scraper.py
=================
Scientific Discovery
Author: Adah Holt (AI-IR Lab, University of Southern Maine, 2026)

Scrapes arXiv HTML pages (via ar5iv) for paper metadata, figures, captions,
and in-text figure references, then writes everything to a structured
file hierarchy.

Output layout
-------------
<output_dir>/
├── figures/
│   └── <year>/
│       └── <month>/
│           └── <paper_id>/
│               ├── 1.png          simple figure
│               ├── 2a.png         panel "a" of figure 2
│               └── ...
├── captions/
│   └── <year>_<month>.tsv        columns: paper_id, figure_id, sub_id, html_id, caption, sub_caption
├── references/
│   └── ref_<year>_<month>.tsv    columns: paper_id, figure_id, reference_text
└── figure_metadata_<year>_<month>.tsv   columns: url, paper_id, title, abstract, categories

Usage
-----
    python figure_scraper.py <year> <month> [--max-papers N] [--start-id N]

Example
-------
    python figure_scraper.py 24 10   # scrapes all of October 2024
"""

from __future__ import annotations

import csv
import logging
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from common import (
    download_image,
    extract_text_with_math,
    fetch_soup,
    parse_title_abstract,
    split_subcaptions,
    tsv_writer,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ARXIV_HTML_BASE = "https://ar5iv.labs.arxiv.org/html/"

# Delay between papers to avoid overloading the server
REQUEST_DELAY_SECONDS = 1.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def _outer_caption(fig_tag: BeautifulSoup) -> str:
    """
    Extract the top-level caption text from a figure element.

    Looks only at direct figcaption children with class ``ltx_caption``
    to avoid picking up sub-panel captions.
    """
    for tag in fig_tag.children:
        if tag.name == "figcaption" and "ltx_caption" in tag.get("class", []):
            raw = extract_text_with_math(tag)
            return " ".join(raw.split())
    return ""


def is_equation_figure(fig_tag) -> bool:
    """
    Return True if this ``ltx_figure`` element represents a math equation
    rather than an actual figure.

    arXiv HTML uses the same ``ltx_figure`` class for both equations and
    figures, so we filter equations out by checking for equation-specific
    class names, the absence of any ``<img>`` tag, or a caption that begins
    with the word "Equation".
    """
    if fig_tag.find(class_=re.compile(r"ltx_eqn|ltx_equation|ltx_Math")):
        return True
    if not fig_tag.find("img"):
        return True
    caption = _outer_caption(fig_tag)
    if re.match(r"^\s*equation\b", caption, re.IGNORECASE):
        return True
    return False


def parse_figures(soup: BeautifulSoup, paper_url: str) -> list[dict]:
    """
    Extract all figures from a parsed arXiv HTML page.

    Handles both simple figures and multi-panel figures (subfigures labeled
    (a), (b), etc.). Equation figures are skipped.

    Returns a list of dicts with keys:
        figure_id   – integer figure number
        sub_id      – sub-panel letter ("a", "b", …) or None
        html_id     – id attribute of the panel or figure element
        source      – absolute URL of the figure image, or None
        caption     – outer (top-level) caption text
        sub_caption – individual panel caption text, or None
    """
    rows: list[dict] = []
    sequential_idx = 0

    top_level_figures = [
        fig
        for fig in soup.find_all("figure", class_="ltx_figure")
        if "ltx_figure_panel" not in fig.get("class", [])
    ]

    for fig in top_level_figures:
        if is_equation_figure(fig):
            continue

        sequential_idx += 1
        outer_caption = _outer_caption(fig)
        wrapper_html_id = fig.get("id", "")

        num_match = re.search(r"\bFigure\s+(\d+)", outer_caption, re.IGNORECASE)
        fig_id = int(num_match.group(1)) if num_match else sequential_idx

        panels = fig.find_all("figure", class_="ltx_figure_panel")

        if panels:
            panel_captions = [_outer_caption(panel) for panel in panels]

            if all(c == "" for c in panel_captions):
                # No individual panel captions — try splitting the outer caption
                sub_parts = split_subcaptions(outer_caption)
                if sub_parts:
                    sub_parts = (sub_parts + [("", "")] * len(panels))[: len(panels)]
                    panel_captions = [text for _, text in sub_parts]
                    panel_sub_ids = [
                        letter or chr(ord("a") + i)
                        for i, (letter, _) in enumerate(sub_parts)
                    ]
                else:
                    panel_sub_ids = [chr(ord("a") + i) for i in range(len(panels))]
                    panel_captions = ["" for _ in panels]
            else:
                panel_sub_ids = []
                for sub in panel_captions:
                    sub_match = re.search(r"\(([a-z])\)", sub, re.IGNORECASE)
                    panel_sub_ids.append(
                        sub_match.group(1).lower() if sub_match else None
                    )

            for idx, panel in enumerate(panels):
                img_tag = panel.find("img")
                img_src = (
                    urljoin(paper_url, img_tag["src"])
                    if img_tag and img_tag.get("src")
                    else None
                )
                rows.append(
                    {
                        "figure_id": fig_id,
                        "sub_id": panel_sub_ids[idx]
                        if idx < len(panel_sub_ids)
                        else None,
                        "html_id": panel.get("id", wrapper_html_id),
                        "source": img_src,
                        "caption": outer_caption,
                        "sub_caption": panel_captions[idx]
                        if idx < len(panel_captions)
                        else "",
                    }
                )
        else:
            img_tag = fig.find("img")
            img_src = (
                urljoin(paper_url, img_tag["src"])
                if img_tag and img_tag.get("src")
                else None
            )
            rows.append(
                {
                    "figure_id": fig_id,
                    "sub_id": None,
                    "html_id": wrapper_html_id,
                    "source": img_src,
                    "caption": outer_caption,
                    "sub_caption": None,
                }
            )

    return rows


def parse_figure_references(soup: BeautifulSoup) -> dict[str, list[str]]:
    """
    Find every paragraph in the paper body that mentions a figure by number,
    and return them grouped by figure label.

    Returns a dict mapping ``"Figure N"`` to a list of paragraph strings that
    contain a reference to that figure.
    """
    figure_numbers: list[str] = []
    references: dict[str, list[str]] = {}

    top_level_figures = [
        fig
        for fig in soup.find_all("figure", class_="ltx_figure")
        if "ltx_figure_panel" not in fig.get("class", [])
    ]
    for seq_idx, fig in enumerate(top_level_figures, start=1):
        caption = _outer_caption(fig)
        match = re.search(r"\bFigure\s+(\d+)", caption, re.IGNORECASE)
        fig_num = match.group(1) if match else str(seq_idx)
        figure_numbers.append(fig_num)
        references[f"Figure {fig_num}"] = []

    if not figure_numbers:
        return references

    # Extract each paragraph once, not once per item: this is the slow part.
    body_texts = [
        " ".join(extract_text_with_math(para).split())
        for para in soup.find_all("p", class_="ltx_p")
        if para.find_parent("figure") is None
    ]
    body_texts = list(dict.fromkeys(body_texts))
    for fig_num in figure_numbers:
        key = f"Figure {fig_num}"
        pattern = re.compile(
            rf"\bfig(?:ure)?\.?\s*{re.escape(fig_num)}(?:[a-z]|\([a-z]\)|-[a-z])?\b",
            re.IGNORECASE,
        )
        references[key] = [text for text in body_texts if pattern.search(text)]

    return references


# Delay between arXiv API calls to avoid rate-limiting.
# The arXiv API recommends >= 3 seconds between requests.
ARXIV_API_DELAY_SECONDS = 3.0

# The scheme URL that identifies arXiv subject categories in the Atom XML.
_ARXIV_CATEGORY_SCHEME = "http://arxiv.org/schemas/atom"


def parse_categories(soup: BeautifulSoup, paper_id: str) -> list[str]:
    """
    Fetch arXiv subject categories for *paper_id* via the official arXiv API.

    Categories are not embedded in the ar5iv HTML body, so we query
    ``export.arxiv.org/api/query`` and parse the Atom XML response.

    Filter: only <category> tags whose scheme matches the arXiv subject
    category scheme are kept. This correctly includes categories without
    a "." (e.g. quant-ph, gr-qc, hep-ph) that a dot-based filter would miss.

    A 3-second sleep is always performed after the API call to respect the
    arXiv rate-limit guidelines.

    Returns a list of category strings (e.g. ``["cs.HC", "cs.AI"]``), or an
    empty list if the API call fails.
    """
    categories = []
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
                    if tag.get("term") and tag.get("scheme") == _ARXIV_CATEGORY_SCHEME
                )
            )
        else:
            log.warning(
                "arXiv API returned HTTP %d for %s — categories will be empty.",
                api_resp.status_code,
                paper_id,
            )
    except Exception as exc:
        log.warning("arXiv API category lookup failed for %s: %s", paper_id, exc)
    finally:
        time.sleep(ARXIV_API_DELAY_SECONDS)
    return categories


# ---------------------------------------------------------------------------
# Per-paper processing
# ---------------------------------------------------------------------------


def process_paper(
    paper_id: str,
    year: str,
    month: str,
    output_dir: Path,
) -> bool:
    """
    Scrape a single arXiv paper and persist all extracted data.

    Parameters
    ----------
    paper_id:
        Zero-padded five-digit sequence number, e.g. ``"12325"``.
        Combined with *year* and *month* it forms the full ID ``YYMM.NNNNN``
        (e.g. ``"2410.12325"``).
    year:
        Two-digit year string, e.g. ``"24"``.
    month:
        Two-digit month string, e.g. ``"10"``.
    output_dir:
        Root directory for all output files.

    Returns
    -------
    bool
        True if a page was found, even if it was skipped for having no
        parseable content. False if it is missing or could not be downloaded.
    """
    full_id = f"{year}{month}.{paper_id}"
    paper_url = ARXIV_HTML_BASE + full_id
    log.info("Processing %s …", paper_url)

    soup = fetch_soup(paper_url)
    if soup is None:
        return False

    title, abstract = parse_title_abstract(soup)
    figures = parse_figures(soup, paper_url)
    fig_references = parse_figure_references(soup)
    categories = parse_categories(soup, full_id)

    # Skip papers where ar5iv returned a page but has no parseable content.
    # This avoids writing empty rows to the metadata/captions/references TSVs.
    if not title and not abstract and not figures:
        log.info("  ✗ %s – page found but no parseable content, skipping.", full_id)
        return True

    # Save figure images
    fig_dir = output_dir / "figures" / year / month / full_id
    fig_dir.mkdir(parents=True, exist_ok=True)
    for row in figures:
        if not row["source"]:
            continue
        stem = str(row["figure_id"]) + (row["sub_id"] or "")
        download_image(row["source"], fig_dir / f"{stem}.png")

    # Append captions
    cap_fh, cap_writer = tsv_writer(
        output_dir / "captions" / f"{year}_{month}.tsv",
        fieldnames=[
            "paper_id",
            "figure_id",
            "sub_id",
            "html_id",
            "caption",
            "sub_caption",
        ],
    )
    try:
        for row in figures:
            cap_writer.writerow(
                {
                    "paper_id": full_id,
                    "figure_id": row["figure_id"],
                    "sub_id": row["sub_id"] or "",
                    "html_id": row.get("html_id", ""),
                    "caption": row["caption"],
                    "sub_caption": row["sub_caption"] or "",
                }
            )
    finally:
        cap_fh.close()

    # Append in-text figure references
    ref_fh, ref_writer = tsv_writer(
        output_dir / "references" / f"ref_{year}_{month}.tsv",
        fieldnames=["paper_id", "figure_id", "reference_text"],
    )
    try:
        for label, paragraphs in fig_references.items():
            id_match = re.search(r"\d+", label)
            fig_id = int(id_match.group()) if id_match else label
            for para_text in paragraphs:
                ref_writer.writerow(
                    {
                        "paper_id": full_id,
                        "figure_id": fig_id,
                        "reference_text": para_text,
                    }
                )
    finally:
        ref_fh.close()

    # Append paper metadata
    meta_fh, meta_writer = tsv_writer(
        output_dir / f"figure_metadata_{year}_{month}.tsv",
        fieldnames=["url", "paper_id", "title", "abstract", "categories"],
    )
    try:
        meta_writer.writerow(
            {
                "url": paper_url,
                "paper_id": full_id,
                "title": title,
                "abstract": abstract,
                "categories": "; ".join(categories),
            }
        )
    finally:
        meta_fh.close()

    log.info(
        "  ✓ %s – %d figure row(s), %d category/ies",
        full_id,
        len(figures),
        len(categories),
    )
    return True


# ---------------------------------------------------------------------------
# Batch scraping
# ---------------------------------------------------------------------------


def _load_scraped_ids(captions_path: Path) -> set[str]:
    """
    Return the set of paper_ids already written to *captions_path*.

    Captions are written before references and metadata, so a paper whose
    scrape was interrupted after its captions were saved counts as done and
    its missing references or metadata are not filled in on resume. Papers
    without figures have no caption rows, so they are scraped again.

    Returns an empty set when the file does not yet exist.
    """
    if not captions_path.exists():
        return set()

    scraped: set[str] = set()
    try:
        with captions_path.open(encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                pid = (row.get("paper_id") or "").strip()
                if pid:
                    scraped.add(pid)
    except Exception as exc:
        log.warning("Could not read existing captions at %s: %s", captions_path, exc)

    if scraped:
        log.info(
            "Resuming: found %d already-scraped paper(s) in captions — will skip them.",
            len(scraped),
        )
    return scraped


def scrape_month(
    year: str,
    month: str,
    output_dir: Path,
    max_papers: Optional[int] = None,
    start_id: int = 1,
) -> None:
    """
    Scrape all papers for a given *year* / *month* in sequence.

    Iterates over paper IDs starting from *start_id*. IDs with no paper are
    skipped, not treated as the end of the month: scraping stops only when
    *max_papers* papers have been processed or ID 99999 is reached.

    Already-scraped papers are detected automatically by reading the existing
    captions TSV; any paper whose ID already appears there is skipped without
    making a network request, even if its references or metadata were never
    written (see ``_load_scraped_ids``).

    Parameters
    ----------
    year:
        Two-digit year, e.g. ``"24"``.
    month:
        Two-digit month, e.g. ``"10"``.
    output_dir:
        Root directory for all output files.
    max_papers:
        Stop after this many papers with a page. Pass None to scrape all.
    start_id:
        Numeric ID to start from (default 1). Useful for resuming an
        interrupted run.
    """
    log.info(
        "=== Scraping %s/%s (starting at %s.%05d) ===",
        year,
        month,
        year + month,
        start_id,
    )

    captions_path = output_dir / "captions" / f"{year}_{month}.tsv"
    already_scraped = _load_scraped_ids(captions_path)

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
            time.sleep(REQUEST_DELAY_SECONDS)
            continue

        processed += 1
        if max_papers is not None and processed >= max_papers:
            log.info("Reached max_papers limit (%d). Stopping.", max_papers)
            break

        time.sleep(REQUEST_DELAY_SECONDS)

    log.info("Done. Processed %d paper(s) for %s/%s.", processed, year, month)


def scrape_range(
    years: list[str],
    months: list[str],
    output_dir: Path,
    max_papers_per_month: Optional[int] = None,
) -> None:
    """
    Scrape every (year, month) combination in *years* × *months*.

    Parameters
    ----------
    years:
        List of two-digit year strings, e.g. ``["24", "25"]``.
    months:
        List of two-digit month strings, e.g. ``["01", "02", ..., "12"]``.
    output_dir:
        Root directory for all output files.
    max_papers_per_month:
        Cap on papers scraped per month. Useful for testing.
    """
    for year in years:
        for month in months:
            scrape_month(year, month, output_dir, max_papers=max_papers_per_month)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Scrape arXiv figures and metadata for a given month.",
        epilog="Example: python figure_scraper.py 24 10",
    )
    parser.add_argument("year", help="Two-digit year  (e.g. 24 for 2024)")
    parser.add_argument("month", help="Two-digit month (e.g. 10 for October)")
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="Stop after this many papers (useful for testing).",
    )
    parser.add_argument(
        "--start-id",
        type=int,
        default=1,
        help="Paper sequence number to start from (default 1).",
    )
    args = parser.parse_args()

    OUTPUT_ROOT = Path("arxiv_data")
    scrape_month(
        args.year,
        args.month,
        OUTPUT_ROOT,
        max_papers=args.max_papers,
        start_id=args.start_id,
    )
