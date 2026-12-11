"""Turn source files into documents made of citable units.

Two source formats are supported, because the corpus has two:

* ``pdf``  - extracted page by page with pypdf. Every page is one unit, so a
  citation can say "p. 7".
* ``wiki`` - plain-text article bodies fetched from the Wikipedia API, split
  on section headings. Every section is one unit, so a citation can say
  "section: Charging standards".

Units are the granularity of citation. Chunks are the granularity of
retrieval, and every chunk remembers which unit it came from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .text import normalize


@dataclass
class Unit:
    label: str  # human-readable locator, e.g. "p. 7" or "section: Safety"
    text: str
    order: int


@dataclass
class Document:
    doc_id: str
    title: str
    kind: str  # "pdf" | "wiki"
    source_url: str
    license: str
    units: list[Unit] = field(default_factory=list)

    @property
    def n_words(self) -> int:
        return sum(len(u.text.split()) for u in self.units)


# Sections that add noise and no technical content in Wikipedia extracts.
_WIKI_DROP_SECTIONS = {
    "see also",
    "references",
    "external links",
    "notes",
    "further reading",
    "bibliography",
    "citations",
    "sources",
}

_WIKI_HEADING = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$", re.MULTILINE)
_PDF_REF_HEADING = re.compile(r"^\s*(references|bibliography|literature cited)\s*$", re.IGNORECASE)


def _drop_running_lines(pages: list[str]) -> list[str]:
    """Remove repeated headers/footers.

    A line is treated as a running header if it appears verbatim at the start
    or end of at least half the pages and is short. This removes page numbers
    and the paper title stamped on every page, both of which otherwise pollute
    the index with near-identical text.
    """
    if len(pages) < 4:
        return pages
    edge_counts: dict[str, int] = {}
    for page in pages:
        lines = [ln.strip() for ln in page.split("\n") if ln.strip()]
        if not lines:
            continue
        for candidate in {lines[0], lines[-1]}:
            if len(candidate) <= 90:
                edge_counts[candidate] = edge_counts.get(candidate, 0) + 1
    threshold = max(3, len(pages) // 2)
    running = {ln for ln, c in edge_counts.items() if c >= threshold}
    if not running:
        return pages
    cleaned = []
    for page in pages:
        kept = [ln for ln in page.split("\n") if ln.strip() not in running]
        cleaned.append("\n".join(kept))
    return cleaned


def _trim_references(pages: list[str]) -> list[str]:
    """Cut the reference list off a paper.

    Only triggers when a "References" heading sits in the last 40% of the
    document, so a paper that merely mentions the word early keeps its body.
    """
    if not pages:
        return pages
    start = int(len(pages) * 0.6)
    for i in range(len(pages) - 1, start - 1, -1):
        for line in pages[i].split("\n")[:6]:
            if _PDF_REF_HEADING.match(line):
                return pages[:i]
    return pages


def _trim_front_matter(pages: list[str]) -> list[str]:
    """Drop the title/author/affiliation block on page 1.

    Without this, a question like "what power level is the charger designed
    for" retrieves the paper title and author list, because the title contains
    the query's words and no real sentence does. Cutting page 1 at "Abstract"
    is a crude heuristic, and it is only applied when that word appears in the
    first 60% of page 1.
    """
    if not pages:
        return pages
    first = pages[0]
    match = re.search(r"\babstract\b", first, re.IGNORECASE)
    if match and match.start() < len(first) * 0.6:
        pages = list(pages)
        pages[0] = first[match.start() :]
    return pages


def extract_pdf(path: Path, *, drop_references: bool = True) -> list[Unit]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    raw_pages = []
    for page in reader.pages:
        try:
            raw_pages.append(page.extract_text() or "")
        except Exception:  # a single broken page must not kill ingestion
            raw_pages.append("")
    raw_pages = _trim_front_matter(raw_pages)
    raw_pages = _drop_running_lines(raw_pages)
    if drop_references:
        raw_pages = _trim_references(raw_pages)

    units: list[Unit] = []
    for i, text in enumerate(raw_pages):
        text = normalize(text)
        if len(text.split()) < 20:  # cover pages, blank pages, figure-only pages
            continue
        units.append(Unit(label=f"p. {i + 1}", text=text, order=i))
    return units


def extract_wiki_text(path: Path) -> list[Unit]:
    """Split a plain-text article body into section units."""
    text = normalize(path.read_text(encoding="utf-8"))
    if not text:
        return []
    units: list[Unit] = []
    matches = list(_WIKI_HEADING.finditer(text))
    lead = text[: matches[0].start()] if matches else text
    if lead.strip():
        units.append(Unit(label="section: Lead", text=normalize(lead), order=0))
    for idx, match in enumerate(matches):
        heading = match.group(2).strip()
        body_start = match.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        if heading.lower() in _WIKI_DROP_SECTIONS:
            continue
        body = normalize(text[body_start:body_end])
        if len(body.split()) < 15:
            continue
        units.append(Unit(label=f"section: {heading}", text=body, order=len(units)))
    return units


def extract_document(entry: dict, corpus_dir: Path) -> Document:
    path = corpus_dir / entry["file"]
    if not path.exists():
        raise FileNotFoundError(
            f"corpus file missing: {path}\nRun `python scripts/fetch_corpus.py` first."
        )
    if entry["kind"] == "pdf":
        units = extract_pdf(path)
    elif entry["kind"] == "wiki":
        units = extract_wiki_text(path)
    else:
        raise ValueError(f"unsupported document kind: {entry['kind']}")
    return Document(
        doc_id=entry["doc_id"],
        title=entry["title"],
        kind=entry["kind"],
        source_url=entry["source_url"],
        license=entry["license"],
        units=units,
    )
