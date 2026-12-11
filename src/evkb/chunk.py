"""Split documents into retrievable chunks that remember their citation.

Chunking is sentence-aware: a window never ends mid-sentence, so an extractive
answer can quote a chunk without stitching a broken sentence together.

Two properties matter more than the exact size:

1. Every chunk carries ``doc_id`` and ``unit_label`` (page or section), which
   is what makes an honest citation possible.
2. Windows overlap, so a fact that straddles a boundary is still whole in at
   least one chunk.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict
from typing import Iterable

from .extract import Document
from .text import split_sentences


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    kind: str
    source_url: str
    unit_label: str
    text: str
    n_words: int
    order: int

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def citation(self) -> str:
        """Short human-readable locator, e.g. 'arXiv 2609.00822 - p. 3'."""
        return f"{self.doc_title} - {self.unit_label}"


def _make_id(doc_id: str, unit_order: int, start: int) -> str:
    digest = hashlib.blake2b(f"{doc_id}|{unit_order}|{start}".encode(), digest_size=5).hexdigest()
    return f"{doc_id}::{digest}"


def _fit_sentences(sentences: list[str], target_words: int) -> list[str]:
    """Hard-split sentences that are longer than a whole window.

    Extracted PDF text sometimes has no sentence punctuation for a whole page
    (tables, figure captions, badly encoded columns). Such a fragment would
    otherwise produce one enormous chunk or stall the packer, so it is cut on
    word boundaries.
    """
    fitted: list[str] = []
    for sentence in sentences:
        words = sentence.split()
        if len(words) <= target_words:
            fitted.append(sentence)
            continue
        for start in range(0, len(words), target_words):
            fitted.append(" ".join(words[start : start + target_words]))
    return fitted


def chunk_document(
    doc: Document,
    *,
    target_words: int = 170,
    overlap_words: int = 45,
    min_words: int = 25,
) -> list[Chunk]:
    """Chunk one document unit by unit.

    Chunks never span two units: a page or a section boundary is also a
    citation boundary, and mixing them would make the cited page wrong.
    """
    if overlap_words >= target_words:
        raise ValueError("overlap_words must be smaller than target_words")

    chunks: list[Chunk] = []
    order = 0

    def emit(text: str, unit_label: str, unit_order: int, *, force: bool = False) -> None:
        nonlocal order
        n_words = len(text.split())
        if not force and n_words < min_words:
            return
        chunks.append(
            Chunk(
                chunk_id=_make_id(doc.doc_id, unit_order, order),
                doc_id=doc.doc_id,
                doc_title=doc.title,
                kind=doc.kind,
                source_url=doc.source_url,
                unit_label=unit_label,
                text=text,
                n_words=n_words,
                order=order,
            )
        )
        order += 1

    for unit in doc.units:
        sentences = _fit_sentences(split_sentences(unit.text), target_words)
        if not sentences:
            continue
        current: list[str] = []
        current_words = 0
        idx = 0
        while idx < len(sentences):
            sentence = sentences[idx]
            s_words = len(sentence.split())
            if current and current_words + s_words > target_words:
                emit(" ".join(current), unit.label, unit.order)
                # Carry the previous sentence forward only if it still fits
                # beside the incoming one. This guarantees forward progress:
                # ``current`` always shrinks before the same sentence is retried.
                carried = [current[-1]] if current_words and len(current[-1].split()) + s_words <= target_words else []
                current = carried
                current_words = sum(len(s.split()) for s in carried)
                continue
            current.append(sentence)
            current_words += s_words
            idx += 1
        if current:
            emit(" ".join(current), unit.label, unit.order, force=True)
    return chunks


def chunk_documents(docs: Iterable[Document], **kwargs) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, **kwargs))
    return chunks
