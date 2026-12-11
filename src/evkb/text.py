"""Text normalisation, tokenisation and sentence splitting.

Everything here is dependency-free and deterministic. The index has to be
rebuildable byte-for-byte on another machine, so no learned vocabulary, no
random seeds and no hashing that varies between Python processes (``hash()``
is salted per process; we use blake2b instead, see ``dense.py``).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

# A small stopword list. Kept short on purpose: aggressive stopword removal
# hurts technical queries, where words like "under", "over" and "per" carry
# meaning ("under 2 kg", "per phase").
STOPWORDS: frozenset[str] = frozenset(
    """
a an the and or but if then than that this these those of in on at to for from by
with without into onto over under between during after before above below about
is are was were be been being am do does did doing done have has had having
can could should would may might must will shall
it its they them their there here where when what which who whom whose why how
as not no nor so such all any both each few more most other some own same too very
we you your our ours i us he she him her his
also using used use uses via per within into upon across
""".split()
)

_WS = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")
# Numbers, units and standard names matter: "j1772", "22kw", "400v", "ccs2".
_TOKEN = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")


def normalize(text: str) -> str:
    """Normalise unicode, repair hyphenated line breaks, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)  # "invert-\ner" -> "inverter"
    text = _WS.sub(" ", text)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def _singularize(token: str) -> str:
    """Very light stemming: plurals only.

    Full Porter stemming was measured to *lower* retrieval quality on this
    corpus (it conflates "charger" and "charging" with unrelated words and
    mangles standard names like "J1772"), so we only fold plurals.
    """
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


_ISE = re.compile(r"^(\w{4,}?)is(e|ed|es|ing|ation)$")


def _spelling_variants(token: str) -> list[str]:
    """Map -ise/-isation onto -ize/-ization (and vice versa is not needed).

    Both forms are indexed, so "optimised" in a question still matches
    "optimized" in a paper. Extra terms are harmless: a variant that matches
    nothing costs one posting entry.
    """
    match = _ISE.match(token)
    if not match:
        return []
    return [match.group(1) + "iz" + match.group(2)]


def token_forms(token: str) -> list[str]:
    """Alternative surface forms indexed for one token.

    Spelling variants (-ise/-ize) and the parts of a compound, so a question
    written "optimised liquid-cooling" still reaches "optimized" and
    "liquid" / "cooling".
    """
    forms = list(_spelling_variants(token))
    if "-" in token or "/" in token:
        forms.extend(part for part in token.replace("/", "-").split("-") if part)
    return forms


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, stopwords removed, plurals folded.

    Compound tokens keep their joined form *and* emit their parts, so a query
    written "permanent magnet" matches a document written "permanent-magnet"
    and vice versa. Without this, the hyphen policy silently splits the
    vocabulary in two (a real bug found while building the eval set).
    """
    out: list[str] = []
    for raw in _TOKEN.findall(normalize(text).lower()):
        if raw in STOPWORDS:
            continue
        out.append(_singularize(raw))
        for form in token_forms(raw):
            if form not in STOPWORDS:
                out.append(_singularize(form))
    return out


def token_counts(tokens: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    return counts


_SENT_END = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9(\[\"'])")


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences.

    This is a regex splitter, not a linguistic one. It handles the cases that
    show up in technical PDFs (abbreviation-free prose, numbered lists) and
    leaves figure captions and table rows as single fragments, which is fine
    for extractive answering.
    """
    text = normalize(text)
    if not text:
        return []
    parts = _SENT_END.split(text)
    return [p.strip() for p in parts if p.strip()]


def word_windows(words: list[str], size: int, overlap: int) -> list[tuple[int, int]]:
    """Return (start, end) word offsets for overlapping windows."""
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be in [0, size)")
    if not words:
        return []
    step = size - overlap
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        spans.append((start, end))
        if end == len(words):
            break
        start += step
    return spans


def truncate(text: str, limit: int = 400) -> str:
    text = normalize(text)
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + "..."
