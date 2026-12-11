"""Pluggable answer generators.

The retrieval, citation and guardrail path is fully functional with the
default ``ExtractiveGenerator`` and no API key. A hosted model is optional and
sits behind the same interface:

    EVKB_LLM_BASE_URL=https://api.openai.com/v1 \
    EVKB_LLM_API_KEY=sk-... \
    EVKB_LLM_MODEL=gpt-4o-mini \
    evkb ask "..." --generator llm

Any generator's output is post-validated by ``answer.build_answer``: citations
must point at passages that were actually retrieved, and numbers must appear in
those passages. A generator cannot widen its own authority.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol, Sequence

from .text import split_sentences, tokenize


@dataclass
class Passage:
    """One retrieved passage, as handed to a generator."""

    id: int
    doc_title: str
    unit_label: str
    text: str


class AnswerGenerator(Protocol):
    name: str

    def generate(self, question: str, passages: Sequence[Passage]) -> str:
        """Return answer text. Citations are written as [1], [2], ..."""


class ExtractiveGenerator:
    """Default generator: quote the best sentences, cite them, invent nothing.

    Sentence scoring uses IDF-weighted overlap with the query, damped by
    sentence length so a long paragraph cannot win by sheer volume.
    """

    name = "extractive"

    def __init__(self, idf_lookup=None, max_sentences: int = 3, max_words: int = 110) -> None:
        self.idf_lookup = idf_lookup or (lambda term: 1.0)
        self.max_sentences = max_sentences
        self.max_words = max_words

    def _score_sentence(self, sentence: str, query_terms: set[str]) -> float:
        tokens = tokenize(sentence)
        if not tokens:
            return 0.0
        present = {t for t in tokens if t in query_terms}
        if not present:
            return 0.0
        mass = sum(self.idf_lookup(t) for t in present)
        length_penalty = 1.0 + 0.35 * abs(len(tokens) - 22) / 22.0
        return mass / length_penalty

    def generate(self, question: str, passages: Sequence[Passage]) -> str:
        query_terms = set(tokenize(question))
        if not query_terms or not passages:
            return ""
        candidates: list[tuple[float, int, str]] = []
        for passage in passages:
            # Passage ids are retrieval ranks (1 = best). Sentences from a better
            # passage win ties, which keeps the answer anchored to the strongest
            # evidence instead of drifting to a lower-ranked chunk that happens to
            # repeat a query word.
            rank_bonus = 1.0 + 0.20 / max(passage.id, 1)
            for position, sentence in enumerate(split_sentences(passage.text)):
                score = self._score_sentence(sentence, query_terms)
                if score <= 0:
                    continue
                score *= rank_bonus
                # Earlier sentences in a passage are usually the topic sentence.
                score *= 1.0 - 0.02 * min(position, 10)
                candidates.append((score, passage.id, sentence))
        if not candidates:
            return ""
        candidates.sort(key=lambda item: (-item[0], item[1]))
        chosen: list[tuple[int, str]] = []
        used: set[str] = set()
        words = 0
        for _, pid, sentence in candidates:
            key = sentence.lower()[:80]
            if key in used:
                continue
            if words + len(sentence.split()) > self.max_words:
                continue
            used.add(key)
            chosen.append((pid, sentence))
            words += len(sentence.split())
            if len(chosen) >= self.max_sentences:
                break
        # Keep citation numbering stable with the order passages were given.
        chosen.sort(key=lambda item: item[0])
        return " ".join(f"{sentence.rstrip()} [{pid}]" for pid, sentence in chosen)


class OpenAICompatGenerator:
    """Optional hosted model behind an OpenAI-compatible chat endpoint.

    Uses only the standard library (urllib) so the repo gains no dependency.
    Not exercised in CI - there is no API key there - and the README says so.
    """

    name = "llm"

    SYSTEM_PROMPT = (
        "You answer questions about EV charging hardware using only the numbered passages supplied. "
        "Cite the passage you used after every claim, like [1]. "
        "If the passages do not contain the answer, reply exactly: NOT_IN_CORPUS. "
        "Never state a number that does not appear in a cited passage. Do not use outside knowledge."
    )

    def __init__(self, base_url: str, api_key: str, model: str, timeout: int = 45) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> "OpenAICompatGenerator | None":
        base_url = os.environ.get("EVKB_LLM_BASE_URL")
        api_key = os.environ.get("EVKB_LLM_API_KEY")
        model = os.environ.get("EVKB_LLM_MODEL")
        if not (base_url and api_key and model):
            return None
        return cls(base_url, api_key, model)

    def generate(self, question: str, passages: Sequence[Passage]) -> str:
        context = "\n\n".join(
            f"[{p.id}] ({p.doc_title} - {p.unit_label})\n{p.text}" for p in passages
        )
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"},
            ],
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # surface the status, not a stack trace
            raise RuntimeError(f"LLM endpoint returned HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM endpoint unreachable: {exc.reason}") from exc
        try:
            return payload["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("LLM endpoint returned an unexpected payload") from exc


_CITATION = re.compile(r"\[(\d+)\]")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


def extract_citations(text: str) -> list[int]:
    return [int(m) for m in _CITATION.findall(text)]


def strip_citations(text: str) -> str:
    return _CITATION.sub("", text)


def unsupported_numbers(answer_text: str, passages: Sequence[Passage]) -> list[str]:
    """Numbers in the answer that do not appear in any cited passage.

    This is the check that stops a generator from inventing a spec value such
    as "350 kW" that no document states.
    """
    cited = set(extract_citations(answer_text))
    haystack = " ".join(p.text for p in passages if p.id in cited) or " ".join(p.text for p in passages)
    haystack_numbers = set(_NUMBER.findall(haystack))
    missing = []
    for number in _NUMBER.findall(strip_citations(answer_text)):
        if number in haystack_numbers:
            continue
        # Accept a match on the numeric value ignoring trailing zeros (22.0 vs 22)
        normalised = number.rstrip("0").rstrip(".")
        if normalised and normalised in haystack_numbers:
            continue
        missing.append(number)
    return missing


def build_generator(kind: str, idf_lookup=None) -> AnswerGenerator:
    if kind == "extractive":
        return ExtractiveGenerator(idf_lookup=idf_lookup)
    if kind == "llm":
        generator = OpenAICompatGenerator.from_env()
        if generator is None:
            raise RuntimeError(
                "generator 'llm' needs EVKB_LLM_BASE_URL, EVKB_LLM_API_KEY and EVKB_LLM_MODEL. "
                "The default extractive generator needs no key."
            )
        return generator
    raise ValueError(f"unknown generator: {kind}")
