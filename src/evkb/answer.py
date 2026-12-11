"""Answer assembly with citation validation.

Every answer is built from retrieved passages only. The generator (extractive
by default, a hosted model optionally) proposes text; this module decides what
is allowed to reach the user:

* citations are resolved against the passages that were actually retrieved,
  so a citation can never point at a document that was not searched;
* numbers in the answer must appear in a cited passage, so a spec value cannot
  be invented;
* if the answer text does not cover the question's terms, the answer is
  downgraded to a refusal rather than shown as if it were supported.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Sequence

from .llm import (
    AnswerGenerator,
    ExtractiveGenerator,
    Passage,
    extract_citations,
    strip_citations,
    unsupported_numbers,
)
from .retrieve import GuardrailConfig, HybridRetriever, RetrievalResult
from .scope import ScopeChecker, ScopeConfig
from .text import tokenize

STATUS_ANSWERED = "answered"
STATUS_NOT_COVERED = "refused_not_covered"
STATUS_LOW_CONFIDENCE = "refused_low_confidence"
STATUS_WEAK_SUPPORT = "refused_weak_support"

REFUSAL_TEXT = {
    STATUS_NOT_COVERED: (
        "The corpus does not cover this question. None of the indexed documents "
        "share enough terminology with it to support an answer."
    ),
    STATUS_LOW_CONFIDENCE: (
        "Not confident enough to answer. The retrieved passages are a weak match, "
        "so an answer would be a guess rather than a quote from the documents."
    ),
    STATUS_WEAK_SUPPORT: (
        "Passages were retrieved, but none of them supports a direct answer to this "
        "question. Treating the corpus as silent on it."
    ),
}


@dataclass
class Citation:
    id: int
    chunk_id: str
    doc_id: str
    doc_title: str
    unit_label: str
    source_url: str
    text: str
    fused_score: float

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "unit_label": self.unit_label,
            "source_url": self.source_url,
            "text": self.text,
            "fused_score": round(self.fused_score, 4),
        }


@dataclass
class Answer:
    question: str
    status: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    confidence: float = 0.0
    signals: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    generator: str = "extractive"
    latency_ms: float = 0.0
    passages: list[dict] = field(default_factory=list)

    @property
    def answered(self) -> bool:
        return self.status == STATUS_ANSWERED

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "status": self.status,
            "answer": self.text,
            "confidence": round(self.confidence, 4),
            "signals": self.signals,
            "citations": [c.to_dict() for c in self.citations],
            "notes": self.notes,
            "generator": self.generator,
            "latency_ms": round(self.latency_ms, 2),
            "retrieved": self.passages,
        }

    def render(self) -> str:
        """Plain-text rendering for the CLI."""
        lines = [f"Q: {self.question}", ""]
        if self.answered:
            lines.append(self.text)
            lines.append("")
            lines.append("Sources")
            for citation in self.citations:
                lines.append(
                    f"  [{citation.id}] {citation.doc_title} - {citation.unit_label}  ({citation.source_url})"
                )
        else:
            lines.append(f"Refused ({self.status}): {self.text}")
        lines.append("")
        signals = ", ".join(f"{k}={v}" for k, v in self.signals.items() if k != "confidence")
        lines.append(f"confidence={self.confidence:.2f}  ({signals})")
        if self.notes:
            lines.append("notes: " + "; ".join(self.notes))
        return "\n".join(lines)


class AnswerEngine:
    def __init__(
        self,
        retriever: HybridRetriever,
        generator: AnswerGenerator | None = None,
        guardrails: GuardrailConfig | None = None,
        *,
        k: int = 5,
        n_passages: int = 4,
        scope: ScopeChecker | None = None,
    ) -> None:
        self.retriever = retriever
        self.guardrails = guardrails or retriever.guardrails
        self.generator = generator or ExtractiveGenerator(idf_lookup=retriever.sparse.term_idf)
        self.k = k
        self.n_passages = n_passages
        self.scope = scope or ScopeChecker(retriever.sparse, ScopeConfig())

    # --------------------------------------------------------------- helpers
    def _passages(self, result: RetrievalResult) -> list[Passage]:
        return [
            Passage(id=hit.rank, doc_title=hit.chunk.doc_title, unit_label=hit.chunk.unit_label, text=hit.chunk.text)
            for hit in result.hits[: self.n_passages]
        ]

    def _answer_term_coverage(self, text: str, question: str) -> float:
        """IDF mass of the question's terms that the answer text covers."""
        question_terms = list(dict.fromkeys(tokenize(question)))
        if not question_terms:
            return 0.0
        answer_terms = set(tokenize(text))
        total = 0.0
        present = 0.0
        for term in question_terms:
            idf = self.retriever.sparse.term_idf(term) or 1.0
            total += idf
            if term in answer_terms:
                present += idf
        return present / total if total else 0.0

    # ----------------------------------------------------------------- main
    def answer(self, question: str, *, k: int | None = None) -> Answer:
        started = time.perf_counter()
        result = self.retriever.retrieve(question, k or self.k)
        passages = self._passages(result)
        base = dict(
            question=question,
            confidence=result.confidence,
            signals=result.signals,
            generator=getattr(self.generator, "name", "unknown"),
            passages=[h.chunk.to_dict() | {"fused_score": round(h.fused_score, 4)} for h in result.hits],
        )

        scope_pre = self.scope.check_vocabulary(question)
        if scope_pre.out_of_scope:
            return Answer(
                status=STATUS_NOT_COVERED,
                text=REFUSAL_TEXT[STATUS_NOT_COVERED],
                notes=[f"scope:{scope_pre.reason}", f"oov_idf_fraction:{scope_pre.details['oov_idf_fraction']}"],
                latency_ms=(time.perf_counter() - started) * 1000,
                **base,
            )

        refuse, reason = self.retriever.should_refuse(result)
        if refuse:
            status = STATUS_NOT_COVERED if reason == "not_covered" else STATUS_LOW_CONFIDENCE
            return Answer(
                status=status,
                text=REFUSAL_TEXT[status],
                notes=[f"guardrail:{reason}"],
                latency_ms=(time.perf_counter() - started) * 1000,
                **base,
            )

        text = self.generator.generate(question, passages).strip()
        notes: list[str] = []
        if not text or "NOT_IN_CORPUS" in text.upper():
            return Answer(
                status=STATUS_NOT_COVERED,
                text=REFUSAL_TEXT[STATUS_NOT_COVERED],
                notes=["generator:not_in_corpus"],
                latency_ms=(time.perf_counter() - started) * 1000,
                **base,
            )

        valid_ids = {p.id for p in passages}
        cited = [cid for cid in extract_citations(text) if cid in valid_ids]
        dropped = [cid for cid in extract_citations(text) if cid not in valid_ids]
        if dropped:
            notes.append("dropped_invalid_citations:" + ",".join(str(d) for d in dropped))
        if not cited:
            return Answer(
                status=STATUS_NOT_COVERED,
                text=REFUSAL_TEXT[STATUS_NOT_COVERED],
                notes=notes + ["no_valid_citation"],
                latency_ms=(time.perf_counter() - started) * 1000,
                **base,
            )

        invented = unsupported_numbers(text, passages)
        if invented:
            notes.append("unsupported_numbers:" + ",".join(invented))
            if self.generator.name != "extractive":
                # A hosted model stated a number the passages do not contain:
                # discard its text and answer extractively instead.
                notes.append("llm_output_discarded")
                fallback = ExtractiveGenerator(idf_lookup=self.retriever.sparse.term_idf)
                text = fallback.generate(question, passages).strip()
                base["generator"] = "extractive(fallback)"
                if not text:
                    return Answer(
                        status=STATUS_WEAK_SUPPORT,
                        text=REFUSAL_TEXT[STATUS_WEAK_SUPPORT],
                        notes=notes,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        **base,
                    )
                cited = [cid for cid in extract_citations(text) if cid in valid_ids]

        support = self._answer_term_coverage(strip_citations(text), question)
        if support < self.guardrails.min_answer_terms:
            notes.append(f"answer_term_coverage:{support:.2f}")
            return Answer(
                status=STATUS_WEAK_SUPPORT,
                text=REFUSAL_TEXT[STATUS_WEAK_SUPPORT],
                notes=notes,
                latency_ms=(time.perf_counter() - started) * 1000,
                **base,
            )

        scope_answer = self.scope.check_answer_type(question, strip_citations(text))
        if scope_answer.out_of_scope:
            return Answer(
                status=STATUS_NOT_COVERED,
                text=REFUSAL_TEXT[STATUS_NOT_COVERED],
                notes=notes + [f"scope:{scope_answer.reason}"],
                latency_ms=(time.perf_counter() - started) * 1000,
                **base,
            )

        by_id = {p.id: hit for p, hit in zip(passages, result.hits)}
        citations: list[Citation] = []
        for cid in dict.fromkeys(cited):
            hit = by_id[cid]
            citations.append(
                Citation(
                    id=cid,
                    chunk_id=hit.chunk.chunk_id,
                    doc_id=hit.chunk.doc_id,
                    doc_title=hit.chunk.doc_title,
                    unit_label=hit.chunk.unit_label,
                    source_url=hit.chunk.source_url,
                    text=hit.chunk.text,
                    fused_score=hit.fused_score,
                )
            )

        return Answer(
            status=STATUS_ANSWERED,
            text=text,
            citations=citations,
            notes=notes,
            latency_ms=(time.perf_counter() - started) * 1000,
            **base,
        )
