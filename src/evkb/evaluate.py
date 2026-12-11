"""Retrieval and answer evaluation.

Two question files are kept separate on purpose:

* ``eval/dev_questions.jsonl``    - used to calibrate the refusal threshold
* ``eval/questions.jsonl``        - used to report the numbers in the README

Nothing in the reported set is used for tuning, and the two sets cover
different facts.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .answer import AnswerEngine, STATUS_ANSWERED
from .retrieve import HybridRetriever


def _norm(text: str) -> str:
    return " ".join(text.split()).lower()


@dataclass
class Question:
    id: str
    question: str
    answerable: bool
    gold_doc: str | None = None
    evidence: str | None = None
    note: str | None = None


def load_questions(path: Path | str) -> list[Question]:
    questions: list[Question] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        row = json.loads(line)
        questions.append(
            Question(
                id=row["id"],
                question=row["question"],
                answerable=bool(row.get("answerable", True)),
                gold_doc=row.get("gold_doc"),
                evidence=row.get("evidence"),
                note=row.get("note"),
            )
        )
    return questions


@dataclass
class QuestionResult:
    question: Question
    status: str
    confidence: float
    evidence_rank: int | None
    doc_rank: int | None
    citation_correct: bool | None
    citation_top_correct: bool | None
    answer_has_evidence: bool | None
    latency_ms: float
    notes: list[str] = field(default_factory=list)


def _first_evidence_rank(evidence: str | None, retrieved: Sequence[dict]) -> int | None:
    if not evidence:
        return None
    needle = _norm(evidence)
    for position, hit in enumerate(retrieved, start=1):
        if needle in _norm(hit["text"]):
            return position
    return None


def _first_doc_rank(gold_doc: str | None, retrieved: Sequence[dict]) -> int | None:
    if not gold_doc:
        return None
    for position, hit in enumerate(retrieved, start=1):
        if hit["doc_id"] == gold_doc:
            return position
    return None


def evaluate_questions(
    engine: AnswerEngine,
    questions: Iterable[Question],
    *,
    k: int = 5,
) -> list[QuestionResult]:
    results: list[QuestionResult] = []
    for question in questions:
        answer = engine.answer(question.question, k=k)
        evidence_rank = _first_evidence_rank(question.evidence, answer.passages)
        doc_rank = _first_doc_rank(question.gold_doc, answer.passages)
        citation_correct = None
        citation_top_correct = None
        answer_has_evidence = None
        if question.answerable:
            needle = _norm(question.evidence or "")
            # Two different claims worth measuring separately: does the answer
            # cite the evidence-bearing passage at all, and is that passage the
            # one cited first (the strictest reading of "cites the source").
            citation_correct = bool(needle and any(needle in _norm(c.text) for c in answer.citations))
            citation_top_correct = bool(needle and answer.citations and needle in _norm(answer.citations[0].text))
            answer_has_evidence = bool(needle and needle in _norm(answer.text))
        results.append(
            QuestionResult(
                question=question,
                status=answer.status,
                confidence=answer.confidence,
                evidence_rank=evidence_rank,
                doc_rank=doc_rank,
                citation_correct=citation_correct,
                citation_top_correct=citation_top_correct,
                answer_has_evidence=answer_has_evidence,
                latency_ms=answer.latency_ms,
                notes=answer.notes,
            )
        )
    return results


def summarise(results: Sequence[QuestionResult], k: int = 5) -> dict:
    answerable = [r for r in results if r.question.answerable]
    unanswerable = [r for r in results if not r.question.answerable]

    def recall_at(n: int) -> float:
        if not answerable:
            return 0.0
        hits = sum(1 for r in answerable if r.evidence_rank and r.evidence_rank <= n)
        return hits / len(answerable)

    reciprocal = [
        1.0 / r.evidence_rank for r in answerable if r.evidence_rank
    ]
    mrr = statistics.fmean(reciprocal) if reciprocal else 0.0

    doc_hits = sum(1 for r in answerable if r.doc_rank and r.doc_rank <= k)
    citation_acc = [r for r in answerable if r.citation_correct is not None]
    citation_top = [r for r in answerable if r.citation_top_correct is not None]
    citation_top = [r for r in answerable if r.citation_top_correct is not None]
    answered = [r for r in answerable if r.status == STATUS_ANSWERED]
    latencies = sorted(r.latency_ms for r in results)

    def pct(values: Sequence[float], p: float) -> float:
        if not values:
            return 0.0
        idx = min(len(values) - 1, max(0, int(round(p * (len(values) - 1)))))
        return values[idx]

    return {
        "n_total": len(results),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "recall@1": recall_at(1),
        "recall@3": recall_at(3),
        "recall@5": recall_at(5),
        "doc_hit_rate@5": (doc_hits / len(answerable)) if answerable else 0.0,
        "mrr": mrr,
        "citation_accuracy": (
            sum(1 for r in citation_acc if r.citation_correct) / len(citation_acc) if citation_acc else 0.0
        ),
        "citation_top1_accuracy": (
            sum(1 for r in citation_top if r.citation_top_correct) / len(citation_top) if citation_top else 0.0
        ),
        "citation_top1_accuracy": (
            sum(1 for r in citation_top if r.citation_top_correct) / len(citation_top) if citation_top else 0.0
        ),
        "answer_contains_evidence": (
            sum(1 for r in answerable if r.answer_has_evidence) / len(answerable) if answerable else 0.0
        ),
        "answered_rate": (len(answered) / len(answerable)) if answerable else 0.0,
        "false_refusals": sum(1 for r in answerable if r.status != STATUS_ANSWERED),
        "refusal_accuracy": (
            sum(1 for r in unanswerable if r.status != STATUS_ANSWERED) / len(unanswerable)
            if unanswerable
            else 0.0
        ),
        "false_answers": sum(1 for r in unanswerable if r.status == STATUS_ANSWERED),
        "latency_p50_ms": pct(latencies, 0.5),
        "latency_p95_ms": pct(latencies, 0.95),
    }


def format_markdown(summary: dict, title: str = "Evaluation") -> str:
    rows = [
        ("Questions (answerable / unanswerable)", f"{summary['n_answerable']} / {summary['n_unanswerable']}"),
        ("Retrieval recall@1 (evidence passage)", f"{summary['recall@1']:.3f}"),
        ("Retrieval recall@3", f"{summary['recall@3']:.3f}"),
        ("Retrieval recall@5", f"{summary['recall@5']:.3f}"),
        ("MRR (first evidence passage)", f"{summary['mrr']:.3f}"),
        ("Gold-document hit rate @5", f"{summary['doc_hit_rate@5']:.3f}"),
        ("Citation accuracy (evidence among the cited passages)", f"{summary['citation_accuracy']:.3f}"),
        ("Top citation contains the evidence", f"{summary['citation_top1_accuracy']:.3f}"),
        ("Answer text contains evidence sentence", f"{summary['answer_contains_evidence']:.3f}"),
        ("Answered rate on answerable questions", f"{summary['answered_rate']:.3f}"),
        ("False refusals (answerable, refused)", f"{summary['false_refusals']}"),
        ("Refusal accuracy (unanswerable, refused)", f"{summary['refusal_accuracy']:.3f}"),
        ("False answers (unanswerable, answered)", f"{summary['false_answers']}"),
        ("Latency p50 / p95 (ms)", f"{summary['latency_p50_ms']:.1f} / {summary['latency_p95_ms']:.1f}"),
    ]
    width = max(len(r[0]) for r in rows)
    lines = [f"### {title}", "", f"| {'Metric'.ljust(width)} | Value |", f"|{'-' * (width + 2)}|-------|"]
    lines += [f"| {name.ljust(width)} | {value} |" for name, value in rows]
    return "\n".join(lines)


def calibrate(engine: AnswerEngine, questions: Sequence[Question]) -> dict:
    """Pick the refusal thresholds that maximise balanced accuracy on dev data.

    Two thresholds are fitted together: the confidence floor and the ceiling on
    the share of the question's IDF mass that the corpus does not know. The
    answer-type check is a fixed rule and is not fitted here.

    Balanced accuracy is used rather than raw accuracy because the dev split is
    balanced-ish, and a threshold that refuses everything would otherwise score
    well on the unanswerable half alone. Ties go to the setting that refuses
    fewer answerable questions.
    """
    conf_grid = [round(0.20 + 0.02 * i, 2) for i in range(26)]
    oov_grid = [round(0.15 + 0.05 * i, 2) for i in range(9)]

    rows = []
    for question in questions:
        result = engine.retriever.retrieve(question.question, engine.k)
        oov = engine.scope.oov_fraction(question.question)
        rows.append((question.answerable, result.confidence, oov))

    answerable = [r for r in rows if r[0]]
    unanswerable = [r for r in rows if not r[0]]

    best = None
    for conf in conf_grid:
        for oov in oov_grid:
            tpr = (
                sum(1 for _, c, o in answerable if c >= conf and o <= oov) / len(answerable)
                if answerable
                else 0.0
            )
            tnr = (
                sum(1 for _, c, o in unanswerable if c < conf or o > oov) / len(unanswerable)
                if unanswerable
                else 0.0
            )
            balanced = 0.5 * (tpr + tnr)
            candidate = {
                "min_confidence": conf,
                "max_oov_idf_fraction": oov,
                "balanced_accuracy": round(balanced, 4),
                "answerable_accept_rate": round(tpr, 4),
                "unanswerable_refusal_rate": round(tnr, 4),
            }
            if best is None or (candidate["balanced_accuracy"], candidate["answerable_accept_rate"]) > (
                best["balanced_accuracy"],
                best["answerable_accept_rate"],
            ):
                best = candidate
    return best or {}
