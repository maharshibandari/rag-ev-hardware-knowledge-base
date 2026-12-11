"""Hybrid retrieval, confidence estimation and the refusal guardrail.

The retriever fuses ranked lists from independent scorers with Reciprocal Rank
Fusion (RRF, Cormack et al. 2009). RRF is used instead of a weighted sum of raw
scores because BM25 scores and cosine similarities are not on a comparable
scale, and normalising them per query makes the fusion unstable.

Confidence is a blend of four signals that do not depend on the answer model:

* ``coverage``   - how much of the query's IDF mass exists in the corpus at all
* ``top_match``  - how much of that mass appears in the best chunk
* ``rare_match`` - whether a rare (low document-frequency) query term matched
* ``separation`` - how far the top hit is ahead of the runner-up

The refusal threshold is *calibrated on a held-out dev split* of questions
(``eval/dev_questions.jsonl``) and then applied unchanged to the reported eval
set. See ``docs/evaluation.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .chunk import Chunk
from .dense import DenseIndex
from .index import SparseIndex
from .text import tokenize

RRF_K = 60.0


@dataclass
class GuardrailConfig:
    """Thresholds for the refusal guardrail.

    Defaults are deliberately conservative placeholders. ``evkb calibrate``
    overwrites them from the dev split and writes ``data/thresholds.json``,
    which the CLI loads when present.
    """

    min_confidence: float = 0.42
    min_corpus_coverage: float = 0.30
    min_top_match: float = 0.30
    min_answer_terms: float = 0.20
    rare_term_df: int = 4

    def to_dict(self) -> dict:
        return {
            "min_confidence": self.min_confidence,
            "min_corpus_coverage": self.min_corpus_coverage,
            "min_top_match": self.min_top_match,
            "min_answer_terms": self.min_answer_terms,
            "rare_term_df": self.rare_term_df,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GuardrailConfig":
        base = cls()
        for key, value in (data or {}).items():
            if hasattr(base, key):
                setattr(base, key, value)
        return base


@dataclass
class Hit:
    chunk: Chunk
    fused_score: float
    scores: dict[str, float] = field(default_factory=dict)
    ranks: dict[str, int] = field(default_factory=dict)
    rank: int = 0


@dataclass
class RetrievalResult:
    query: str
    hits: list[Hit]
    confidence: float
    signals: dict[str, float]

    @property
    def top(self) -> Hit | None:
        return self.hits[0] if self.hits else None


def _rank_list(scores: np.ndarray, k: int) -> list[int]:
    if scores.size == 0:
        return []
    # argpartition then sort the shortlist: avoids sorting the whole corpus
    k = min(k, scores.size)
    shortlist = np.argpartition(-scores, k - 1)[:k]
    order = shortlist[np.argsort(-scores[shortlist], kind="stable")]
    return [int(i) for i in order if scores[i] > 0]


class HybridRetriever:
    def __init__(
        self,
        sparse: SparseIndex,
        dense: DenseIndex | None = None,
        guardrails: GuardrailConfig | None = None,
        *,
        use_dense: bool = False,
        scorers: tuple[str, ...] = ("bm25",),
        pool: int = 50,
    ) -> None:
        self.sparse = sparse
        self.dense = dense
        self.guardrails = guardrails or GuardrailConfig()
        self.use_dense = use_dense and dense is not None and dense.size == sparse.size
        self.scorers = tuple(scorers)
        self.pool = pool

    # ------------------------------------------------------------------ load
    @classmethod
    def load(
        cls,
        index_dir: Path | str,
        guardrails: GuardrailConfig | None = None,
        *,
        use_dense: bool = False,
        scorers: tuple[str, ...] = ("bm25",),
    ) -> "HybridRetriever":
        index_dir = Path(index_dir)
        sparse = SparseIndex.load(index_dir)
        dense = None
        if (index_dir / "dense.npz").exists():
            dense = DenseIndex.load(index_dir, n_features=1024)
        return cls(sparse, dense, guardrails, use_dense=use_dense, scorers=scorers)

    # --------------------------------------------------------------- retrieve
    def _fuse(self, ranked: dict[str, list[int]]) -> list[tuple[int, float, dict[str, int]]]:
        fused: dict[int, float] = {}
        ranks: dict[int, dict[str, int]] = {}
        for name, order in ranked.items():
            for position, idx in enumerate(order):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + position + 1)
                ranks.setdefault(idx, {})[name] = position + 1
        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
        return [(idx, score, ranks[idx]) for idx, score in ordered]

    def retrieve(self, query: str, k: int = 5) -> RetrievalResult:
        tokens = tokenize(query)
        if not tokens:
            return RetrievalResult(query=query, hits=[], confidence=0.0, signals={"empty_query": 1.0})

        bm25 = self.sparse.bm25_scores(tokens) if "bm25" in self.scorers else np.zeros(self.sparse.size, dtype=np.float32)
        tfidf = self.sparse.tfidf_scores(tokens) if "tfidf" in self.scorers else np.zeros(self.sparse.size, dtype=np.float32)
        dense_scores = (
            self.dense.scores(query) if self.use_dense and self.dense is not None else np.zeros(self.sparse.size, dtype=np.float32)
        )
        ranked: dict[str, list[int]] = {}
        if "bm25" in self.scorers:
            ranked["bm25"] = _rank_list(bm25, self.pool)
        if "tfidf" in self.scorers:
            ranked["tfidf"] = _rank_list(tfidf, self.pool)
        if self.use_dense and self.dense is not None and "dense" in self.scorers:
            ranked["dense"] = _rank_list(dense_scores, self.pool)

        fused = self._fuse(ranked)
        if not fused:
            coverage = self.sparse.query_coverage(tokens)
            return RetrievalResult(
                query=query,
                hits=[],
                confidence=0.0,
                signals={"corpus_coverage": coverage["fraction"], "top_match": 0.0, "no_match": 1.0},
            )

        top_score = fused[0][1] or 1.0
        hits: list[Hit] = []
        for rank, (idx, score, ranks) in enumerate(fused[:k], start=1):
            hits.append(
                Hit(
                    chunk=self.sparse.chunks[idx],
                    fused_score=score / top_score,
                    scores={
                        "bm25": float(bm25[idx]),
                        "tfidf": float(tfidf[idx]),
                        "dense": float(dense_scores[idx]),
                    },
                    ranks=ranks,
                    rank=rank,
                )
            )

        signals = self._confidence_signals(tokens, fused, hits)
        return RetrievalResult(query=query, hits=hits, confidence=signals["confidence"], signals=signals)

    def _confidence_signals(
        self, tokens: Sequence[str], fused: list[tuple[int, float, dict[str, int]]], hits: list[Hit]
    ) -> dict[str, float]:
        coverage = self.sparse.query_coverage(tokens)
        top_chunk_tokens = set(tokenize(hits[0].chunk.text)) if hits else set()
        mass_total = 0.0
        mass_present = 0.0
        rare_hit = 0.0
        df_cutoff = self.guardrails.rare_term_df
        for term in dict.fromkeys(tokens):
            tid = self.sparse.vocab.get(term)
            idf = float(self.sparse.idf[tid]) if tid is not None else float(self.sparse.idf.max() or 1.0)
            mass_total += idf
            if term in top_chunk_tokens:
                mass_present += idf
                if tid is not None:
                    df = int(self.sparse.post_offsets[tid + 1] - self.sparse.post_offsets[tid])
                    if df <= df_cutoff:
                        rare_hit = 1.0
        top_match = mass_present / mass_total if mass_total else 0.0

        if len(fused) >= 2 and fused[0][1] > 0:
            separation = max(0.0, (fused[0][1] - fused[1][1]) / fused[0][1])
        else:
            separation = 0.0

        confidence = (
            0.40 * top_match
            + 0.25 * coverage["fraction"]
            + 0.20 * rare_hit
            + 0.15 * separation
        )
        return {
            "confidence": round(min(1.0, max(0.0, confidence)), 4),
            "top_match": round(top_match, 4),
            "corpus_coverage": round(coverage["fraction"], 4),
            "rare_match": rare_hit,
            "separation": round(separation, 4),
        }

    # -------------------------------------------------------------- guardrail
    def should_refuse(self, result: RetrievalResult) -> tuple[bool, str]:
        """Decide whether the corpus cannot support an answer.

        Returns (refuse, reason). Reasons are surfaced to the user verbatim, so
        they say what was checked rather than just "no answer".
        """
        if not result.hits:
            return True, "not_covered"
        if result.signals.get("corpus_coverage", 0.0) < self.guardrails.min_corpus_coverage:
            return True, "not_covered"
        if result.signals.get("top_match", 0.0) < self.guardrails.min_top_match:
            return True, "not_covered"
        if result.confidence < self.guardrails.min_confidence:
            return True, "low_confidence"
        return False, ""
