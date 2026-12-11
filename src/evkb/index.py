"""Sparse index: BM25 and TF-IDF over one shared inverted postings list.

Both scorers read the same postings (chunk ids + term frequencies), which keeps
the index small enough for a 2 GB machine: on this corpus (930 chunks)
the whole index is a few MB on disk and roughly 20 MB in RAM.

Scoring is implemented directly rather than pulled from a library so the
behaviour is inspectable and so the repo has no heavyweight dependency.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .chunk import Chunk
from .text import tokenize, token_counts


@dataclass
class IndexConfig:
    bm25_k1: float = 1.2
    bm25_b: float = 0.75


class SparseIndex:
    """Inverted index with BM25 and TF-IDF scoring."""

    def __init__(self, config: IndexConfig | None = None) -> None:
        self.config = config or IndexConfig()
        self.chunks: list[Chunk] = []
        self.vocab: dict[str, int] = {}
        self.post_offsets: np.ndarray = np.zeros(1, dtype=np.int64)
        self.post_chunks: np.ndarray = np.zeros(0, dtype=np.int32)
        self.post_tf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.post_tfidf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.doc_len: np.ndarray = np.zeros(0, dtype=np.float32)
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)

    # ---------------------------------------------------------------- build
    def build(self, chunks: Sequence[Chunk]) -> "SparseIndex":
        self.chunks = list(chunks)
        n = len(self.chunks)
        if n == 0:
            raise ValueError("cannot build an index from zero chunks")

        tokenised = [tokenize(c.text) for c in self.chunks]
        self.doc_len = np.array([len(t) for t in tokenised], dtype=np.float32)

        df: dict[str, int] = {}
        for tokens in tokenised:
            for term in set(tokens):
                df[term] = df.get(term, 0) + 1

        self.vocab = {term: i for i, term in enumerate(sorted(df))}
        n_terms = len(self.vocab)

        counts_per_chunk: list[dict[str, int]] = [token_counts(t) for t in tokenised]
        term_ids: list[np.ndarray] = []
        for counts in counts_per_chunk:
            ids = np.fromiter((self.vocab[t] for t in counts), dtype=np.int32, count=len(counts))
            term_ids.append(ids)

        # Build postings sorted by (term, chunk) using a counting sort on terms.
        flat_terms = np.concatenate(term_ids) if term_ids else np.zeros(0, dtype=np.int32)
        flat_chunks = np.repeat(np.arange(n, dtype=np.int32), [len(t) for t in term_ids])
        flat_tf = np.concatenate(
            [np.fromiter(counts.values(), dtype=np.float32, count=len(counts)) for counts in counts_per_chunk]
        ) if counts_per_chunk else np.zeros(0, dtype=np.float32)

        order = np.argsort(flat_terms, kind="stable")
        self.post_chunks = flat_chunks[order].astype(np.int32)
        self.post_tf = flat_tf[order].astype(np.float32)
        sorted_terms = flat_terms[order]

        self.post_offsets = np.zeros(n_terms + 1, dtype=np.int64)
        np.add.at(self.post_offsets, sorted_terms + 1, 1)
        self.post_offsets = np.cumsum(self.post_offsets)

        doc_freq = np.diff(self.post_offsets).astype(np.float32)
        # Smoothed inverse document frequency, always positive.
        self.idf = np.log1p((n - doc_freq + 0.5) / (doc_freq + 0.5)).astype(np.float32)

        # Pre-compute L2-normalised TF-IDF weights for the document side so a
        # query is one pass over its own postings.
        sublinear = 1.0 + np.log(np.maximum(self.post_tf, 1.0))
        weights = sublinear * self.idf[sorted_terms]
        norms = np.zeros(n, dtype=np.float32)
        np.add.at(norms, self.post_chunks, weights * weights)
        norms = np.sqrt(np.maximum(norms, 1e-12))
        self.post_tfidf = (weights / norms[self.post_chunks]).astype(np.float32)
        self._terms_sorted = sorted_terms
        return self

    # ----------------------------------------------------------------- save
    def save(self, index_dir: Path) -> None:
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            index_dir / "sparse.npz",
            post_offsets=self.post_offsets,
            post_chunks=self.post_chunks,
            post_tf=self.post_tf,
            post_tfidf=self.post_tfidf,
            doc_len=self.doc_len,
            idf=self.idf,
        )
        meta = {
            "version": 1,
            "config": {"bm25_k1": self.config.bm25_k1, "bm25_b": self.config.bm25_b},
            "vocab": self.vocab,
            "chunks": [c.to_dict() for c in self.chunks],
        }
        (index_dir / "chunks.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: Path) -> "SparseIndex":
        index_dir = Path(index_dir)
        meta = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        cfg = meta.get("config", {})
        index = cls(IndexConfig(bm25_k1=cfg.get("bm25_k1", 1.2), bm25_b=cfg.get("bm25_b", 0.75)))
        index.vocab = meta["vocab"]
        index.chunks = [Chunk(**c) for c in meta["chunks"]]
        with np.load(index_dir / "sparse.npz") as data:
            index.post_offsets = data["post_offsets"]
            index.post_chunks = data["post_chunks"]
            index.post_tf = data["post_tf"]
            index.post_tfidf = data["post_tfidf"]
            index.doc_len = data["doc_len"]
            index.idf = data["idf"]
        return index

    # ---------------------------------------------------------------- query
    @property
    def size(self) -> int:
        return len(self.chunks)

    @property
    def n_terms(self) -> int:
        return len(self.vocab)

    def _postings(self, term_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        start, end = int(self.post_offsets[term_id]), int(self.post_offsets[term_id + 1])
        return self.post_chunks[start:end], self.post_tf[start:end], self.post_tfidf[start:end]

    def term_idf(self, term: str) -> float:
        tid = self.vocab.get(term)
        return 0.0 if tid is None else float(self.idf[tid])

    def bm25_scores(self, query_tokens: Iterable[str]) -> np.ndarray:
        scores = np.zeros(self.size, dtype=np.float32)
        k1, b = self.config.bm25_k1, self.config.bm25_b
        avgdl = float(self.doc_len.mean()) or 1.0
        for term in dict.fromkeys(query_tokens):
            tid = self.vocab.get(term)
            if tid is None:
                continue
            chunks, tf, _ = self._postings(tid)
            dl = self.doc_len[chunks]
            denom = tf + k1 * (1.0 - b + b * dl / avgdl)
            scores[chunks] += self.idf[tid] * (tf * (k1 + 1.0)) / np.maximum(denom, 1e-9)
        return scores

    def tfidf_scores(self, query_tokens: Iterable[str]) -> np.ndarray:
        counts = token_counts([t for t in query_tokens if t in self.vocab])
        if not counts:
            return np.zeros(self.size, dtype=np.float32)
        q = np.zeros(self.n_terms, dtype=np.float32)
        for term, tf in counts.items():
            q[self.vocab[term]] = 1.0 + math.log(tf)
        q *= self.idf
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q /= norm
        scores = np.zeros(self.size, dtype=np.float32)
        for tid in np.nonzero(q)[0]:
            chunks, _, tfidf = self._postings(int(tid))
            scores[chunks] += q[tid] * tfidf
        return scores

    def query_coverage(self, query_tokens: Sequence[str]) -> dict[str, float]:
        """How much of the query's IDF mass exists in the corpus at all."""
        total = 0.0
        present = 0.0
        for term in dict.fromkeys(query_tokens):
            tid = self.vocab.get(term)
            if tid is None:
                # Unknown terms still count as missing mass, using the maximum
                # IDF so a query full of out-of-vocabulary words cannot look
                # well covered.
                total += float(self.idf.max()) if self.idf.size else 1.0
                continue
            total += float(self.idf[tid])
            present += float(self.idf[tid])
        return {"total": total, "present": present, "fraction": (present / total) if total else 0.0}
