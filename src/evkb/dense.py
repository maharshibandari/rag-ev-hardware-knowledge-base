"""An optional third retrieval signal: hashed n-gram vectors.

This is **not** a learned embedding. It is a feature-hashing vectoriser (the
same family as scikit-learn's ``HashingVectorizer``): word unigrams plus
character 4-grams, hashed into a fixed number of dimensions and L2-normalised.

It is here because it is cheap (no model download, no GPU, ~6 MB of RAM for
this corpus) and because it tolerates the morphology that a bag of words
misses: "charging"/"chargers"/"charger" share character n-grams, so a query
using one form still scores a passage using another.

A real learned embedding model can be plugged in behind the same interface
(``scores(query) -> np.ndarray``); see ``docs/architecture.md``. None ships
with this repo, and the default configuration does not use this class - the
evaluation in ``eval/results.md`` reports what it does and does not add.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np

from .chunk import Chunk
from .text import tokenize


class HashingVectorizer:
    def __init__(self, n_features: int = 1024, char_ngram: int = 4, char_weight: float = 0.5) -> None:
        if n_features < 16:
            raise ValueError("n_features must be >= 16")
        self.n_features = n_features
        self.char_ngram = char_ngram
        self.char_weight = char_weight

    @staticmethod
    def _digest(feature: str) -> tuple[int, float]:
        raw = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(raw, "little")
        index = value % (1 << 31)
        sign = 1.0 if (value >> 40) & 1 else -1.0
        return index, sign

    def transform(self, text: str) -> np.ndarray:
        vec = np.zeros(self.n_features, dtype=np.float32)
        tokens = tokenize(text)
        if not tokens:
            return vec
        for token in tokens:
            idx, sign = self._digest("w:" + token)
            vec[idx % self.n_features] += sign
            padded = f"<{token}>"
            for i in range(len(padded) - self.char_ngram + 1):
                gram = padded[i : i + self.char_ngram]
                cidx, csign = self._digest("c:" + gram)
                vec[cidx % self.n_features] += csign * self.char_weight
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def transform_many(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.n_features), dtype=np.float32)
        for i, text in enumerate(texts):
            out[i] = self.transform(text)
        return out


class DenseIndex:
    """Cosine similarity over hashed vectors. Brute force, deliberately."""

    def __init__(self, vectorizer: HashingVectorizer | None = None) -> None:
        self.vectorizer = vectorizer or HashingVectorizer()
        self.chunks: list[Chunk] = []
        self.matrix: np.ndarray = np.zeros((0, self.vectorizer.n_features), dtype=np.float32)

    def build(self, chunks: Sequence[Chunk]) -> "DenseIndex":
        self.chunks = list(chunks)
        self.matrix = self.vectorizer.transform_many([c.text for c in self.chunks])
        return self

    def save(self, index_dir: Path) -> None:
        np.savez_compressed(index_dir / "dense.npz", matrix=self.matrix)

    @classmethod
    def load(cls, index_dir: Path, n_features: int = 1024) -> "DenseIndex":
        index = cls(HashingVectorizer(n_features=n_features))
        with np.load(Path(index_dir) / "dense.npz") as data:
            index.matrix = data["matrix"]
        return index

    @property
    def size(self) -> int:
        return int(self.matrix.shape[0])

    def scores(self, query: str) -> np.ndarray:
        if self.size == 0:
            return np.zeros(0, dtype=np.float32)
        q = self.vectorizer.transform(query)
        if not q.any():
            return np.zeros(self.size, dtype=np.float32)
        return (self.matrix @ q).astype(np.float32)
