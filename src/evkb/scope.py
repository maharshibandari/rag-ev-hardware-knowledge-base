"""Out-of-scope detection.

The confidence threshold alone cannot tell "what is the price of a Tesla Model 3
in India" from a real corpus question, because every word of it appears in the
corpus. Two checks that do carry signal, neither of them fitted to the eval set:

1. **Vocabulary reach.** A question naming entities the corpus has never seen
   ("Hyderabad", "passport", "Ioniq") has IDF mass that is out of vocabulary.
   Measured as the share of the question's IDF mass carried by unknown terms.
   The threshold is calibrated on the dev split only.

2. **Answer type.** If a question asks for a money figure, a duration, a
   pressure, a percentage or a date, the sentence we would quote must contain a
   value of that shape. "What warranty does the battery have" is refused when
   the best sentence contains no period of time. This is answer typing, a
   standard QA technique, implemented with a small generic cue lexicon rather
   than anything specific to this corpus.

Both checks fail closed: they can only turn an answer into a refusal, never the
reverse.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .text import token_forms, tokenize


@dataclass
class ScopeConfig:
    enabled: bool = True
    max_oov_idf_fraction: float = 0.30
    answer_types: bool = True

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "max_oov_idf_fraction": self.max_oov_idf_fraction,
            "answer_types": self.answer_types,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ScopeConfig":
        base = cls()
        for key, value in (data or {}).items():
            if hasattr(base, key):
                setattr(base, key, value)
        return base


@dataclass
class ScopeDecision:
    out_of_scope: bool
    reason: str = ""
    details: dict | None = None


# Cue phrases that identify what kind of answer a question expects, with the
# shape a real answer would take. Deliberately small and generic: this is not a
# classifier, and the README says so.
_ANSWER_TYPES: list[tuple[str, tuple[str, ...], str]] = [
    (
        "money",
        ("price", "cost", "costs", "fee", "budget", "dollar", "usd", "inr", "rupee", "how much does it cost"),
        r"[$₹€£]|\b(?:usd|inr|eur|gbp|dollars?|rupees?|lakh|crore|cents?)\b",
    ),
    (
        "duration",
        ("warranty", "lifespan", "service life", "cycle life", "how long"),
        r"\b\d+(?:\.\d+)?\s*(?:second|minute|hour|day|week|month|year|yr|cycle)s?\b",
    ),
    (
        "pressure",
        ("pressure", "psi"),
        r"\b\d+(?:\.\d+)?\s*(?:psi|bar|kpa|mpa|pa|pascal)s?\b",
    ),
    (
        "percentage",
        ("percentage", "percent", "market share", "efficiency", "efficient"),
        r"\b\d+(?:\.\d+)?\s*%|\bpercent\b|\bper cent\b",
    ),
    (
        "temperature",
        ("temperature", "celsius", "fahrenheit", "how hot", "how cold"),
        r"\b\d+(?:\.\d+)?\s*(?:°\s*c|°\s*f|celsius|fahrenheit|kelvin|k)\b|\b\d+\s*(?:°|degrees)\b",
    ),
    (
        "date",
        (
            "when did",
            "when was",
            "when were",
            "when will",
            "what year",
            "which year",
            "what date",
        ),
        r"\b(?:19|20)\d{2}\b|\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b",
    ),
    (
        "count",
        ("how many", "number of"),
        r"\b\d+(?:\.\d+)?\b",
    ),
]


class ScopeChecker:
    """Decides whether a question is answerable from this corpus at all."""

    def __init__(self, sparse_index, config: ScopeConfig | None = None) -> None:
        self.sparse = sparse_index
        self.config = config or ScopeConfig()

    # ---------------------------------------------------------------- 1. reach
    def oov_fraction(self, question: str) -> float:
        """Share of the question's IDF mass carried by terms the corpus lacks."""
        tokens = list(dict.fromkeys(tokenize(question)))
        if not tokens:
            return 0.0
        max_idf = float(self.sparse.idf.max()) if self.sparse.idf.size else 1.0
        total = 0.0
        missing = 0.0
        for term in tokens:
            idf = self._term_idf(term, max_idf)
            total += idf
            if not self._is_known(term):
                missing += idf
        return missing / total if total else 0.0

    def _term_idf(self, term: str, max_idf: float) -> float:
        tid = self.sparse.vocab.get(term)
        return float(self.sparse.idf[tid]) if tid is not None else max_idf

    def _is_known(self, term: str) -> bool:
        """A term is known if it, a spelling variant, or a compound part is indexed."""
        if term in self.sparse.vocab:
            return True
        return any(form in self.sparse.vocab for form in token_forms(term))

    def check_vocabulary(self, question: str) -> ScopeDecision:
        if not self.config.enabled:
            return ScopeDecision(False)
        fraction = self.oov_fraction(question)
        details = {"oov_idf_fraction": round(fraction, 4)}
        if fraction > self.config.max_oov_idf_fraction:
            return ScopeDecision(True, "unknown_entities", details)
        return ScopeDecision(False, "", details)

    # ----------------------------------------------------------- 2. answer type
    @staticmethod
    def answer_type(question: str) -> str | None:
        lowered = question.lower()
        for name, cues, _pattern in _ANSWER_TYPES:
            if any(cue in lowered for cue in cues):
                return name
        return None

    def check_answer_type(self, question: str, answer_text: str) -> ScopeDecision:
        """Refuse when the quoted sentence cannot contain the asked-for value."""
        if not (self.config.enabled and self.config.answer_types):
            return ScopeDecision(False)
        kind = self.answer_type(question)
        if kind is None:
            return ScopeDecision(False, "", {"answer_type": None})
        pattern = next(pattern for name, _cues, pattern in _ANSWER_TYPES if name == kind)
        if re.search(pattern, answer_text, re.IGNORECASE):
            return ScopeDecision(False, "", {"answer_type": kind})
        return ScopeDecision(True, f"answer_type:{kind}", {"answer_type": kind})

    # ------------------------------------------------------------------ report
    def describe(self, question: str) -> dict:
        return {
            "oov_idf_fraction": round(self.oov_fraction(question), 4),
            "answer_type": self.answer_type(question),
            "max_oov_idf_fraction": self.config.max_oov_idf_fraction,
        }
