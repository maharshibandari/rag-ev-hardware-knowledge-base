"""Tests for the out-of-scope checks.

The synthetic corpus knows about a 22 kW charger and a liquid-cooled battery
pack. Anything about prices, warranties or other places is out of scope, and
the two checks in ``evkb.scope`` have to notice that.
"""

from __future__ import annotations

import pytest

from evkb.answer import AnswerEngine, STATUS_ANSWERED
from evkb.chunk import chunk_documents
from evkb.extract import Document, Unit
from evkb.index import SparseIndex
from evkb.retrieve import GuardrailConfig, HybridRetriever
from evkb.scope import ScopeChecker, ScopeConfig
from evkb.text import token_forms

PERMISSIVE = GuardrailConfig(
    min_confidence=0.0, min_corpus_coverage=0.0, min_top_match=0.0, min_answer_terms=0.0
)


def _docs() -> list[Document]:
    return [
        Document(
            doc_id="doc-charger",
            title="Charger datasheet",
            kind="wiki",
            source_url="https://example.test/charger",
            license="test",
            units=[
                Unit(
                    label="section: Power",
                    text=(
                        "The onboard charger delivers 22 kW from a three-phase supply. "
                        "It supports single-phase operation at reduced power. "
                        "Efficiency peaks at 96 percent under nominal load and the "
                        "thermal design is optimized for a 40 degree ambient."
                    ),
                    order=0,
                )
            ],
        ),
        Document(
            doc_id="doc-battery",
            title="Battery note",
            kind="wiki",
            source_url="https://example.test/battery",
            license="test",
            units=[
                Unit(
                    label="section: Cooling",
                    text=(
                        "The battery pack uses liquid cooling and a phase change material "
                        "to limit thermal runaway during fast charging."
                    ),
                    order=0,
                )
            ],
        ),
    ]


def _engine(scope_config: ScopeConfig | None = None) -> AnswerEngine:
    sparse = SparseIndex().build(chunk_documents(_docs(), target_words=40, overlap_words=10, min_words=5))
    retriever = HybridRetriever(sparse, None, PERMISSIVE)
    scope = ScopeChecker(sparse, scope_config or ScopeConfig())
    return AnswerEngine(retriever, None, PERMISSIVE, k=5, scope=scope)


def test_oov_fraction_is_low_for_in_corpus_question():
    engine = _engine()
    assert engine.scope.oov_fraction("What does the onboard charger deliver?") < 0.2


def test_oov_fraction_is_high_for_unknown_entities():
    engine = _engine()
    assert engine.scope.oov_fraction("What is the population of Hyderabad?") > 0.3


def test_spelling_variant_is_not_treated_as_unknown():
    engine = _engine()
    # The corpus writes "optimized"; the question writes "optimised". The -ize
    # variant is indexed for the same token, so this is not an unknown entity.
    assert "optimized" in token_forms("optimised")
    assert engine.scope.oov_fraction("optimised charging efficiency") < 0.3


def test_answer_type_detection():
    assert ScopeChecker.answer_type("What is the price of this unit?") == "money"
    assert ScopeChecker.answer_type("What warranty does the battery have?") == "duration"
    assert ScopeChecker.answer_type("When was the standard published?") == "date"
    assert ScopeChecker.answer_type("What does the charger deliver?") is None


def test_causal_when_is_not_a_date_question():
    # "when the button is pressed" is a condition, not a request for a date.
    assert ScopeChecker.answer_type("What happens when the release button is pressed?") is None


def test_answer_type_refuses_when_no_value_of_that_shape_is_present():
    # Isolate the answer-type rule: the vocabulary check is switched off here
    # because "price" is deliberately absent from the tiny corpus.
    engine = _engine(ScopeConfig(max_oov_idf_fraction=1.0))
    answer = engine.answer("What is the price of the onboard charger?")
    assert answer.status != STATUS_ANSWERED
    assert any("scope:answer_type:money" in note for note in answer.notes)


def test_answer_type_allows_a_question_whose_answer_has_the_value():
    engine = _engine()
    answer = engine.answer("What efficiency does the onboard charger reach at nominal load?")
    assert answer.status == STATUS_ANSWERED
    assert "96" in answer.text


def test_unknown_entities_are_refused_before_generation():
    engine = _engine()
    answer = engine.answer("What is the population of Hyderabad?")
    assert answer.status != STATUS_ANSWERED
    assert any("scope:unknown_entities" in note for note in answer.notes)


def test_scope_check_can_be_disabled():
    engine = _engine(ScopeConfig(enabled=False))
    assert engine.scope.check_vocabulary("What is the population of Hyderabad?").out_of_scope is False


def test_scope_never_answers_on_its_own():
    """The scope check can only turn an answer into a refusal, never the reverse."""
    engine = _engine()
    decision = engine.scope.check_vocabulary("What does the onboard charger deliver?")
    assert decision.out_of_scope is False
    assert engine.answer("What does the onboard charger deliver?").status == STATUS_ANSWERED
