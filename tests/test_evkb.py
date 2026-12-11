"""Tests for the retrieval and answering pipeline.

The suite builds a tiny synthetic corpus in memory, so it runs in about a
second and needs neither the downloaded corpus nor an index on disk.

Run with:  python -m pytest
"""

from __future__ import annotations

import json

import pytest

from evkb.answer import AnswerEngine, STATUS_ANSWERED
from evkb.chunk import chunk_document, chunk_documents
from evkb.dense import HashingVectorizer
from evkb.evaluate import Question, evaluate_questions, summarise
from evkb.extract import Document, Unit
from evkb.index import SparseIndex
from evkb.retrieve import GuardrailConfig, HybridRetriever
from evkb.text import normalize, split_sentences, tokenize

PERMISSIVE = GuardrailConfig(
    min_confidence=0.0,
    min_corpus_coverage=0.0,
    min_top_match=0.0,
    min_answer_terms=0.0,
)


def make_docs() -> list[Document]:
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
                        "The onboard charger delivers 22 kW from a three-phase supply and weighs 8 kg. "
                        "It supports single-phase operation at reduced power. "
                        "Efficiency peaks at 96 percent under nominal load."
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
                        "The battery pack uses liquid cooling and a phase change material to limit "
                        "thermal runaway during fast charging. Coolant flow is controlled per module."
                    ),
                    order=0,
                )
            ],
        ),
    ]


def make_chunks():
    return chunk_documents(make_docs(), target_words=40, overlap_words=10, min_words=5)


def make_engine(generator=None, guardrails=None, k=5, scorers=("bm25", "tfidf")):
    guardrails = guardrails or PERMISSIVE
    sparse = SparseIndex().build(make_chunks())
    retriever = HybridRetriever(sparse, None, guardrails, scorers=scorers)
    return AnswerEngine(retriever, generator, guardrails, k=k)


class FakeGenerator:
    """Stands in for a hosted model: returns text it was given, verbatim."""

    def __init__(self, text: str, name: str = "fake") -> None:
        self.text = text
        self.name = name

    def generate(self, question, passages):  # noqa: ANN001 - protocol signature
        return self.text


# --------------------------------------------------------------------- text
def test_normalize_repairs_hyphenated_line_breaks():
    assert "inverter" in normalize("the invert-\ner is hot")


def test_tokenize_folds_plurals_and_drops_stopwords():
    tokens = tokenize("The chargers are delivering power to the batteries")
    assert "charger" in tokens
    assert "battery" in tokens
    assert "the" not in tokens


def test_tokenize_keeps_standard_names_and_splits_compounds():
    tokens = tokenize("SAE J1772 permanent-magnet CCS2 at 22 kW")
    assert "j1772" in tokens
    assert "22" in tokens
    # A compound keeps its joined form and emits its parts.
    assert "permanent-magnet" in tokens
    assert "permanent" in tokens and "magnet" in tokens


def test_split_sentences_handles_multiple_terminators():
    sentences = split_sentences("One. Two! Three? Four")
    assert len(sentences) == 4


# -------------------------------------------------------------------- chunk
def test_chunks_do_not_cross_units_and_keep_labels():
    doc = make_docs()[0]
    doc.units.append(Unit(label="section: Weight", text="The unit weighs 8 kg in total.", order=1))
    chunks = chunk_document(doc, target_words=20, overlap_words=5, min_words=3)
    assert {c.unit_label for c in chunks} <= {"section: Power", "section: Weight"}
    for chunk in chunks:
        assert chunk.doc_id == doc.doc_id
        assert chunk.text.strip()
        assert chunk.n_words > 0


def test_chunks_overlap():
    # Short sentences, so the carried sentence always fits beside the next one.
    doc = Document(
        doc_id="doc-long",
        title="Long note",
        kind="wiki",
        source_url="u",
        license="t",
        units=[Unit(label="section: S", text=" ".join(f"The unit has part{i}." for i in range(40)), order=0)],
    )
    chunks = chunk_document(doc, target_words=20, overlap_words=8, min_words=3)
    assert len(chunks) > 2
    assert set(chunks[0].text.split()[-3:]) & set(chunks[1].text.split()[:6])


def test_oversized_sentence_terminates():
    """A page of text with no sentence punctuation must not loop forever."""
    doc = Document(
        doc_id="doc-runon",
        title="Run-on",
        kind="pdf",
        source_url="u",
        license="t",
        units=[Unit(label="p. 1", text=" ".join(f"token{i}" for i in range(600)), order=0)],
    )
    chunks = chunk_document(doc, target_words=50, overlap_words=10, min_words=5)
    assert chunks
    assert sum(c.n_words for c in chunks) >= 600
    assert all(c.n_words <= 60 for c in chunks)


def test_chunk_ids_are_unique():
    chunks = make_chunks()
    assert len({c.chunk_id for c in chunks}) == len(chunks)


# -------------------------------------------------------------------- index
def test_bm25_ranks_the_matching_chunk_first():
    engine = make_engine()
    scores = engine.retriever.sparse.bm25_scores(tokenize("phase change material thermal runaway"))
    best = engine.retriever.sparse.chunks[int(scores.argmax())]
    assert best.doc_id == "doc-battery"


def test_tfidf_is_positive_only_for_matching_chunks():
    engine = make_engine()
    scores = engine.retriever.sparse.tfidf_scores(tokenize("coolant flow per module"))
    hits = [engine.retriever.sparse.chunks[i].doc_id for i in scores.nonzero()[0]]
    assert hits == ["doc-battery"]


def test_index_roundtrip(tmp_path):
    sparse = SparseIndex().build(make_chunks())
    sparse.save(tmp_path)
    loaded = SparseIndex.load(tmp_path)
    assert loaded.size == sparse.size
    assert loaded.vocab == sparse.vocab
    query = tokenize("liquid cooling")
    assert (loaded.bm25_scores(query) == sparse.bm25_scores(query)).all()


def test_query_coverage_is_zero_for_out_of_vocabulary_query():
    sparse = SparseIndex().build(make_chunks())
    coverage = sparse.query_coverage(tokenize("zebra passport"))
    assert coverage["fraction"] == 0.0


# ----------------------------------------------------------------- retrieve
def test_retrieval_finds_the_right_document():
    engine = make_engine()
    result = engine.retriever.retrieve("How is the battery cooled?", k=3)
    assert result.hits[0].chunk.doc_id == "doc-battery"
    assert 0.0 <= result.confidence <= 1.0


def test_rrf_fusion_prefers_a_chunk_ranked_high_by_both_scorers():
    engine = make_engine()
    result = engine.retriever.retrieve("onboard charger single-phase operation", k=3)
    top = result.hits[0]
    assert top.ranks.get("bm25") == 1 and top.ranks.get("tfidf") == 1
    assert top.fused_score == pytest.approx(1.0)


def test_default_guardrail_refuses_an_off_topic_question():
    engine = make_engine(guardrails=GuardrailConfig())
    answer = engine.answer("How do I renew my passport?")
    assert answer.status != STATUS_ANSWERED
    assert answer.citations == []


def test_dense_retriever_can_be_added_to_the_fusion():
    chunks = make_chunks()
    sparse = SparseIndex().build(chunks)
    dense = __import__("evkb.dense", fromlist=["DenseIndex"]).DenseIndex().build(chunks)
    retriever = HybridRetriever(sparse, dense, PERMISSIVE, use_dense=True, scorers=("bm25", "tfidf", "dense"))
    result = retriever.retrieve("liquid cooling phase change", k=3)
    assert result.hits[0].chunk.doc_id == "doc-battery"
    assert "dense" in result.hits[0].ranks


def test_hashing_vectorizer_is_normalised_and_stable():
    vectorizer = HashingVectorizer(n_features=64)
    a = vectorizer.transform("phase change material")
    b = vectorizer.transform("phase change material")
    assert a.shape == (64,)
    assert (a == b).all()
    assert abs(float((a * a).sum()) - 1.0) < 1e-5


# ------------------------------------------------------------------- answer
def test_answer_cites_only_retrieved_passages():
    engine = make_engine()
    answer = engine.answer("What does the onboard charger deliver?")
    assert answer.status == STATUS_ANSWERED
    assert answer.citations
    retrieved_ids = {hit.chunk.chunk_id for hit in engine.retriever.retrieve(answer.question, 5).hits}
    for citation in answer.citations:
        assert citation.chunk_id in retrieved_ids
        assert citation.source_url


def test_fabricated_citation_is_dropped_and_the_answer_is_refused():
    engine = make_engine(generator=FakeGenerator("Trust me, it is 22 kW [99]."))
    answer = engine.answer("What does the onboard charger deliver?")
    assert answer.status != STATUS_ANSWERED
    assert any("dropped_invalid_citations" in note for note in answer.notes)


def test_invented_number_forces_a_fallback_to_extractive():
    engine = make_engine(generator=FakeGenerator("The onboard charger delivers 350 kW [1]."))
    answer = engine.answer("What does the onboard charger deliver?")
    assert any("unsupported_numbers:350" in note for note in answer.notes)
    assert any("llm_output_discarded" in note for note in answer.notes)
    assert "350" not in answer.text


def test_empty_generator_output_is_treated_as_not_in_corpus():
    engine = make_engine(generator=FakeGenerator(""))
    answer = engine.answer("What does the onboard charger deliver?")
    assert answer.status != STATUS_ANSWERED


def test_answer_text_never_contains_a_citation_that_was_not_retrieved():
    engine = make_engine()
    answer = engine.answer("What limits thermal runaway in the pack?")
    cited = {c.id for c in answer.citations}
    assert cited
    assert all(cid in {h.rank for h in engine.retriever.retrieve(answer.question, 5).hits} for cid in cited)


# ---------------------------------------------------------------- evaluation
def test_metrics_are_computed_from_evidence_rank():
    engine = make_engine()
    questions = [
        Question(
            id="t1",
            question="What does the onboard charger deliver?",
            answerable=True,
            gold_doc="doc-charger",
            evidence="delivers 22 kW",
        ),
        Question(id="t2", question="How do I renew my passport?", answerable=False),
    ]
    results = evaluate_questions(engine, questions, k=5)
    summary = summarise(results, k=5)
    assert summary["n_answerable"] == 1
    assert summary["recall@5"] == 1.0
    assert summary["mrr"] == pytest.approx(1.0)
    assert summary["false_answers"] == 0


def test_question_loader_skips_comments(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text('# comment\n{"id":"a","question":"q","answerable":true}\n')
    from evkb.evaluate import load_questions

    questions = load_questions(path)
    assert len(questions) == 1
    assert questions[0].id == "a"


def test_answer_json_is_serialisable():
    engine = make_engine()
    payload = json.loads(json.dumps(engine.answer("What cools the battery?").to_dict()))
    assert payload["status"] in {STATUS_ANSWERED, "refused_not_covered", "refused_low_confidence", "refused_weak_support"}
