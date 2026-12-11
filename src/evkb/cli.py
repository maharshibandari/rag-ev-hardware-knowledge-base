"""Command line interface: build, ask, search, stats, calibrate, eval."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

from .answer import AnswerEngine
from .chunk import chunk_documents
from .corpus import DEFAULT_CORPUS_DIR, DEFAULT_MANIFEST, load_documents
from .dense import DenseIndex
from .evaluate import (
    calibrate,
    evaluate_questions,
    format_markdown,
    load_questions,
    summarise,
)
from .index import SparseIndex
from .llm import build_generator
from .retrieve import GuardrailConfig, HybridRetriever
from .scope import ScopeChecker, ScopeConfig

DEFAULT_INDEX_DIR = Path("data/index")
DEFAULT_THRESHOLDS = Path("data/thresholds.json")


def _peak_rss_mb() -> float:
    # ru_maxrss is KiB on Linux, bytes on macOS.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / 1024.0 if sys.platform != "darwin" else value / (1024.0 * 1024.0)


def _load_guardrails(path: Path) -> GuardrailConfig:
    if path.exists():
        return GuardrailConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
    return GuardrailConfig()


def _load_scope(path: Path) -> ScopeConfig:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return ScopeConfig.from_dict(data.get("scope", data))
    return ScopeConfig()


def cmd_build(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    docs = load_documents(args.corpus_dir, args.manifest)
    chunks = chunk_documents(docs, target_words=args.chunk_words, overlap_words=args.overlap)
    sparse = SparseIndex().build(chunks)
    index_dir = Path(args.index_dir)
    sparse.save(index_dir)
    if not args.no_dense:
        DenseIndex().build(chunks).save(index_dir)
    elapsed = time.perf_counter() - started
    stats = {
        "documents": len(docs),
        "pages_or_sections": sum(len(d.units) for d in docs),
        "chunks": len(chunks),
        "vocabulary": sparse.n_terms,
        "avg_chunk_words": round(sum(c.n_words for c in chunks) / max(len(chunks), 1), 1),
        "build_seconds": round(elapsed, 2),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "index_dir": str(index_dir),
    }
    (index_dir / "build_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


def _scorers(args: argparse.Namespace) -> tuple[str, ...]:
    return tuple(part.strip() for part in str(args.scorers).split(",") if part.strip())


def _engine(args: argparse.Namespace) -> AnswerEngine:
    guardrails = _load_guardrails(Path(args.thresholds))
    retriever = HybridRetriever.load(
        args.index_dir, guardrails, use_dense=args.dense, scorers=_scorers(args)
    )
    generator = build_generator(args.generator, idf_lookup=retriever.sparse.term_idf)
    return AnswerEngine(
        retriever, generator, guardrails, k=args.k, scope=ScopeChecker(retriever.sparse, _load_scope(Path(args.thresholds)))
    )


def cmd_ask(args: argparse.Namespace) -> int:
    engine = _engine(args)
    answer = engine.answer(args.question, k=args.k)
    if args.json:
        print(json.dumps(answer.to_dict(), indent=2))
    else:
        print(answer.render())
        if args.show_passages:
            print("\nRetrieved passages")
            for hit in answer.passages:
                print(f"  [{hit['order'] if 'order' in hit else ''}] {hit['doc_title']} - {hit['unit_label']} "
                      f"(fused={hit['fused_score']:.3f})\n      {hit['text'][:240]}...")
    return 0 if answer.answered else 2


def cmd_search(args: argparse.Namespace) -> int:
    guardrails = _load_guardrails(Path(args.thresholds))
    retriever = HybridRetriever.load(
        args.index_dir, guardrails, use_dense=args.dense, scorers=_scorers(args)
    )
    result = retriever.retrieve(args.query, args.k)
    if args.json:
        print(json.dumps(
            {
                "query": result.query,
                "confidence": result.confidence,
                "signals": result.signals,
                "hits": [
                    {
                        "rank": hit.rank,
                        "fused_score": round(hit.fused_score, 4),
                        "doc_id": hit.chunk.doc_id,
                        "doc_title": hit.chunk.doc_title,
                        "unit_label": hit.chunk.unit_label,
                        "chunk_id": hit.chunk.chunk_id,
                        "text": hit.chunk.text,
                    }
                    for hit in result.hits
                ],
            },
            indent=2,
        ))
    else:
        print(f"query: {result.query}")
        print(f"confidence: {result.confidence:.2f}  " + " ".join(f"{k}={v}" for k, v in result.signals.items() if k != "confidence"))
        for hit in result.hits:
            print(f"\n[{hit.rank}] {hit.chunk.doc_title} - {hit.chunk.unit_label}  fused={hit.fused_score:.3f}")
            print("    " + hit.chunk.text[:400].replace("\n", " ") + "...")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    index_dir = Path(args.index_dir)
    stats = json.loads((index_dir / "build_stats.json").read_text(encoding="utf-8"))
    sparse = SparseIndex.load(index_dir)
    docs: dict[str, int] = {}
    for chunk in sparse.chunks:
        docs[chunk.doc_id] = docs.get(chunk.doc_id, 0) + 1
    print(json.dumps({"build": stats, "chunks_per_document": docs}, indent=2))
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    guardrails = GuardrailConfig()  # start from defaults, fit only the thresholds
    retriever = HybridRetriever.load(args.index_dir, guardrails, use_dense=args.dense)
    engine = AnswerEngine(
        retriever,
        build_generator("extractive", idf_lookup=retriever.sparse.term_idf),
        guardrails,
        k=args.k,
        scope=ScopeChecker(retriever.sparse, ScopeConfig()),
    )
    questions = load_questions(args.questions)
    best = calibrate(engine, questions)
    guardrails.min_confidence = best["min_confidence"]
    engine.scope.config.max_oov_idf_fraction = best["max_oov_idf_fraction"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = guardrails.to_dict() | {"scope": engine.scope.config.to_dict(), "_calibration": best}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(best, indent=2))
    print(f"wrote {out}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    engine = _engine(args)
    questions = load_questions(args.questions)
    if args.split and args.split != "all":
        questions = [q for q in questions if (q.note or "").startswith(args.split)]
    results = evaluate_questions(engine, questions, k=args.k)
    summary = summarise(results, k=args.k)
    if args.json:
        print(json.dumps(
            {
                "summary": summary,
                "results": [
                    {
                        "id": r.question.id,
                        "question": r.question.question,
                        "answerable": r.question.answerable,
                        "status": r.status,
                        "confidence": round(r.confidence, 4),
                        "evidence_rank": r.evidence_rank,
                        "doc_rank": r.doc_rank,
                        "citation_correct": r.citation_correct,
                        "citation_top_correct": r.citation_top_correct,
                        "notes": r.notes,
                    }
                    for r in results
                ],
            },
            indent=2,
        ))
    else:
        print(format_markdown(summary, title=args.title))
        if args.verbose:
            print("\nPer question:")
            for r in results:
                print(f"  {r.question.id:8s} {r.status:24s} conf={r.confidence:.2f} "
                      f"ev_rank={r.evidence_rank} doc_rank={r.doc_rank}")
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evkb", description="EV hardware knowledge base over public documents.")
    parser.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR))
    parser.add_argument("--thresholds", default=str(DEFAULT_THRESHOLDS))
    parser.add_argument("--dense", action="store_true", help="add the hashed n-gram retriever to the fusion")
    parser.add_argument(
        "--scorers",
        default="bm25",
        help="comma-separated rankers to fuse: bm25 (default), tfidf, dense; "
             "e.g. --scorers bm25,tfidf for the hybrid",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="ingest the corpus and write the index")
    build.add_argument("--corpus-dir", default=str(DEFAULT_CORPUS_DIR))
    build.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    build.add_argument("--chunk-words", type=int, default=170)
    build.add_argument("--overlap", type=int, default=45)
    build.add_argument("--no-dense", action="store_true")
    build.set_defaults(func=cmd_build)

    ask = sub.add_parser("ask", help="answer a question with citations")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=5)
    ask.add_argument("--generator", default="extractive", choices=["extractive", "llm"])
    ask.add_argument("--json", action="store_true")
    ask.add_argument("--show-passages", action="store_true")
    ask.set_defaults(func=cmd_ask)

    search = sub.add_parser("search", help="retrieval only, no answer")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--json", action="store_true")
    search.set_defaults(func=cmd_search)

    stats = sub.add_parser("stats", help="index statistics")
    stats.set_defaults(func=cmd_stats)

    cal = sub.add_parser("calibrate", help="tune the refusal threshold on the dev split")
    cal.add_argument("--questions", default="eval/dev_questions.jsonl")
    cal.add_argument("-k", type=int, default=5)
    cal.add_argument("--out", default=str(DEFAULT_THRESHOLDS))
    cal.set_defaults(func=cmd_calibrate)

    ev = sub.add_parser("eval", help="run the evaluation set")
    ev.add_argument("--questions", default="eval/questions.jsonl")
    ev.add_argument("-k", type=int, default=5)
    ev.add_argument("--generator", default="extractive", choices=["extractive", "llm"])
    ev.add_argument("--split", default=None, help="filter by note prefix, e.g. 'dev'")
    ev.add_argument("--title", default="Evaluation")
    ev.add_argument("--json", action="store_true")
    ev.add_argument("--verbose", action="store_true")
    ev.add_argument("--out", default=None)
    ev.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
