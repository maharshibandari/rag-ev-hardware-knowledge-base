# Architecture notes

## Why a hand-written index

BM25 and TF-IDF are a few dozen lines of NumPy each and share one inverted
postings list. That keeps the dependency list at `numpy` + `pypdf`, the index at
2 MB on disk, and the whole thing inspectable. Elasticsearch or a vector store
would add an operational surface that buys nothing at 930 chunks.

## Why RRF for fusion

BM25 scores are unbounded and corpus-dependent; cosine similarities are in
[0, 1]. Normalising per query makes fusion unstable when the top score is an
outlier. Reciprocal Rank Fusion only uses ranks, so it needs no calibration.
The ablation in the README shows it did not help here, which is a fact about a
small, lexically repetitive corpus rather than about RRF.

## Confidence

    confidence = 0.40 * top_match
               + 0.25 * corpus_coverage
               + 0.20 * rare_match
               + 0.15 * separation

* `top_match` - IDF mass of the query found in the best chunk
* `corpus_coverage` - IDF mass of the query that exists in the corpus at all
* `rare_match` - 1.0 if a query term with document frequency <= 4 matched
* `separation` - relative gap between the top two fused scores

The weights are hand-set; only the refusal threshold is fitted, on the dev
split. The blend is a heuristic and the README says so.

## Citation validation

`answer.build_answer` is the only place that can emit citations. It resolves
citation ids against the passages that were handed to the generator, so a
generator that invents `[9]` cannot produce a citation. Numbers are checked
against the cited passages' text; an unsupported number discards the whole
generated answer when the generator is a hosted model.

## Extending

* New source format: add an extractor returning `list[Unit]` and a `kind` in
  the manifest.
* New retriever: implement `scores(query) -> np.ndarray` (see `dense.py`) and
  add it to the `scorers` tuple; fusion picks it up.
* Real dense retrieval: wrap a sentence-transformers model in that same
  interface. It is deliberately not a dependency here.

## Out-of-scope detection

Two rules, both fail-closed, neither fitted to the eval set:

1. `ScopeChecker.check_vocabulary` - the share of a question's IDF mass carried
   by terms the index has never seen. Spelling variants and compound parts
   count as known, so "optimised" is not an unknown entity when the corpus
   writes "optimized". The threshold is fitted on the dev split.
2. `ScopeChecker.check_answer_type` - a cue lexicon maps an attribute request
   (price, warranty, pressure, percentage, temperature, date, count) to the
   shape a real answer takes, and the quoted sentence must contain one.

Both can only convert an answer into a refusal. `answer.build_answer` runs the
vocabulary check before generation and the answer-type check after, so a
generator never sees a question the corpus cannot support, and no generator can
override a refusal.
