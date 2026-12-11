# EV Hardware Knowledge Base (RAG)

![The CLI answering with citations, then refusing an out-of-scope question](docs/demo.png)

[![CI](https://github.com/maharshibandari/rag-ev-hardware-knowledge-base/actions/workflows/ci.yml/badge.svg)](https://github.com/maharshibandari/rag-ev-hardware-knowledge-base/actions/workflows/ci.yml) ![MIT licence](https://img.shields.io/badge/license-MIT-blue) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

| | |
| --- | --- |
| **What it is** | Retrieval-augmented question answering over 25 public EV charging hardware documents, with a citation for every sentence and an explicit refusal when the documents do not cover the question. |
| **Headline result** | Recall@1 0.441, recall@5 0.853, MRR 0.714, citation accuracy 0.765; refusal accuracy 0.875 on 8 unanswerable questions with zero false refusals on 34 answerable ones. |
| **Stack** | Python 3.10+, numpy and pypdf. CPU only, no GPU, no API key, no model download. |
| **Tests** | 35 pytest tests; GitHub Actions CI runs them without network or corpus. |
| **Where to start** | [How to run it](#how-to-run-it) - fetch the corpus, build the index, ask a question. |


A retrieval-augmented question answering system over 25 public documents about
EV charging hardware: connectors and charging standards, on-board chargers, DC
fast charging stations, battery management systems, thermal management, power
electronics and wireless charging.

Ask a question, get an answer built from the documents with a citation for
every sentence, or an explicit refusal when the documents do not cover it.

Runs on a CPU, with no GPU, no API key and no model download. Peak memory while
building the index on a 2 GB machine: **191 MB**. Query latency: **2.1 ms median**.

---

## The problem

EV charging hardware documentation is spread across standards bodies, national
lab reports, papers and encyclopaedias, and the same question has different
answers depending on which connector generation or region you are reading
about. Keyword search returns passages; a chatbot returns confident prose with
no source. This project aims at the middle: answers that quote the document,
say where in the document, and decline when the document set does not contain
the answer.

## The corpus

25 documents, 381 citable units (pages or sections), 930 chunks, fetched by
`scripts/fetch_corpus.py` and never committed (see [Licensing](#licensing)):

| # | Document | Source | Type |
|---|----------|--------|------|
| 1 | Combined Charging System | Wikipedia | article |
| 2 | SAE J1772 | Wikipedia | article |
| 3 | CHAdeMO | Wikipedia | article |
| 4 | Type 2 connector | Wikipedia | article |
| 5 | North American Charging Standard | Wikipedia | article |
| 6 | Charging station | Wikipedia | article |
| 7 | Battery management system | Wikipedia | article |
| 8 | Electric vehicle battery | Wikipedia | article |
| 9 | Lithium-ion battery | Wikipedia | article |
| 10 | Traction motor | Wikipedia | article |
| 11 | Power inverter | Wikipedia | article |
| 12 | Wireless power transfer | Wikipedia | article |
| 13 | Vehicle-to-grid | Wikipedia | article |
| 14 | Electric car | Wikipedia | article |
| 15 | Dual-mode EV on-board charger with active power decoupling | arXiv 2609.00822 | paper, 7 pp |
| 16 | Modulation strategy for bidirectional onboard and wireless charging | arXiv 2611.16950 | paper, 7 pp |
| 17 | Grid-connected DC fast charging station design | arXiv 2505.21648 | paper, 5 pp |
| 18 | Battery management system design for residential applications | arXiv 2201.11346 | paper, 6 pp |
| 19 | Control and estimation for battery management systems | arXiv 2507.21300 | paper, 8 pp |
| 20 | Neuromorphic BMS with spiking state-of-charge core | arXiv 2609.13506 | paper, 11 pp |
| 21 | Compact hybrid battery thermal management system | arXiv 2412.00999 | paper, 22 pp |
| 22 | Optimal battery thermal management with degradation minimisation | arXiv 2308.03056 | paper, 20 pp |
| 23 | GaN multilevel H-bridge inverter for wireless power transfer | arXiv 2405.11131 | paper, 5 pp |
| 24 | QEVSEC: dynamic wireless power transfer secure charging | arXiv 2205.10292 | paper, 6 pp |
| 25 | Vehicle electrification solutions: review and open challenges | arXiv 2208.07986 | paper, 15 pp |

Total: 112 PDF pages plus about 360 KB of article text. Every source URL and
a SHA-256 for each file is pinned in `data/corpus_manifest.json`.

## How it works

```
PDFs ─────► pypdf ─────► page text ─┐
                                    ├─► sentence-aware chunking ─► BM25 index ─┐
articles ─► section split ──────────┘      (170 words, 45 overlap)            │
                                                    └──────────► TF-IDF ──────┴─► RRF fusion
                                                                                  │
                                                          confidence + scope ─────┤
                                                                                  ▼
                                                                   answer with citations
                                                                   or an explicit refusal
```

1. **Ingestion** (`extract.py`). PDF pages are extracted one page at a time;
   running headers/footers are dropped, the title/author block on page 1 is cut
   at "Abstract", and the reference list is trimmed when its heading falls in
   the last 40% of the document. Wikipedia text is split on section headings.
   Every unit keeps a human-readable locator ("p. 7", "section: Safety"), which
   is what makes a precise citation possible.
2. **Chunking** (`chunk.py`). Sentence-aware windows of about 170 words with
   45 words of overlap. A chunk never crosses a page or section boundary, so
   the cited page is always the page the quote came from. Sentences longer than
   a whole window (tables, unpunctuated PDF text) are hard-split.
3. **Index** (`index.py`). One inverted postings list serves two scorers:
   Okapi BM25 (k1=1.2, b=0.75) and sublinear TF-IDF with cosine similarity.
   Written by hand in NumPy: no Elasticsearch, no scikit-learn.
4. **Retrieval** (`retrieve.py`). **BM25 is the default.** The TF-IDF ranker is
   available and the two can be fused with Reciprocal Rank Fusion (k=60) via
   `--scorers bm25,tfidf`. The ablation below is why BM25 leads.
5. **Guardrails**. A confidence blend, a vocabulary-reach check, an answer-type
   check and citation validation, described in the next section.
6. **Answering** (`answer.py`, `llm.py`). The default generator is extractive:
   it scores sentences by IDF-weighted query overlap, weights them by the rank
   of the passage they came from, and quotes the best two or three, each with a
   citation marker. A hosted model can be plugged in behind the same interface
   (see [Optional LLM](#optional-llm)).

### Why BM25 is the default

On this corpus BM25 beat the hybrid on every ranking metric, so the default
follows the measurement rather than the other way round. The hybrid stays in
the codebase behind a flag, and the ablation table is below. A more elaborate
method that loses is worth reporting, not shipping as the default.

### Guardrails that do something

| Guardrail | What it prevents | Where |
|-----------|------------------|-------|
| Refuse below calibrated confidence | answering from a weak match | `retrieve.should_refuse` |
| Refuse when the query shares too little vocabulary with the corpus | answering questions the corpus is silent on | same |
| **Refuse when the question names entities the corpus has never seen** | "population of Hyderabad", "warranty for the MG ZS EV" | `scope.check_vocabulary` |
| **Refuse when the answer has no value of the asked-for shape** | "what is the price" answered with a kW rating | `scope.check_answer_type` |
| Citations resolved against retrieved passages only | citing a document that was never searched | `answer.build_answer` |
| Unknown citation ids dropped; no valid citation means refusal | fabricated references | same |
| Every number in the answer must appear in a cited passage | invented spec values such as a 350 kW rating | `llm.unsupported_numbers` |
| Answer must cover the question's terms | showing an unrelated quote as an answer | `answer._answer_term_coverage` |
| Hosted-model text discarded on any unsupported number | model drifting off the passages | `answer.build_answer` |

All of these are unit-tested, including the fabricated-citation and
invented-number paths, using a stub generator instead of a live model.

### Out-of-scope detection

A confidence threshold cannot separate "what is the price of a Tesla Model 3 in
India" from a real question, because every word of it appears somewhere in the
corpus. `scope.py` adds two checks that can:

1. **Vocabulary reach.** Share of the question's IDF mass carried by terms the
   corpus has never indexed, counting spelling variants and compound parts as
   known. Threshold fitted on the dev split only.
2. **Answer type.** A small cue lexicon maps "price", "warranty", "pressure",
   "percentage", "temperature", "when did" and "how many" to the shape a real
   answer would take (a currency, a duration, a pressure unit, a percent sign,
   a temperature, a year, a number). If the sentence we would quote contains no
   value of that shape, the corpus does not answer the question.

Both checks fail closed: they can only turn an answer into a refusal.

## How to run it

```bash
git clone https://github.com/maharshibandari/rag-ev-hardware-knowledge-base
cd rag-ev-hardware-knowledge-base
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt   # runtime deps plus pytest, for `make test`

make corpus     # download the 25 public documents (~27 MB, needs network)
make build      # ingest and index: ~16 s, ~190 MB peak RSS
make test       # 35 tests, ~1 s, no corpus needed

make ask Q="How does the control pilot signal work?"
python -m evkb search "phase change material thermal runaway" -k 5
python -m evkb calibrate     # fits refusal thresholds on the dev split
python -m evkb eval --questions eval/questions.jsonl
python -m evkb --scorers bm25,tfidf eval --questions eval/questions.jsonl  # the hybrid
```

Point it at your own documents by adding entries to
`data/corpus_manifest.json` (`kind: "pdf"` or `"wiki"`), or call
`evkb.chunk_documents` / `evkb.index.SparseIndex` directly from Python.

`evkb ask` exits 0 when it answered and 2 when it refused, so it composes in
shell scripts.

## Results

Measured with `python -m evkb eval --questions eval/questions.jsonl`: 34
answerable questions and 8 unanswerable ones. "Evidence passage" means the chunk
that contains the specific fact the question asks for. Thresholds were fitted on
a separate 13-question dev split and then applied unchanged.

| Metric | Default (BM25 + scope checks) |
|--------|-------------------------------|
| Recall@1 (evidence passage) | 0.441 |
| Recall@3 | 0.765 |
| Recall@5 | 0.853 |
| MRR (first evidence passage) | 0.714 |
| Gold-document hit rate @5 | 0.971 |
| Citation accuracy (evidence among cited passages) | 0.765 |
| Top citation contains the evidence | 0.441 |
| Answer text contains the evidence sentence | 0.676 |
| Answered rate on answerable questions | **1.000** (0 false refusals) |
| Refusal accuracy on unanswerable questions | **0.875** (1 of 8 answered anyway) |
| Latency p50 / p95 | 2.1 ms / 2.4 ms |

### What the scope checks add

Same retriever, same thresholds, the two scope rules switched off and on. The
retrieval metrics do not move, which is the point: the scope rules can only
turn an answer into a refusal.

| Retrieval | Scope checks | Recall@1 | Citation accuracy | Refusal accuracy | False answers | False refusals |
|-----------|--------------|----------|-------------------|------------------|---------------|----------------|
| BM25 (default) | off | 0.441 | 0.765 | 0.250 | 6 | 0 |
| BM25 (default) | **on** | 0.441 | 0.765 | **0.875** | **1** | 0 |
| Hybrid BM25 + TF-IDF | off | 0.382 | 0.706 | 0.250 | 6 | 0 |
| Hybrid BM25 + TF-IDF | **on** | 0.382 | 0.706 | **0.875** | **1** | 0 |

Confidence alone refuses 2 of the 8 out-of-scope questions. The vocabulary-reach
and answer-type rules take that to 7 of 8, and neither rule refuses a question
the corpus answers. The one that still gets through is "which EV charging
network has the largest market share in Europe": the quoted sentence happens to
contain a percentage, so the answer-type check passes it.

### Ablation

Same questions, same thresholds, only the retrieval changes:

| Retrieval | Recall@1 | Recall@5 | MRR | Citation accuracy | Refusal accuracy | False answers | False refusals |
|-----------|----------|----------|-----|-------------------|------------------|---------------|----------------|
| BM25 (default) | **0.441** | 0.853 | **0.714** | **0.765** | 0.875 | 1 | 0 |
| TF-IDF only | 0.353 | 0.824 | 0.638 | 0.676 | 0.875 | 1 | 2 |
| Hybrid BM25 + TF-IDF | 0.382 | 0.853 | 0.663 | 0.706 | 0.875 | 1 | 0 |
| Hybrid + hashed n-gram vectors | 0.353 | 0.706 | 0.664 | 0.529 | 1.000 | 0 | 2 |

BM25 alone wins on ranking. The hybrid loses recall@1 because RRF demotes a
chunk BM25 ranks first whenever TF-IDF disagrees, and at 930 chunks over a
narrow technical vocabulary the two rankers mostly duplicate each other. The
hashed n-gram retriever is the interesting row: its refusal accuracy is perfect
because worse retrieval lowers confidence, so it refuses more of everything,
including two answerable questions. A guardrail that looks better because the
retriever got worse is not a better guardrail.

## What the numbers do not say

* **Retrieval recall is not answer quality.** Recall@5 of 0.853 means the right
  passage is usually retrieved. It does not mean the quoted sentence is the best
  answer, and the extractive answer often quotes two sentences where one would
  do. The demo image shows this: the CHAdeMO answer is correct and cited, and
  its second and third sentences add context nobody asked for.
* **Five of the 34 answerable questions use deliberately generic evidence
  strings** (for example "battery management system" for a paper whose subject
  that is), which makes those questions easier than the rest. The metrics are
  inflated by that, by an amount I have not separated out.
* **The dev split is 13 questions and two thresholds are fitted on it.** Dev
  predicted a 0.80 out-of-scope refusal rate and a 0.875 accept rate; the eval
  set delivered 0.875 and 1.000. Those numbers agreeing this time is partly
  luck with a split that small.

### Disclosed: two changes made after looking at eval failures

Both are rule corrections, not threshold changes, and the thresholds were refit
on the dev split afterwards. Neither fix used eval data to set a value.

1. The date cue `when` fired on causal clauses, so "what happens when the
   release button is pressed" was refused as a date question. Cues are now
   "when did / was / were / will".
2. `optimised` in a question counted as an unknown entity because the corpus
   writes `optimized`. Tokens now index `-ise/-isation` variants of
   `-ize/-ization`, so either spelling matches.

## What it does not do

* **One out-of-scope question in eight still gets an answer.** The answer-type
  check only knows the value shapes in its cue lexicon; a question whose
  attribute happens to appear incidentally in a retrieved sentence slips
  through. A trained scope classifier, or a model judging whether a passage
  answers the question, is the real fix.
* **The scope checks are rules, not a classifier.** No training data, no
  learning. They are inspectable and cheap, and they will miss attribute types
  nobody wrote a cue for.
* **No OCR.** Scanned PDFs with no text layer ingest as empty pages and are
  skipped silently.
* **Table and figure text is noisy.** pypdf flattens tables into word soup; some
  of the six retrieval misses are facts that live in tables.
* **Answers are quotations, not synthesis.** The default generator stitches two
  or three sentences from the documents. It will not combine facts across two
  documents into one sentence, and it will not explain.
* **Quoted text keeps the source's own bracketed reference numbers** ("[11]" in
  a paper). The citation parser may report those as dropped invalid citations.
  It never produces a false citation, but the note is noise.
* **English only**, and tuned for this corpus size. The confidence blend and the
  rare-term cutoff (`df <= 4`) are calibrated to ~1k chunks; at 100k chunks they
  need re-tuning.
* **The reference-trimming and front-matter heuristics are crude.** They cut at
  the word "Abstract" on page 1 and at a "References" heading in the last 40% of
  the document. A paper with an unusual layout loses a page or keeps its
  bibliography.
* **No learned embedding model ships here.** The hashed n-gram retriever is not
  a learned embedding and performs worse than BM25 on this data. Real dense
  retrieval is an interface, not a delivered feature.

## Optional LLM

The pipeline is complete without a model. To route answer generation through an
OpenAI-compatible endpoint:

```bash
export EVKB_LLM_BASE_URL=https://api.openai.com/v1
export EVKB_LLM_API_KEY=sk-...
export EVKB_LLM_MODEL=gpt-4o-mini
evkb ask "How does CCS basic signaling work?" --generator llm
```

The model is given only the retrieved passages and is told to answer from them
or reply `NOT_IN_CORPUS`. Its output is then checked like any other generator's:
citations must resolve to retrieved passages, and every number must appear in a
cited passage, or the text is thrown away and the extractive answer is used
instead. **This path has no automated test against a live model** (no key in
CI); the validation logic around it is tested with a stub generator.

## Layout

```
src/evkb/
  text.py       normalisation, tokenisation (incl. spelling variants), sentences
  extract.py    PDF and article ingestion into citable units
  chunk.py      sentence-aware chunking with overlap
  index.py      BM25 + TF-IDF over one inverted index, save/load
  dense.py      hashed n-gram vectors (optional third signal)
  retrieve.py   ranking, optional RRF fusion, confidence, refusal guardrail
  scope.py      out-of-scope detection: vocabulary reach and answer types
  answer.py     answer assembly and citation validation
  llm.py        generator interface, extractive default, hosted model
  evaluate.py   metrics, markdown tables, threshold calibration
  cli.py        build / ask / search / stats / calibrate / eval
tests/          35 tests, synthetic corpus, no network
eval/           dev and eval question sets, results
docs/           architecture notes, demo image
scripts/        corpus fetch, index build, demo renderer
.github/        CI: tests without network; corpus + index + eval run from the
                manual corpus-eval workflow, because public endpoints throttle CI IPs
```

## Licensing

Code: MIT (see `LICENSE`). Documents: not covered by that licence and not
committed. The arXiv papers remain the copyright of their authors; the
Wikipedia text is CC BY-SA 4.0. `scripts/fetch_corpus.py` downloads them from
their original sources and the manifest records each licence.
