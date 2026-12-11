# Everything here works on a CPU-only machine with no API key.
PYTHON ?= python3
export PYTHONPATH := src

.PHONY: help corpus build test eval calibrate ask stats clean

help:
	@echo "make corpus     fetch the public document set (~27 MB, needs network)"
	@echo "make build      ingest the corpus and write data/index/"
	@echo "make test       run the test suite"
	@echo "make eval       run the evaluation set and print the results table"
	@echo "make ask Q=...  ask a question"

corpus:
	$(PYTHON) scripts/fetch_corpus.py

build:
	$(PYTHON) -m evkb build

test:
	$(PYTHON) -m pytest

calibrate:
	$(PYTHON) -m evkb calibrate

eval:
	$(PYTHON) -m evkb eval --questions eval/questions.jsonl

ask:
	@if [ -z "$(Q)" ]; then echo 'usage: make ask Q="your question"'; exit 1; fi
	$(PYTHON) -m evkb ask "$(Q)"

stats:
	$(PYTHON) -m evkb stats

clean:
	rm -rf data/index .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
