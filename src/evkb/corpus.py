"""Corpus manifest handling and document loading."""

from __future__ import annotations

import json
from pathlib import Path

from .extract import Document, extract_document

DEFAULT_CORPUS_DIR = Path("data/corpus")
DEFAULT_MANIFEST = Path("data/corpus_manifest.json")


def load_manifest(path: Path | str = DEFAULT_MANIFEST) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"manifest not found: {path}. Run from the repository root or pass --manifest."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_documents(
    corpus_dir: Path | str = DEFAULT_CORPUS_DIR,
    manifest_path: Path | str = DEFAULT_MANIFEST,
) -> list[Document]:
    manifest = load_manifest(manifest_path)
    corpus_dir = Path(corpus_dir)
    docs: list[Document] = []
    for entry in manifest["documents"]:
        doc = extract_document(entry, corpus_dir)
        if not doc.units:
            continue
        docs.append(doc)
    return docs
