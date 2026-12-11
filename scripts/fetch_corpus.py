#!/usr/bin/env python3
"""Fetch the public corpus described in ``data/corpus_manifest.json``.

Why a fetch script instead of committed files: the corpus is other people's
work. The PDFs are arXiv copies and the articles are Wikipedia text under
CC BY-SA, so they are downloaded on your machine and kept out of version
control (see ``.gitignore``). The manifest pins the exact sources, and records
a SHA-256 for every file once fetched so a rebuild is reproducible.

Usage:
    python scripts/fetch_corpus.py                 # fetch what is missing
    python scripts/fetch_corpus.py --force         # re-download everything
    python scripts/fetch_corpus.py --update-manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "evkb-corpus/0.1 (educational portfolio project)"
WIKI_API = "https://en.wikipedia.org/w/api.php"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def _get(url: str, *, attempts: int = 3, timeout: int = 60) -> bytes:
    last_error: Exception | None = None
    for attempt in range(attempts):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            # 429 means the API is rate limiting: back off harder.
            wait = 5 * (attempt + 1) if "429" in str(exc) else 2 * (attempt + 1)
            print(f"    retry {attempt + 1}/{attempts} after {wait}s ({exc})", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"failed to fetch {url}: {last_error}")


def fetch_pdf(entry: dict, target: Path) -> None:
    # arXiv sometimes answers a throttled request with an HTML "slow down" page
    # under HTTP 200, so the payload is checked, not just the status code, and a
    # bad payload is retried with a back-off instead of failing the download.
    for attempt in range(3):
        payload = _get(entry["source_url"])
        if payload.startswith(b"%PDF"):
            target.write_bytes(payload)
            return
        wait = 5 * (attempt + 1)
        print(f"    retry {attempt + 1}/3 in {wait}s (not a PDF: throttled?)", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"{entry['doc_id']}: response is not a PDF")


def fetch_wiki(entry: dict, target: Path) -> None:
    title = entry.get("wiki_title") or entry["title"]
    url = (
        f"{WIKI_API}?action=query&prop=extracts&explaintext=1&redirects=1&format=json"
        f"&titles={urllib.parse.quote(title)}"
    )
    payload = json.loads(_get(url).decode("utf-8"))
    pages = payload.get("query", {}).get("pages", {})
    page = next(iter(pages.values()), {})
    text = page.get("extract", "")
    if not text:
        raise RuntimeError(f"{entry['doc_id']}: empty Wikipedia extract for {title!r}")
    target.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/corpus_manifest.json")
    parser.add_argument("--corpus-dir", default="data/corpus")
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    parser.add_argument("--only", default=None, help="only entries whose doc_id contains this string")
    parser.add_argument("--update-manifest", action="store_true", help="write observed SHA-256 values back")
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    corpus_dir = Path(args.corpus_dir)

    fetched = skipped = failed = 0
    for entry in manifest["documents"]:
        if args.only and args.only not in entry["doc_id"]:
            continue
        target = corpus_dir / entry["file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and not args.force:
            if entry.get("sha256") and sha256_of(target) != entry["sha256"]:
                print(f"  checksum mismatch, refetching: {entry['doc_id']}")
            else:
                skipped += 1
                continue
        print(f"  fetching {entry['doc_id']} ({entry['kind']})", flush=True)
        try:
            if entry["kind"] == "pdf":
                fetch_pdf(entry, target)
            elif entry["kind"] == "wiki":
                fetch_wiki(entry, target)
            else:
                raise RuntimeError(f"unknown kind {entry['kind']}")
        except Exception as exc:  # report and continue: one dead link is not fatal
            print(f"    FAILED: {exc}")
            failed += 1
            continue
        observed = sha256_of(target)
        if entry.get("sha256") and entry["sha256"] != observed:
            print(f"    note: content changed since the manifest was pinned ({entry['doc_id']})")
        entry["sha256"] = observed
        fetched += 1
        time.sleep(0.5)  # be polite to the APIs

    if args.update_manifest:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"updated {manifest_path}")

    total_bytes = sum(p.stat().st_size for p in corpus_dir.rglob("*") if p.is_file())
    print(f"\nfetched={fetched} skipped={skipped} failed={failed} corpus_size={total_bytes / 1e6:.1f} MB")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
