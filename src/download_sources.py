"""Step 2 — Fetch source documents.

Downloads a few free, copyright-clear diabetic-retinopathy papers from arXiv
into the data/ folder. arXiv PDFs are openly available, so there are no
licensing issues for a portfolio demo.

Usage:
    python -m src.download_sources                  # download the defaults
    python -m src.download_sources 2401.12345 ...   # add your own arXiv IDs
    python -m src.download_sources --url https://example.com/paper.pdf

Any URL that fails (404, network error) is skipped with a warning — the
script still succeeds as long as at least one document downloads.
"""
from __future__ import annotations

import sys
import ssl
import argparse
import urllib.request
from pathlib import Path

from src.config import DATA_DIR

# Build an SSL context that uses a known-good certificate bundle. On Windows,
# Python often can't find the OS root certificates, causing
# "CERTIFICATE_VERIFY_FAILED". The certifi package (installed as a dependency)
# ships a trusted CA bundle that fixes this.
try:
    import certifi
    SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except Exception:  # noqa: BLE001 - fall back to the default context
    SSL_CONTEXT = ssl.create_default_context()

# Curated default sources: arXiv papers on diabetic retinopathy.
# (arXiv_id, human-readable filename)
DEFAULT_ARXIV_IDS = [
    ("1905.07203", "transfer_learning_dr_small_dataset.pdf"),
    ("2103.00415", "dr_detection_deep_learning_review.pdf"),
    ("2004.11546", "dr_grading_cnn.pdf"),
]

ARXIV_PDF_URL = "https://arxiv.org/pdf/{arxiv_id}"

# A realistic User-Agent avoids some servers rejecting the request.
HEADERS = {"User-Agent": "Mozilla/5.0 (Medical-RAG-Chatbot source fetcher)"}


def download(url: str, dest: Path) -> bool:
    """Download a single URL to dest. Returns True on success."""
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"  [skip] already have {dest.name}")
        return True
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=60, context=SSL_CONTEXT) as resp:
            data = resp.read()
        # A real PDF starts with the bytes "%PDF".
        if not data.startswith(b"%PDF"):
            print(f"  [warn] {url} did not return a PDF — skipping")
            return False
        dest.write_bytes(data)
        print(f"  [ok]   {dest.name}  ({len(data) // 1024} KB)")
        return True
    except Exception as exc:  # noqa: BLE001 - best-effort fetcher
        print(f"  [warn] could not download {url}: {exc}")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Download source PDFs into data/")
    parser.add_argument("arxiv_ids", nargs="*", help="extra arXiv IDs to fetch")
    parser.add_argument("--url", action="append", default=[],
                        help="arbitrary PDF URL(s) to fetch")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Saving documents to: {DATA_DIR}")

    jobs: list[tuple[str, Path]] = []
    for arxiv_id, fname in DEFAULT_ARXIV_IDS:
        jobs.append((ARXIV_PDF_URL.format(arxiv_id=arxiv_id), DATA_DIR / fname))
    for arxiv_id in args.arxiv_ids:
        jobs.append((ARXIV_PDF_URL.format(arxiv_id=arxiv_id),
                     DATA_DIR / f"arxiv_{arxiv_id}.pdf"))
    for url in args.url:
        jobs.append((url, DATA_DIR / Path(url).name))

    successes = sum(download(url, dest) for url, dest in jobs)

    print(f"\nDownloaded {successes}/{len(jobs)} documents.")
    if successes == 0:
        print("No documents downloaded. Check your internet connection, or add "
              "your own PDFs to the data/ folder manually.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
