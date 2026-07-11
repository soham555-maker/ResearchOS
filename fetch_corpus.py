"""
Download the corpus PDFs named in corpus_manifest.json into corpus/pdfs/.

Design goals, in order of importance:

  * RESUMABLE. corpus/pdfs/ is gitignored, so a fresh clone has none of these
    files, and pulling ~30 papers takes real wall-clock time. We skip any PDF
    already on disk, so re-running after a network blip only fetches what's
    missing instead of starting over.

  * RESILIENT. One bad arXiv ID (typo, withdrawn paper, transient 404) must not
    abort the whole batch. Each download is wrapped; failures are logged and the
    run continues, then summarized at the end so you can fix the manifest and
    re-run (which resumes).

  * POLITE. arXiv is a free public service. We pause a few seconds between
    downloads and send a real User-Agent, rather than hammering it. (No delay is
    added when a file is skipped -- politeness only matters for real requests.)

  * HONEST ABOUT SUCCESS. arXiv sometimes returns a 200 HTML error page instead
    of the PDF. We verify the magic bytes ("%PDF") before saving, so a saved file
    is always a real PDF, never a disguised error page.

PDFs are named <arxiv_id>.pdf, so the filename already encodes the paper's
identity -- build_index.py maps each file straight back to its manifest entry.

Usage:
    python fetch_corpus.py
"""

import json
import os
import time
import urllib.request
import urllib.error

MANIFEST_PATH = "corpus_manifest.json"
PDF_DIR = os.path.join("corpus", "pdfs")

# Seconds to wait between real downloads. arXiv asks callers not to hammer it;
# a few seconds is the conventional courtesy for bulk fetches.
DELAY_SECONDS = 3

# arXiv can 403 requests with a default/empty User-Agent, so identify ourselves.
USER_AGENT = "ResearchOS-corpus-fetcher/1.0 (academic project; contact via repo)"

DOWNLOAD_TIMEOUT = 60  # seconds per request


def pdf_url(arxiv_id):
    """arXiv serves PDFs at a predictable, auth-free URL."""
    return f"https://arxiv.org/pdf/{arxiv_id}.pdf"


def target_path(arxiv_id):
    """Local path for a paper's PDF, named by its arXiv ID."""
    return os.path.join(PDF_DIR, f"{arxiv_id}.pdf")


def download_pdf(arxiv_id):
    """
    Fetch one paper's PDF into memory, verify it's actually a PDF, and write it.
    Returns True on success. Raises on network error or a non-PDF response so the
    caller can log it and move on.
    """
    request = urllib.request.Request(pdf_url(arxiv_id), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:
        content = response.read()

    # Guard against a 200-but-HTML error page masquerading as the PDF.
    if not content.startswith(b"%PDF"):
        raise ValueError("response was not a PDF (arXiv may have returned an error page)")

    # Write to a temp file then rename, so an interrupted write never leaves a
    # half-downloaded file that the resumable check would wrongly treat as "done".
    path = target_path(arxiv_id)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(content)
    os.replace(tmp, path)
    return True


def main():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    os.makedirs(PDF_DIR, exist_ok=True)

    downloaded, skipped, failed = 0, 0, []

    for i, entry in enumerate(manifest, start=1):
        arxiv_id = entry["arxiv_id"]
        title = entry.get("title", "")
        path = target_path(arxiv_id)

        # Resumable: an existing non-empty file is treated as already done.
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print(f"[{i}/{len(manifest)}] skip  {arxiv_id}  (already downloaded)")
            skipped += 1
            continue

        print(f"[{i}/{len(manifest)}] fetch {arxiv_id}  {title[:60]}")
        try:
            download_pdf(arxiv_id)
            downloaded += 1
        except (urllib.error.URLError, urllib.error.HTTPError, ValueError, TimeoutError) as e:
            print(f"           FAILED: {e}")
            failed.append((arxiv_id, str(e)))
            continue

        # Only pause after a real download, and not after the final one.
        if i < len(manifest):
            time.sleep(DELAY_SECONDS)

    print("\n" + "=" * 60)
    print(f"Done. downloaded={downloaded}  skipped={skipped}  failed={len(failed)}")
    if failed:
        print("Failed IDs (fix in manifest or re-run to retry):")
        for arxiv_id, err in failed:
            print(f"  {arxiv_id}: {err}")


if __name__ == "__main__":
    main()
