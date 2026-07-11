"""
Build the shared corpus FAISS index from the downloaded PDFs.

This is the integration point where Phases 1-3 come together:
  * corpus_manifest.json  (Phase 1)  -- which papers, and their tags
  * corpus/pdfs/*.pdf     (Phase 3)  -- the actual files
  * IngestionPipeline     (Phase 2)  -- PDF -> normalized chunk embeddings
  * FaissStore            (Phase 2)  -- holds the vectors + text + metadata

For each paper it runs the ingestion pipeline, threading the manifest's
paper_id / title / topic_group onto every chunk via extra_metadata, then adds all
chunks to one FaissStore and persists it to index/. The result -- index/corpus.index
+ index/corpus_meta.json -- is the read-only, shared corpus that RAG (Days 4-5) and
plagiarism detection (Days 9-10) both search.

WHY ITERATE THE MANIFEST, NOT os.listdir
----------------------------------------
We loop over the manifest (not the directory) so the build is deterministic and
reproducible: papers are added in manifest order every time, and any paper that
failed to download is reported as missing rather than silently absent. The manifest
is the source of truth; the PDF directory is just its cache.

RESILIENCE
----------
Embedding is the expensive step, so one unreadable or text-less PDF must not sink
the whole build. Each paper is wrapped: failures and empties are logged and the
build proceeds, then summarized. Re-running rebuilds from scratch (the index is a
disposable build artifact), so there's nothing to resume -- just fix and re-run.

Usage:
    python build_index.py
"""

import json
import os

from ingest import IngestionPipeline
from vector_store import FaissStore

MANIFEST_PATH = "corpus_manifest.json"
PDF_DIR = os.path.join("corpus", "pdfs")
INDEX_DIR = "index"


def main():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    print(f"Loading embedding model (once for the whole corpus)...")
    pipeline = IngestionPipeline()
    store = FaissStore(dim=384)

    processed, skipped, failed = 0, 0, []
    total_chunks = 0

    for i, entry in enumerate(manifest, start=1):
        arxiv_id = entry["arxiv_id"]
        pdf_path = os.path.join(PDF_DIR, f"{arxiv_id}.pdf")

        if not os.path.exists(pdf_path):
            print(f"[{i}/{len(manifest)}] MISSING {arxiv_id}  (run fetch_corpus.py)")
            failed.append((arxiv_id, "PDF not found on disk"))
            continue

        try:
            chunks = pipeline.process_pdf(
                pdf_path,
                source_type="corpus",
                extra_metadata={
                    "paper_id": arxiv_id,
                    "title": entry.get("title", ""),
                    "topic_group": entry.get("topic_group", ""),
                },
            )
        except Exception as e:  # a bad PDF must not sink the whole build
            print(f"[{i}/{len(manifest)}] FAILED  {arxiv_id}: {e}")
            failed.append((arxiv_id, str(e)))
            continue

        if not chunks:  # opened fine but no extractable text (e.g. a scan)
            print(f"[{i}/{len(manifest)}] EMPTY   {arxiv_id}  (no extractable text)")
            skipped += 1
            continue

        store.add(chunks)
        total_chunks += len(chunks)
        processed += 1
        print(f"[{i}/{len(manifest)}] ok      {arxiv_id}  (+{len(chunks)} chunks, "
              f"index now {len(store)})")

    print("\n" + "=" * 60)
    print(f"Processed {processed} papers, skipped {skipped}, failed {len(failed)}.")
    print(f"Total chunks in index: {total_chunks}")
    if failed:
        print("Failed/missing:")
        for arxiv_id, err in failed:
            print(f"  {arxiv_id}: {err}")

    if len(store) == 0:
        print("\nNothing to save -- index is empty. Aborting.")
        return

    store.save(INDEX_DIR)
    print(f"\nSaved index to {INDEX_DIR}/ "
          f"(corpus.index + corpus_meta.json, {len(store)} vectors, dim {store.dim}).")


if __name__ == "__main__":
    main()
