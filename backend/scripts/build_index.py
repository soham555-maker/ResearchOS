"""
Build the shared corpus FAISS index from the downloaded PDFs.

This is the integration point where ingestion, the visual pipeline, and the
vector store come together:
  * corpus_manifest.json    -- which papers, and their tags
  * corpus/pdfs/*.pdf       -- the actual files
  * IngestionPipeline (v2)  -- PDF -> normalized {text, embedding, metadata}
                                chunks, INCLUDING figure/formula crops
  * documents.py            -- persists those crops to Storage (full parity
                                with uploads: corpus figures render in
                                citations too, not just uploaded-paper ones)
  * FaissStore               -- holds the vectors + text + metadata

For each paper it runs process_pdf_v2 (the pymupdf4llm layout-model pipeline:
markdown prose with inline tables, plus figure/formula chunks embedded by
caption+context — see docs/upload-visual-pipeline.md), threading the
manifest's paper_id/title/topic_group onto every chunk, uploads any
figure/formula crops to Storage under "corpus/{paper_id}/", then adds all
chunks to one FaissStore and persists it to index/. The result --
index/corpus.index + index/corpus_meta.json -- is the read-only, shared
corpus every retrieval path (dense, BM25, rerank) searches.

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
build proceeds, then summarized. process_pdf_v2 ALSO has its own inner fallback
to v1 if the layout model chokes on a specific PDF (see ingest.py) -- that paper
just loses figures/formulas, not its text. Re-running rebuilds from scratch (the
index is a disposable build artifact), so there's nothing to resume -- just fix
and re-run. Storage assets are cleaned per-paper before each (re-)ingest, so
re-running never accumulates orphaned images from a prior attempt.

Usage:
    python build_index.py
"""

import json
import os
import time

from dotenv import load_dotenv

load_dotenv()

from engine.documents import clean_storage_prefix, persist_visual_assets
from engine.ingest import IngestionPipeline
from engine.vector_store import FaissStore

MANIFEST_PATH = "corpus_manifest.json"
PDF_DIR = os.path.join("corpus", "pdfs")
INDEX_DIR = "index"


def _supabase_client():
    """The corpus build talks to Storage directly with the service-role key,
    same trust level as api.py -- this is an offline admin script, not a
    request-serving path, so it's the one place besides api.py allowed to
    touch Storage (see docs/upload-visual-pipeline.md's consistency contract)."""
    # pyrefly: ignore [missing-import]
    from supabase import create_client
    return create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"])


def main():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    print("Loading embedding model (once for the whole corpus)...")
    pipeline = IngestionPipeline()
    store = FaissStore(dim=384)
    supabase = _supabase_client()

    processed, skipped, failed = 0, 0, []
    total_chunks = total_figures = total_formulas = 0
    timings = []  # (arxiv_id, seconds) per successfully processed paper -- see §6 timing summary

    for i, entry in enumerate(manifest, start=1):
        arxiv_id = entry["arxiv_id"]
        pdf_path = os.path.join(PDF_DIR, f"{arxiv_id}.pdf")

        if not os.path.exists(pdf_path):
            print(f"[{i}/{len(manifest)}] MISSING {arxiv_id}  (run fetch_corpus.py)")
            failed.append((arxiv_id, "PDF not found on disk"))
            continue

        # Idempotent re-runs: wipe this paper's prior crops before adding fresh
        # ones, so a second build of the same paper never leaves orphans behind.
        clean_storage_prefix(supabase, f"corpus/{arxiv_id}")

        t0 = time.time()
        try:
            chunks = pipeline.process_pdf_v2(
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

        # Upload figure/formula crops to Storage, stamp image_path into
        # metadata, strip image_bytes -- same helper the upload path uses
        # (documents.persist_visual_assets), just a "corpus/{paper_id}" prefix
        # instead of "{user_id}/{document_id}". This is what makes corpus
        # figure citations render images, matching uploads exactly.
        # persist_visual_assets already retries per-file and degrades
        # individual images to text-only on failure; this outer try is
        # defense in depth so a Storage outage never loses a paper's
        # already-embedded text/table chunks (the expensive work is done).
        try:
            persist_visual_assets(supabase, chunks, f"corpus/{arxiv_id}")
        except Exception as e:
            print(f"  [warn] asset persist step failed for {arxiv_id}: {e} "
                  f"(text/table chunks kept, figures/formulas may lack images)")
            for c in chunks:
                c.pop("image_bytes", None)  # never let raw bytes leak into FaissStore metadata
        elapsed = time.time() - t0
        timings.append((arxiv_id, elapsed))

        n_figures = sum(1 for c in chunks if c["metadata"]["content_type"] == "figure")
        n_formulas = sum(1 for c in chunks if c["metadata"]["content_type"] == "formula")
        total_figures += n_figures
        total_formulas += n_formulas

        store.add(chunks)
        total_chunks += len(chunks)
        processed += 1
        print(f"[{i}/{len(manifest)}] ok      {arxiv_id}  (+{len(chunks)} chunks "
              f"[{n_figures} fig, {n_formulas} formula], {elapsed:.1f}s, "
              f"index now {len(store)})")

    print("\n" + "=" * 60)
    print(f"Processed {processed} papers, skipped {skipped}, failed {len(failed)}.")
    print(f"Total chunks in index: {total_chunks} "
          f"({total_figures} figures, {total_formulas} formulas)")
    if failed:
        print("Failed/missing:")
        for arxiv_id, err in failed:
            print(f"  {arxiv_id}: {err}")

    if timings:
        times = [t for _, t in timings]
        avg, lo, hi = sum(times) / len(times), min(times), max(times)
        slowest = max(timings, key=lambda t: t[1])
        fastest = min(timings, key=lambda t: t[1])
        print(f"\nIngestion timing over {len(timings)} papers (process_pdf_v2 + "
              f"Storage upload, this machine):")
        print(f"  average {avg:.1f}s  |  min {lo:.1f}s ({fastest[0]})  |  "
              f"max {hi:.1f}s ({slowest[0]})  |  total {sum(times):.1f}s")

    if len(store) == 0:
        print("\nNothing to save -- index is empty. Aborting.")
        return

    store.save(INDEX_DIR)
    print(f"\nSaved index to {INDEX_DIR}/ "
          f"(corpus.index + corpus_meta.json, {len(store)} vectors, dim {store.dim}).")

    return timings


if __name__ == "__main__":
    main()
