"""
documents.py — user-uploaded papers, ingested through the SAME pipeline as
the shared corpus, stored per-user, and merged into retrieval at query time.

WHY A SEPARATE STORE, NOT THE SHARED FAISS INDEX
--------------------------------------------------
Same split PLAN.md always drew for chat memory, applied here to uploads: the
corpus is shared, read-only, identical for everyone -> in-memory FAISS. An
uploaded paper is private and mutable (a user can delete it) and must
survive restarts -> Postgres rows tagged user_id, exactly like
conversations/messages (see api.py). Per-user scale stays small (a handful
of papers, at most a few hundred chunks), so brute-force cosine in Python is
the right call here too — the same "no premature approximation" reasoning
vector_store.py already uses for the flat FAISS corpus index.

SAME PIPELINE, SAME SHAPE, ZERO TRANSLATION
--------------------------------------------
ingest_upload() below is a thin wrapper over ingest.py's IngestionPipeline —
the exact code that builds the corpus, not a parallel reimplementation. Its
output ({'text', 'embedding', 'metadata'}) is stored with `metadata` as-is
(jsonb), so a document_chunks row and a FaissStore hit are structurally
identical. cosine_search() below returns hits in the same {'score', 'text',
'metadata'} shape FaissStore.search() does, so rag.py's format_block() and
resolve_citations() need no changes to handle either source — they were
already written generically over "a hit dict," not "a FAISS hit."

MERGE AT QUERY TIME, NOT A SEPARATE FEATURE
--------------------------------------------
retrieval.py's Retriever is untouched — it remains "the shared corpus
retrieval contract." A user's document hits are fetched separately (by
api.py, see /chat) and merged into rag.answer()'s result by score. Same
model + same metric -> scores are commensurable, so a plain score-sorted
merge is valid (no rank fusion needed) — the identical argument PLAN.md
always made for merging corpus + per-user memory.

UNCALIBRATED THRESHOLD, HONESTLY
----------------------------------
retrieval.py's 0.69/0.66 thresholds were measured against a 21-question gold
set on THIS corpus (docs/rag.md §3). No such gold set exists for an
arbitrary user's own upload, so DOCUMENT_SEARCH_THRESHOLD below is a
deliberately lenient, uncalibrated default: false negatives are worse here
(a user asking about their own paper who gets nothing back) than false
positives (the candidate pool is just their own few papers, not a whole
corpus of distractors). Revisit with real data if it misbehaves.
"""

import uuid

# pyrefly: ignore [missing-import]
import numpy as np

import hybrid

DOCUMENT_SEARCH_THRESHOLD = 0.55
DOCUMENT_SEARCH_K = 6
DOCUMENT_CANDIDATE_K = 20  # dense + BM25 candidate pool size before RRF fusion
# Rerank-logit keep-gate for uploads. Same value as the corpus's calibrated
# cutoff (RetrievalConfig.rerank_threshold, mid-gap of the measured in/out
# separation) — the same cross-encoder scores both paths, so the same scale
# applies. Like the cosine 0.55 above, it leans lenient for uploads: a user's
# own paper failing to surface is worse than a marginal chunk slipping in.
DOCUMENT_RERANK_THRESHOLD = -6.0
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20MB — generous for a single paper, cheap to reject early


def ingest_upload(pdf_path, pipeline, document_id, title):
    """
    Run the ingestion pipeline (v2 — layout model, adds figure/formula chunks)
    on one uploaded PDF. Returns ingest.py's usual
    [{'text', 'embedding', 'metadata'}, ...], tagged source_type='upload' and
    paper_id=document_id so citations still resolve to (title, pages) — plus,
    for figure/formula chunks, a transient 'image_bytes' the caller persists to
    Storage (see api.py). Falls back to v1 internally if the layout model fails
    on a given PDF, so an upload never regresses to an error.
    """
    return pipeline.process_pdf_v2(
        pdf_path,
        source_type="upload",
        extra_metadata={"paper_id": str(document_id), "title": title},
    )


def cosine_search(query_vec, chunks, k=DOCUMENT_SEARCH_K, threshold=DOCUMENT_SEARCH_THRESHOLD):
    """
    Brute-force cosine over an in-memory list of {'embedding', 'text',
    'metadata'} dicts (embeddings already unit-normalized, same contract as
    every embedding in this project) — the per-user equivalent of
    FaissStore.search(), same {'score', 'text', 'metadata'} output shape so
    it merges directly with a Retriever result.
    """
    if not chunks:
        return []

    vectors = np.asarray([c["embedding"] for c in chunks], dtype="float32")
    scores = vectors @ np.asarray(query_vec, dtype="float32")
    order = np.argsort(-scores)

    results = []
    for idx in order:
        if scores[idx] < threshold:
            break  # sorted descending -> everything after is lower-scoring
        results.append({
            "score": float(scores[idx]),
            "text": chunks[idx]["text"],
            "metadata": chunks[idx]["metadata"],
        })
        if len(results) == k:
            break
    return results


def hybrid_search(query, query_vec, chunks, k=DOCUMENT_SEARCH_K,
                  threshold=DOCUMENT_SEARCH_THRESHOLD, candidate_k=DOCUMENT_CANDIDATE_K,
                  reranker=None, rerank_threshold=DOCUMENT_RERANK_THRESHOLD):
    """
    Hybrid retrieval over a user's uploaded chunks: dense cosine + BM25 keyword,
    RRF-fused, optionally cross-encoder reranked — the per-user analogue of the
    corpus Retriever's path. Same {'score', 'text', 'metadata'} output as
    cosine_search, so the generation merge (rag.merge_extra_chunks) is unchanged.

    `query` is the raw question text (for BM25 + reranking); `query_vec` its
    embedding (for cosine). BM25 is built per call — per-user chunk counts are
    small, so this is cheap, and it keeps uploads consistent with the corpus's
    flat-in-memory philosophy (no persistent per-user keyword index to maintain).

    reranker: the SAME Reranker instance the corpus path uses (api.py passes
    it), so upload and corpus scores stay commensurable and answer()'s merge by
    score remains valid. With a reranker, the keep-gate reads the rerank logit
    (rerank_threshold); without one, the cosine threshold gates (Phase-1).
    No floor here, deliberately: an empty result just means "nothing from your
    uploads was relevant" — the corpus is the primary source and has its own
    floor, so the upload side must be allowed to contribute nothing.
    """
    if not chunks:
        return []

    # pyrefly: ignore [missing-import]
    from rank_bm25 import BM25Okapi

    vectors = np.asarray([c["embedding"] for c in chunks], dtype="float32")
    cosines = vectors @ np.asarray(query_vec, dtype="float32")
    dense_order = [int(i) for i in np.argsort(-cosines)[:candidate_k]]

    bm25 = BM25Okapi([hybrid.tokenize(c["text"]) for c in chunks])
    bm25_scores = bm25.get_scores(hybrid.tokenize(query))
    sparse_order = [int(i) for i in np.argsort(bm25_scores)[::-1][:candidate_k]
                    if bm25_scores[i] > 0]

    fused_order, _ = hybrid.rrf_fuse([dense_order, sparse_order])

    if reranker is not None:
        fused_hits = [{
            "score": float(cosines[pos]),
            "text": chunks[pos]["text"],
            "metadata": chunks[pos]["metadata"],
        } for pos in fused_order[:candidate_k]]
        ranked = reranker.rerank(query, fused_hits)
        return [h for h in ranked if h["score"] >= rerank_threshold][:k]

    results = []
    for pos in fused_order:
        if cosines[pos] < threshold:
            continue  # not break: fused order isn't cosine-sorted
        results.append({
            "score": float(cosines[pos]),
            "text": chunks[pos]["text"],
            "metadata": chunks[pos]["metadata"],
        })
        if len(results) == k:
            break
    return results


def new_document_id():
    """A document's id is generated up front (not left to the DB default)
    because ingest_upload() needs to stamp it onto every chunk's metadata
    BEFORE any row exists to read the id back from."""
    return uuid.uuid4()
