"""
legacy/cosine_search.py — superseded by engine.documents.hybrid_search.

Kept for reference, not imported by any live code path. This was the ORIGINAL
per-user upload retrieval: brute-force cosine only, no keyword (BM25) search,
no RRF fusion, no reranking. hybrid_search() replaced it during the hybrid
search work (docs/engineering/hybrid-search.md) — same {'score', 'text',
'metadata'} output shape, strictly more capable, so this became dead code in
production. Moved here (not deleted) per the project's own "reversible,
nothing thrown away" style: the function and its dedicated tests
(test_cosine_search.py) still document what the pre-hybrid retrieval
contract looked like, useful if hybrid_search's added complexity is ever
questioned.

DOCUMENT_SEARCH_THRESHOLD/DOCUMENT_SEARCH_K below are frozen copies of the
constants this function was calibrated against — engine.documents keeps its
own copies for hybrid_search, which have since diverged (see that module).
"""

# pyrefly: ignore [missing-import]
import numpy as np

DOCUMENT_SEARCH_THRESHOLD = 0.55
DOCUMENT_SEARCH_K = 6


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
