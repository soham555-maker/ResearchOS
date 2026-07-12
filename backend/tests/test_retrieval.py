"""
Structural tests for the retrieval layer (vector_store where= + Retriever).

These are ASSERTIONS about invariants, deliberately separate from
eval_retrieval.py, which MEASURES quality. The split matters: these must pass
forever regardless of threshold tuning; the eval numbers move whenever the
gold set or config changes. Everything here is deterministic — same index,
same model, same results, no network.

Run:  python test_retrieval.py
"""

import numpy as np

from engine.vector_store import FaissStore
from engine.ingest import IngestionPipeline
from engine.retrieval import Retriever, RetrievalConfig

INDEX_DIR = "index"


def check_where_filters(store, query_vec):
    print("\n[1] search(where=...) FILTERS CORRECTLY")
    print("=" * 72)

    # 'table' is legitimately empty in this corpus build: process_pdf_v2 keeps
    # tables INLINE in text chunks (the deliberate upload-side speed
    # optimization, now applied uniformly to the corpus too -- see
    # docs/upload-visual-pipeline.md's timing decision). 'figure' is real
    # (visual-pipeline crops) and exercises the same filter mechanism.
    text_hits = store.search(query_vec, k=10,
                             where=lambda m: m["content_type"] == "text")
    figure_hits = store.search(query_vec, k=10,
                               where=lambda m: m["content_type"] == "figure")

    assert text_hits and all(h["metadata"]["content_type"] == "text"
                             for h in text_hits)
    assert figure_hits and all(h["metadata"]["content_type"] == "figure"
                               for h in figure_hits)
    print(f"  [PASS] text-only search -> {len(text_hits)} hits, all text; "
          f"figure-only -> {len(figure_hits)} hits, all figure")

    assert len(text_hits) <= 10 and len(figure_hits) <= 10
    for hits in (text_hits, figure_hits):
        scores = [h["score"] for h in hits]
        assert scores == sorted(scores, reverse=True), "hits not score-sorted"
    print("  [PASS] filtered results respect k and stay sorted by score desc")

    # A filter matching nothing returns [] rather than crashing.
    none = store.search(query_vec, k=5, where=lambda m: False)
    assert none == []
    print("  [PASS] filter matching nothing returns []")


def check_where_none_unchanged(store, query_vec):
    print("\n[2] where=None IS THE OLD BEHAVIOR")
    print("=" * 72)
    plain = store.search(query_vec, k=7)
    assert len(plain) == 7
    scores = [h["score"] for h in plain]
    assert scores == sorted(scores, reverse=True)
    print("  [PASS] unfiltered search returns exactly k hits, sorted")

    # The merge invariant: re-sorting the union of ALL per-modality filtered
    # rankings must reproduce the unfiltered ranking. If this breaks, the
    # post-filter is dropping or reordering hits. 'table' is included even
    # though it's empty in this build (tables live inline in text now) --
    # harmless, and future-proofs against a v1-fallback paper that still
    # produces table chunks (see ingest.py's process_pdf_v2 resilience note).
    n = len(store)
    union = (store.search(query_vec, k=n, where=lambda m: m["content_type"] == "text")
             + store.search(query_vec, k=n, where=lambda m: m["content_type"] == "table")
             + store.search(query_vec, k=n, where=lambda m: m["content_type"] == "figure")
             + store.search(query_vec, k=n, where=lambda m: m["content_type"] == "formula"))
    union.sort(key=lambda h: h["score"], reverse=True)
    for a, b in zip(plain, union[:7]):
        assert a["text"] == b["text"] and abs(a["score"] - b["score"]) < 1e-6
    print("  [PASS] merge invariant: union of per-modality rankings == "
          "unfiltered ranking")


def check_query_embedding(retriever):
    print("\n[3] QUERY EMBEDDING CONTRACT")
    print("=" * 72)
    vec = retriever.embed_query("how does self-attention work")
    assert vec.shape == (384,)
    norm = float(np.linalg.norm(vec))
    assert abs(norm - 1.0) < 1e-4, f"query vector not unit-length: {norm}"
    print(f"  [PASS] query embeds to 384-dim unit vector (norm={norm:.5f}) "
          f"-> inner product IS cosine")

    bare = retriever.model.encode(["how does self-attention work"],
                                  normalize_embeddings=True)[0]
    assert float(np.dot(vec, bare)) < 0.9999, \
        "prefixed and bare embeddings identical — prefix not applied?"
    print("  [PASS] instruction prefix measurably changes the embedding")


def check_retrieve_contract(retriever):
    print("\n[4] RETRIEVE: threshold / cap / sort / merge")
    print("=" * 72)
    cfg = retriever.config
    result = retriever.retrieve(
        "How does the self-attention mechanism work in transformers?")
    chunks = result["chunks"]

    assert chunks, "in-corpus question retrieved nothing at all"
    assert not result["low_confidence"], \
        "easy in-corpus question should not be low-confidence"
    # Hybrid: chunks are in RRF-FUSED order, NOT plain cosine-sorted (that's the
    # point of fusion), so we no longer assert descending cosine here.
    scores = [h["score"] for h in chunks]
    print(f"  [PASS] in-corpus question -> {len(chunks)} chunks (fused order), "
          f"confident (top cos={scores[0]:.3f})")

    assert len(chunks) <= cfg.max_final_k, \
        f"kept {len(chunks)} > max_final_k {cfg.max_final_k}"
    print(f"  [PASS] total cap respected: {len(chunks)} <= max_final_k "
          f"{cfg.max_final_k}")

    for h in chunks:
        threshold = (cfg.text_threshold
                     if h["metadata"]["content_type"] == "text"
                     else cfg.table_threshold)
        assert h["score"] >= threshold, \
            f"chunk below its modality threshold slipped through: {h['score']}"
    print("  [PASS] every kept chunk clears its own modality's threshold")

    needed = ("paper_id", "title", "page_start", "page_end", "content_type")
    assert all(k in chunks[0]["metadata"] for k in needed)
    print("  [PASS] chunks carry full provenance metadata "
          "(paper_id/title/pages/content_type) for Day 5 citations")


def check_floor(retriever):
    print("\n[5] FLOOR + LOW-CONFIDENCE FLAG")
    print("=" * 72)
    cfg = retriever.config
    result = retriever.retrieve(
        "What is the best recipe and starter maintenance schedule for "
        "sourdough bread?")
    assert result["low_confidence"], \
        "out-of-corpus question failed to trip low_confidence"
    assert 0 < len(result["chunks"]) <= cfg.floor_k
    top = result["chunks"][0]["score"]
    assert top < max(cfg.text_threshold, cfg.table_threshold)
    print(f"  [PASS] out-of-corpus question -> low_confidence=True, "
          f"{len(result['chunks'])} floor chunk(s), top cos={top:.3f} "
          f"(below thresholds, kept anyway so context is never empty)")


class FakeReranker:
    """Deterministic stand-in for reranker.Reranker: scores each hit by a
    fixed offset so the rerank GATE logic (threshold/cap/floor/flag) can be
    asserted without downloading the cross-encoder. Same mutate-and-sort
    contract as the real class."""

    def __init__(self, base_score):
        self.base_score = base_score

    def rerank(self, query, hits):
        for i, h in enumerate(hits):
            h.setdefault("dense_score", h["score"])
            h["score"] = self.base_score - i  # descending, deterministic
        return sorted(hits, key=lambda h: h["score"], reverse=True)


def check_rerank_gate(store, model):
    print("\n[6] RERANK GATE (threshold / cap / floor on the rerank scale)")
    print("=" * 72)
    cfg = RetrievalConfig()

    # High fake scores (well above rerank_threshold=-6) -> confident, capped.
    confident = Retriever(store, model, cfg, reranker=FakeReranker(base_score=5.0))
    result = confident.retrieve("How does self-attention work in transformers?")
    assert not result["low_confidence"]
    assert 0 < len(result["chunks"]) <= cfg.max_final_k
    scores = [h["score"] for h in result["chunks"]]
    assert scores == sorted(scores, reverse=True), "rerank path must be score-sorted"
    assert all("dense_score" in h for h in result["chunks"]), \
        "pre-rerank cosine must be preserved as dense_score"
    print(f"  [PASS] scores above rerank_threshold ({cfg.rerank_threshold}) -> "
          f"confident, {len(result['chunks'])} chunks, rerank-sorted, cosine kept "
          f"as dense_score")

    # All fake scores below the threshold -> floor + low_confidence.
    weak = Retriever(store, model, cfg, reranker=FakeReranker(base_score=-20.0))
    result = weak.retrieve("How does self-attention work in transformers?")
    assert result["low_confidence"]
    assert 0 < len(result["chunks"]) <= cfg.floor_k
    print(f"  [PASS] all rerank scores below threshold -> low_confidence=True, "
          f"{len(result['chunks'])} floor chunk(s) (refusal gate reads the "
          f"rerank scale, not cosine)")


def main():
    print(f"Loading index + embedding model...")
    store = FaissStore.load(INDEX_DIR)
    pipeline = IngestionPipeline()
    retriever = Retriever(store, pipeline.model, RetrievalConfig())

    probe = retriever.embed_query("transformer attention BLEU score")

    check_where_filters(store, probe)
    check_where_none_unchanged(store, probe)
    check_query_embedding(retriever)
    check_retrieve_contract(retriever)
    check_floor(retriever)
    check_rerank_gate(store, pipeline.model)

    print("\n" + "=" * 72)
    print("All retrieval-layer checks passed.")


if __name__ == "__main__":
    main()
