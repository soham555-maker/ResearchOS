"""
Deterministic tests for documents.py's cosine_search — the per-user
equivalent of FaissStore.search(), tested the same way: hand-built unit
vectors, no API, no DB, no embedding model.

Run:  python test_documents.py
"""

import numpy as np

from documents import cosine_search


def fake_chunk(text, vec, paper_id="doc-1"):
    return {
        "text": text,
        "embedding": vec,
        "metadata": {"paper_id": paper_id, "title": "Uploaded Paper",
                     "content_type": "text", "page_start": 1, "page_end": 1,
                     "source_type": "upload"},
    }


def check_basic_ranking_and_threshold():
    print("\n[1] RANKING + THRESHOLD")
    print("=" * 72)
    query = np.array([1.0, 0.0])
    chunks = [
        fake_chunk("close match", [0.99, 0.14]),     # cos ~0.99
        fake_chunk("weak match", [0.6, 0.8]),         # cos = 0.6
        fake_chunk("orthogonal", [0.0, 1.0]),         # cos = 0.0
    ]
    results = cosine_search(query, chunks, k=8, threshold=0.5)
    assert [r["text"] for r in results] == ["close match", "weak match"]
    assert results[0]["score"] > results[1]["score"]
    print("  [PASS] sorted descending by score, below-threshold hit dropped")


def check_k_cap():
    print("\n[2] K CAP")
    print("=" * 72)
    query = np.array([1.0, 0.0])
    chunks = [fake_chunk(f"chunk {i}", [1.0, 0.0]) for i in range(5)]
    results = cosine_search(query, chunks, k=2, threshold=0.0)
    assert len(results) == 2
    print("  [PASS] never returns more than k hits")


def check_empty_input():
    print("\n[3] EMPTY INPUT")
    print("=" * 72)
    assert cosine_search(np.array([1.0, 0.0]), []) == []
    print("  [PASS] no chunks -> empty list, no crash (the common case: a "
          "user with no uploads yet)")


def check_output_shape_matches_faiss_hit():
    print("\n[4] OUTPUT SHAPE")
    print("=" * 72)
    query = np.array([1.0, 0.0])
    results = cosine_search(query, [fake_chunk("x", [1.0, 0.0])], threshold=0.0)
    assert set(results[0].keys()) == {"score", "text", "metadata"}
    print("  [PASS] {'score','text','metadata'} — identical shape to a "
          "FaissStore hit, so rag.py needs no branching to handle either")


class FakeReranker:
    """Deterministic reranker stand-in (same contract as reranker.Reranker):
    lets the hybrid_search rerank gate be asserted with no model download."""

    def __init__(self, base_score):
        self.base_score = base_score

    def rerank(self, query, hits):
        for i, h in enumerate(hits):
            h["score"] = self.base_score - i
        return sorted(hits, key=lambda h: h["score"], reverse=True)


def check_hybrid_search_rerank_gate():
    print("\n[5] HYBRID SEARCH + RERANK GATE")
    print("=" * 72)
    from documents import hybrid_search

    query_vec = np.array([1.0, 0.0])
    chunks = [
        fake_chunk("attention is all you need", [0.9, 0.44]),
        fake_chunk("residual connections in resnets", [0.8, 0.6]),
        fake_chunk("unrelated cooking recipe", [0.1, 0.99]),
    ]

    # Scores above the rerank gate -> kept, rerank-sorted, same hit shape.
    kept = hybrid_search("attention", query_vec, chunks,
                         reranker=FakeReranker(base_score=5.0))
    assert kept, "confident rerank scores must keep hits"
    assert set(kept[0].keys()) >= {"score", "text", "metadata"}
    scores = [h["score"] for h in kept]
    assert scores == sorted(scores, reverse=True)
    print("  [PASS] with a reranker, hits are rerank-scored/sorted, same shape "
          "for merge_extra_chunks")

    # All below the gate -> empty, NO floor: uploads may contribute nothing
    # (the corpus is the primary source and owns the floor).
    none = hybrid_search("attention", query_vec, chunks,
                         reranker=FakeReranker(base_score=-50.0))
    assert none == []
    print("  [PASS] all rerank scores below the gate -> empty result "
          "(deliberately no floor on the upload side)")


def main():
    check_basic_ranking_and_threshold()
    check_k_cap()
    check_empty_input()
    check_output_shape_matches_faiss_hit()
    check_hybrid_search_rerank_gate()
    print("\n" + "=" * 72)
    print("All documents-layer checks passed (no API, no DB, no model).")


if __name__ == "__main__":
    main()
