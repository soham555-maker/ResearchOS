"""
Deterministic tests for engine.documents' hybrid_search — the per-user
equivalent of the corpus Retriever's path, tested the same way: hand-built
unit vectors, no API, no DB, no embedding model. (The predecessor,
cosine_search, has its own tests in legacy/test_cosine_search.py.)

Run:  python test_documents.py
"""

import numpy as np

from engine.documents import hybrid_search


def fake_chunk(text, vec, paper_id="doc-1"):
    return {
        "text": text,
        "embedding": vec,
        "metadata": {"paper_id": paper_id, "title": "Uploaded Paper",
                     "content_type": "text", "page_start": 1, "page_end": 1,
                     "source_type": "upload"},
    }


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
    print("\n[1] HYBRID SEARCH + RERANK GATE")
    print("=" * 72)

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
    check_hybrid_search_rerank_gate()
    print("\n" + "=" * 72)
    print("All documents-layer checks passed (no API, no DB, no model).")


if __name__ == "__main__":
    main()
