"""
Deterministic tests for legacy/cosine_search.py — the superseded per-user
retrieval function (see that module's docstring). Kept alongside it so the
pre-hybrid-search contract stays documented and verifiable, not just moved
and forgotten.

Run:  python test_cosine_search.py
"""

import numpy as np

from cosine_search import cosine_search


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


def main():
    check_basic_ranking_and_threshold()
    check_k_cap()
    check_empty_input()
    check_output_shape_matches_faiss_hit()
    print("\n" + "=" * 72)
    print("All legacy cosine_search checks passed (no API, no DB, no model).")


if __name__ == "__main__":
    main()
