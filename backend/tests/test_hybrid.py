"""
Deterministic tests for hybrid.py — tokenization + Reciprocal Rank Fusion.
Both pure functions: no model, no index, no network. This is where the fusion
math is pinned down; the live corpus/upload integration is exercised by
eval_retrieval.py and the API tests.

Run:  python test_hybrid.py
"""

from engine.hybrid import tokenize, rrf_fuse


def check_tokenize():
    print("\n[1] TOKENIZE")
    print("=" * 72)
    assert tokenize("AdaMax β2 = 0.999!") == ["adamax", "2", "0", "999"]
    print("  [PASS] lowercased alphanumeric tokens; punctuation/greek dropped, "
          "digits kept (numbers matter for keyword hits)")

    assert tokenize("") == []
    print("  [PASS] empty string -> no tokens")


def check_rrf_basic():
    print("\n[2] RRF — AGREEMENT RISES TO THE TOP")
    print("=" * 72)
    dense = ["a", "b", "c"]       # a is dense #1
    sparse = ["b", "a", "d"]      # b is sparse #1, a is #2
    order, scores = rrf_fuse([dense, sparse], k=60)

    # a: 1/61 + 1/62 ; b: 1/62 + 1/61  -> equal, and both beat c (1/63) and d (1/63)
    assert set(order[:2]) == {"a", "b"}, "items both lists rank high must lead"
    assert order[-1] in {"c", "d"}
    assert abs(scores["a"] - (1/61 + 1/62)) < 1e-9
    print("  [PASS] fused score = sum 1/(k+rank); items both methods rank high "
          "lead, single-list items trail")


def check_rrf_rank_not_score():
    print("\n[3] RRF USES RANK, NOT RAW SCORE")
    print("=" * 72)
    # sparse's own scores could be huge (BM25 ~20) but RRF only sees position,
    # so a keyword-only item at rank 1 can't dominate purely by magnitude.
    dense = ["x", "y"]            # y is dense rank 2
    sparse = ["z"]               # z is sparse rank 1 (imagine BM25=25)
    order, scores = rrf_fuse([dense, sparse])
    assert order[0] == "x", "dense #1 (rank 1) still leads a lone sparse #1 tie-broken by presence"
    assert scores["x"] == 1 / 61
    assert scores["z"] == 1 / 61
    assert scores["y"] == 1 / 62
    print("  [PASS] only rank position feeds the fusion — BM25's larger scale "
          "can't swamp cosine")


def check_rrf_empty():
    print("\n[4] EMPTY / SINGLE LIST")
    print("=" * 72)
    order, scores = rrf_fuse([[], []])
    assert order == [] and scores == {}
    order, _ = rrf_fuse([["only"]])
    assert order == ["only"]
    print("  [PASS] empty lists -> empty fusion; single list -> passthrough")


def main():
    check_tokenize()
    check_rrf_basic()
    check_rrf_rank_not_score()
    check_rrf_empty()
    print("\n" + "=" * 72)
    print("All hybrid checks passed (no model, no index, no network).")


if __name__ == "__main__":
    main()
