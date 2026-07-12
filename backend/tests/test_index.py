"""
Verify and explore the built corpus index (index/).

Two modes:

  # Full verification report + search demos (run this after build_index.py):
  python test_index.py

  # Explore: run your OWN query and see which chunks come back:
  python test_index.py "how does self-attention work"

The full report is deliberately verbose -- it prints what it checks and shows real
retrieved chunk text, not just pass/fail, so you can see the index working and sanity
-check retrieval yourself. Assertions still fire on anything structurally wrong.
"""

import sys
import os
import tempfile

from engine.vector_store import FaissStore
from engine.ingest import IngestionPipeline

INDEX_DIR = "index"


# ----------------------------------------------------------------------------- #
# small display helpers
# ----------------------------------------------------------------------------- #

def snippet(text, n=160):
    """One-line, whitespace-collapsed preview of a chunk."""
    clean = " ".join(text.split())
    return clean[:n] + ("..." if len(clean) > n else "")


def show_hits(store, query_text, query_vec, k=5):
    """Print the top-k retrieved chunks for a query: score, source, and text."""
    print(f'\n  QUERY: "{query_text}"')
    print("  " + "-" * 70)
    hits = store.search(query_vec, k=k)
    for rank, hit in enumerate(hits, start=1):
        m = hit["metadata"]
        loc = f"p{m['page_start']}" if m["page_start"] == m["page_end"] \
            else f"p{m['page_start']}-{m['page_end']}"
        print(f"  #{rank}  cos={hit['score']:.3f}  {m['paper_id']} ({loc})  "
              f"[{m['topic_group']}]")
        print(f"       {snippet(hit['text'])}")
    return hits


# ----------------------------------------------------------------------------- #
# verification sections
# ----------------------------------------------------------------------------- #

def check_integrity(store):
    print("\n[1] INTEGRITY & TAGGING")
    print("=" * 72)

    n = len(store)
    assert n == len(store.texts) == len(store.metadata), "index/sidecar length mismatch"
    print(f"  [PASS] length invariant: {n} vectors == {len(store.texts)} texts "
          f"== {len(store.metadata)} metadata")

    assert store.dim == 384, f"expected dim 384, got {store.dim}"
    print(f"  [PASS] embedding dimension is {store.dim}")

    assert all(m["source_type"] == "corpus" for m in store.metadata)
    print(f"  [PASS] every chunk tagged source_type='corpus'")

    assert all(m.get("paper_id") and m.get("topic_group") for m in store.metadata)
    print(f"  [PASS] every chunk carries a paper_id and topic_group")

    # content_type is a GROWING superset (see docs/upload-visual-pipeline.md's
    # consistency contract): v1 corpus chunks were text/table; process_pdf_v2
    # (this build) keeps tables INLINE in text (the deliberate speed
    # optimization from docs/upload-visual-pipeline.md's timing decision) and
    # adds figure/formula as their own chunks -- so 'table' can legitimately
    # be ZERO now. What must always hold is that every chunk has SOME known type.
    known_types = {"text", "table", "figure", "formula"}
    assert all(m.get("content_type") in known_types for m in store.metadata)
    from collections import Counter as _C
    ctypes = _C(m["content_type"] for m in store.metadata)
    print(f"  [PASS] every chunk tagged a known content_type ({dict(ctypes)})")

    # embeddings should be unit-length (that's what makes IP == cosine).
    import numpy as np
    norms = [float(np.linalg.norm(store.index.reconstruct(i))) for i in (0, n // 2, n - 1)]
    assert all(abs(norm - 1.0) < 1e-4 for norm in norms), f"vectors not normalized: {norms}"
    print(f"  [PASS] stored vectors are unit-length (sampled norms: "
          f"{[round(x, 4) for x in norms]}) -> inner product IS cosine")

    # chunk_index should be 0..k-1 within each paper.
    from collections import defaultdict
    by_paper = defaultdict(list)
    for m in store.metadata:
        by_paper[m["paper_id"]].append(m["chunk_index"])
    for pid, idxs in by_paper.items():
        assert idxs == list(range(len(idxs))), f"{pid} chunk_index not contiguous"
    print(f"  [PASS] chunk_index is contiguous 0..k-1 within each of "
          f"{len(by_paper)} papers")


def show_overview(store):
    print("\n[2] CORPUS OVERVIEW")
    print("=" * 72)
    from collections import defaultdict, Counter

    per_paper = Counter(m["paper_id"] for m in store.metadata)
    groups = defaultdict(set)
    for m in store.metadata:
        groups[m["topic_group"]].add(m["paper_id"])

    counts = list(per_paper.values())
    print(f"  papers: {len(per_paper)}   chunks: {len(store)}   "
          f"chunks/paper: min {min(counts)}, max {max(counts)}, "
          f"avg {sum(counts) / len(counts):.0f}")

    pairs = {g: p for g, p in groups.items() if len(p) == 2}
    singles = {g: p for g, p in groups.items() if len(p) == 1}
    print(f"\n  same-topic PAIRS ({len(pairs)}) -- the plagiarism false-positive set:")
    for g, papers in sorted(pairs.items()):
        print(f"    {g:32s} {' + '.join(sorted(papers))}")
    print(f"\n  singletons ({len(singles)}): {', '.join(sorted(singles))}")


def demo_searches(store, pipeline):
    print("\n[3] SEMANTIC SEARCH DEMO  (which chunks a query retrieves)")
    print("=" * 72)
    queries = [
        "How does the self-attention mechanism work in transformers?",
        "predicting mid-price movements in a limit order book with deep learning",
        "geohash indexing for spatial databases",
        "learning word vector representations from text",
    ]
    vecs = pipeline.model.encode(queries, normalize_embeddings=True)
    for q, v in zip(queries, vecs):
        show_hits(store, q, v, k=3)


def demo_same_topic_pair(store):
    print("\n[4] SAME-TOPIC PAIR CHECK  (preview of Day 11 false positives)")
    print("=" * 72)
    print("  Take a chunk from one paper, find its nearest chunk in a DIFFERENT")
    print("  paper. For a same-topic pair, that neighbor should be its partner --")
    print("  genuine topical overlap between two independent papers.\n")

    # (paper A, its same-topic partner B, human label)
    trials = [
        ("1512.03385", "1409.1556", "ResNet vs VGG (image classification CNNs)"),
        ("1301.3781", "1607.04606", "word2vec vs fastText (word embeddings)"),
        ("1706.03762", "1810.04805", "Transformer vs BERT (transformer architecture)"),
    ]
    for paper_a, partner_b, label in trials:
        # find a chunk belonging to paper A, roughly mid-document
        idxs = [i for i, m in enumerate(store.metadata) if m["paper_id"] == paper_a]
        probe = idxs[len(idxs) // 2]
        vec = store.index.reconstruct(probe)

        # Search wide: a paper's OWN chunks are its nearest neighbors, so we need
        # enough results to reach past them to the first chunk from another paper.
        hits = store.search(vec, k=len(store))
        cross = next((h for h in hits if h["metadata"]["paper_id"] != paper_a), None)
        print(f"  {label}")
        if cross is None:
            print(f"    probe chunk from {paper_a}  ->  no other paper retrieved\n")
            continue
        got = cross["metadata"]["paper_id"]
        mark = "<-- partner, as expected" if got == partner_b else "(a different paper)"
        print(f"    probe chunk from {paper_a}  ->  nearest OTHER paper: "
              f"{got}  cos={cross['score']:.3f}  {mark}\n")


def check_roundtrip(store):
    print("\n[5] SAVE/LOAD ROUND-TRIP")
    print("=" * 72)
    with tempfile.TemporaryDirectory() as d:
        store.save(d)
        reloaded = FaissStore.load(d)
    assert len(reloaded) == len(store)
    probe = store.index.reconstruct(0)
    a = store.search(probe, k=1)[0]
    b = reloaded.search(probe, k=1)[0]
    assert a["text"] == b["text"] and abs(a["score"] - b["score"]) < 1e-6
    print(f"  [PASS] saved and reloaded {len(reloaded)} vectors; identical top hit "
          f"(cos={b['score']:.3f})")


# ----------------------------------------------------------------------------- #

def main():
    if not os.path.exists(os.path.join(INDEX_DIR, "corpus.index")):
        print(f"No index found in {INDEX_DIR}/. Run:  python build_index.py")
        sys.exit(1)

    store = FaissStore.load(INDEX_DIR)

    # Explore mode: a query was passed on the command line.
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        print(f"Loaded corpus index: {len(store)} chunks from "
              f"{len({m['paper_id'] for m in store.metadata})} papers.")
        pipeline = IngestionPipeline()
        v = pipeline.model.encode([query], normalize_embeddings=True)[0]
        show_hits(store, query, v, k=5)
        return

    # Full report mode.
    print(f"Loaded corpus index from {INDEX_DIR}/  ({len(store)} vectors)")
    check_integrity(store)
    show_overview(store)
    pipeline = IngestionPipeline()  # loads the model, needed for encoding queries
    demo_searches(store, pipeline)
    demo_same_topic_pair(store)
    check_roundtrip(store)
    print("\n" + "=" * 72)
    print("All checks passed. Index is verified and searchable.")


if __name__ == "__main__":
    main()
