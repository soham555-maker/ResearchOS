"""
Retrieval evaluation — the numbers behind every Day 4 decision.

Not a unit test: a benchmark. test_retrieval.py asserts structural invariants
(filters filter, floors floor); this script MEASURES retrieval quality against
a gold set (eval_questions.json) of questions with known source papers, so
decisions like "use the BGE query prefix" and "text_threshold = X" are backed
by hit-rates and score distributions instead of intuition. Day 11 reuses this
exact methodology for the plagiarism threshold.

Relevance proxy: a chunk counts as "relevant" if it comes from one of the
question's expected papers. Coarse — not every chunk of the right paper
answers the question — but it's cheap, objective, and plenty for calibrating
thresholds and comparing variants. Honest limit, worth stating.

Three modes:

  python eval_retrieval.py prefix   # A/B: bare vs. BGE-prefixed query embedding
  python eval_retrieval.py scores   # relevant-vs-irrelevant score distributions
  python eval_retrieval.py gold     # (default) full Retriever vs. the gold set
"""

import json
import sys
from collections import defaultdict

from engine.ingest import IngestionPipeline
from engine.vector_store import FaissStore
from engine.retrieval import Retriever, RetrievalConfig, BGE_QUERY_PREFIX

QUESTIONS_PATH = "eval_questions.json"
INDEX_DIR = "index"


def load_everything():
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)
    store = FaissStore.load(INDEX_DIR)
    print(f"Loaded {len(questions)} gold questions, index of {len(store)} chunks. "
          f"Loading embedding model...")
    pipeline = IngestionPipeline()
    return questions, store, pipeline.model


def in_corpus(questions):
    return [q for q in questions if q["expected_paper_ids"]]


def out_of_corpus(questions):
    return [q for q in questions if not q["expected_paper_ids"]]


# --------------------------------------------------------------------------- #
# mode: prefix — does the BGE query instruction earn its keep?
# --------------------------------------------------------------------------- #

def run_prefix_experiment(questions, store, model):
    """
    For every in-corpus question, embed it BARE and PREFIXED, search the full
    index each way, and compare: hit@1 / hit@5 on the expected paper, plus the
    rank and score of the first relevant chunk. The variant that wins becomes
    the Retriever's default; the margin is the interview evidence.
    """
    gold = in_corpus(questions)
    variants = {"bare": "", "prefixed": BGE_QUERY_PREFIX}
    stats = {name: {"hit1": 0, "hit5": 0, "first_ranks": [], "first_scores": []}
             for name in variants}

    print("\nPREFIX EXPERIMENT — bare vs. instruction-prefixed query embedding")
    print("=" * 78)
    header = (f"{'question':44s}  "
              f"{'bare rank@1':>12s}  {'prefixed rank@1':>16s}")
    print(header)
    print("-" * 78)

    for q in gold:
        expected = set(q["expected_paper_ids"])
        row = {}
        for name, prefix in variants.items():
            vec = model.encode([prefix + q["question"]],
                               normalize_embeddings=True)[0]
            hits = store.search(vec, k=len(store))  # full ranking
            first = next((r for r, h in enumerate(hits, start=1)
                          if h["metadata"]["paper_id"] in expected), None)
            s = stats[name]
            if first == 1:
                s["hit1"] += 1
            if first is not None and first <= 5:
                s["hit5"] += 1
            if first is not None:
                s["first_ranks"].append(first)
                s["first_scores"].append(hits[first - 1]["score"])
            row[name] = first
        print(f"{q['question'][:44]:44s}  "
              f"{str(row['bare']):>12s}  {str(row['prefixed']):>16s}")

    n = len(gold)
    print("-" * 78)
    for name, s in stats.items():
        mean_rank = (sum(s["first_ranks"]) / len(s["first_ranks"])
                     if s["first_ranks"] else float("nan"))
        mean_score = (sum(s["first_scores"]) / len(s["first_scores"])
                      if s["first_scores"] else float("nan"))
        print(f"{name:9s}  hit@1 {s['hit1']}/{n}  hit@5 {s['hit5']}/{n}  "
              f"mean rank of first relevant: {mean_rank:.2f}  "
              f"mean score of first relevant: {mean_score:.3f}")
    print("\n(rank@1 column = rank of the first chunk from the expected paper; "
          "1 is perfect)")


# --------------------------------------------------------------------------- #
# mode: scores — where do relevant and irrelevant scores actually live?
# --------------------------------------------------------------------------- #

def _percentiles(values):
    if not values:
        return "  (none)"
    vs = sorted(values)

    def pct(p):
        return vs[min(len(vs) - 1, int(p / 100 * len(vs)))]

    return (f"  n={len(vs):4d}  min={vs[0]:.3f}  p25={pct(25):.3f}  "
            f"p50={pct(50):.3f}  p75={pct(75):.3f}  max={vs[-1]:.3f}")


def _histogram(values, lo=0.30, hi=0.90, step=0.05, width=50):
    lines = []
    if not values:
        return "  (none)"
    bucket = lo
    while bucket < hi:
        count = sum(1 for v in values if bucket <= v < bucket + step)
        bar = "#" * min(width, count)
        lines.append(f"  {bucket:.2f}-{bucket + step:.2f}  {count:4d}  {bar}")
        bucket += step
    return "\n".join(lines)


def run_score_study(questions, store, model, top_n=40):
    """
    For each in-corpus question (prefixed embedding — the winner of the prefix
    experiment), take the top-N ranked chunks and drop each score into one of
    four buckets by (modality, relevant?). Relevant = from an expected paper.
    Only the top of the ranking matters: that's the zone a threshold has to
    separate. Then show what out-of-corpus questions score, since those are
    exactly what the threshold must keep out.
    """
    buckets = defaultdict(list)  # (content_type, relevant) -> [scores]

    for q in in_corpus(questions):
        expected = set(q["expected_paper_ids"])
        vec = model.encode([BGE_QUERY_PREFIX + q["question"]],
                           normalize_embeddings=True)[0]
        for hit in store.search(vec, k=top_n):
            m = hit["metadata"]
            relevant = m["paper_id"] in expected
            buckets[(m["content_type"], relevant)].append(hit["score"])

    print("\nSCORE DISTRIBUTIONS — top "
          f"{top_n} chunks per in-corpus question, prefixed queries")
    print("=" * 78)
    for ctype in ("text", "table"):
        for relevant in (True, False):
            label = f"{ctype:5s} / {'RELEVANT  ' if relevant else 'irrelevant'}"
            print(f"\n  {label}{_percentiles(buckets[(ctype, relevant)])}")
            print(_histogram(buckets[(ctype, relevant)]))

    print("\nOUT-OF-CORPUS QUESTIONS — top-3 scores each "
          "(what the threshold must reject)")
    print("=" * 78)
    for q in out_of_corpus(questions):
        vec = model.encode([BGE_QUERY_PREFIX + q["question"]],
                           normalize_embeddings=True)[0]
        top = store.search(vec, k=3)
        scored = ", ".join(
            f"{h['score']:.3f} ({h['metadata']['content_type']}, "
            f"{h['metadata']['paper_id']})" for h in top)
        print(f"  {q['question'][:52]:52s}  {scored}")

    print("\nRead the gap: the threshold goes where RELEVANT stays above and "
          "out-of-corpus/irrelevant falls below, leaning toward recall.")


# --------------------------------------------------------------------------- #
# mode: gold — the full Retriever against the gold set
# --------------------------------------------------------------------------- #

def run_gold_eval(questions, store, model, reranker=None):
    """
    The Day 4 milestone check. For every in-corpus question: does the merged,
    thresholded result set contain the expected paper (hit@any), and is the
    top chunk from it (hit@1)? For every out-of-corpus question: did the floor
    fire (low_confidence=True)? Prints per-question rows and a summary.

    reranker: pass a reranker.Reranker to evaluate the full Phase-2 pipeline
    (rerank gate at rerank_threshold); None evaluates Phase-1 hybrid.
    """
    retriever = Retriever(store, model, reranker=reranker)
    cfg = retriever.config
    if reranker is not None:
        print(f"\nGOLD-SET EVAL — Hybrid + RERANK ({reranker.model_name}): "
              f"rerank_threshold={cfg.rerank_threshold}, pool={cfg.rerank_pool}, "
              f"max_final_k={cfg.max_final_k}, floor {cfg.floor_k}")
    else:
        print(f"\nGOLD-SET EVAL — Hybrid Retriever: text_threshold={cfg.text_threshold}, "
              f"table_threshold={cfg.table_threshold}, max_final_k={cfg.max_final_k}, "
              f"floor {cfg.floor_k} (BM25+RRF fusion)")
    print("=" * 78)

    hit1 = hitany = 0
    table_questions_with_table_chunk = table_questions = 0
    chunk_counts = []
    gold = in_corpus(questions)

    for q in gold:
        expected = set(q["expected_paper_ids"])
        result = retriever.retrieve(q["question"])
        chunks = result["chunks"]
        chunk_counts.append(len(chunks))

        papers = [h["metadata"]["paper_id"] for h in chunks]
        q_hit1 = bool(papers) and papers[0] in expected
        q_hitany = any(p in expected for p in papers)
        hit1 += q_hit1
        hitany += q_hitany

        if q["kind"] == "table":
            table_questions += 1
            if any(h["metadata"]["content_type"] == "table"
                   and h["metadata"]["paper_id"] in expected for h in chunks):
                table_questions_with_table_chunk += 1
            # process_pdf_v2 keeps tables INLINE in text chunks (see
            # docs/upload-visual-pipeline.md's timing decision) -- a build
            # made with it has ZERO content_type=='table' chunks by design,
            # so the metric above is structurally 0/N and NOT a quality
            # signal for such a build. hit@1/hit@any above (same questions)
            # remain the real correctness check either way.

        mark = "ok " if q_hitany else "MISS"
        flag = " LOW-CONF" if result["low_confidence"] else ""
        top = (f"{papers[0]} score={chunks[0]['score']:.3f}"
               if chunks else "(empty)")
        print(f"  [{mark}] top={'Y' if q_hit1 else 'n'} "
              f"n={len(chunks):2d}{flag}  {q['question'][:48]:48s} -> {top}")

    print("-" * 78)
    ooc_correct = 0
    ooc = out_of_corpus(questions)
    for q in ooc:
        result = retriever.retrieve(q["question"])
        good = result["low_confidence"]
        ooc_correct += good
        mark = "ok " if good else "FAIL"
        top_score = (f"{result['chunks'][0]['score']:.3f}"
                     if result["chunks"] else "none")
        print(f"  [{mark}] low_confidence={result['low_confidence']}  "
              f"n={len(result['chunks'])}  top score={top_score}  "
              f"{q['question'][:48]}")

    n = len(gold)
    print("=" * 78)
    print(f"  hit@1  {hit1}/{n}  ({100 * hit1 / n:.0f}%)   "
          f"hit@any {hitany}/{n}  ({100 * hitany / n:.0f}%)   "
          f"[milestone: hit@any >= 80%]")
    if table_questions:
        note = (" (structurally 0 with process_pdf_v2 -- tables are inline "
                 "in text now; see hit@1/hit@any above for the real signal)"
                if table_questions_with_table_chunk == 0 else "")
        print(f"  table questions retrieving a relevant TABLE chunk: "
              f"{table_questions_with_table_chunk}/{table_questions}{note}")
    print(f"  chunks per question: min {min(chunk_counts)}, "
          f"max {max(chunk_counts)}, "
          f"mean {sum(chunk_counts) / len(chunk_counts):.1f}")
    print(f"  out-of-corpus tripping low_confidence: {ooc_correct}/{len(ooc)}")


# --------------------------------------------------------------------------- #

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "gold"
    questions, store, model = load_everything()
    if mode == "prefix":
        run_prefix_experiment(questions, store, model)
    elif mode == "scores":
        run_score_study(questions, store, model)
    elif mode == "gold":
        reranker = None
        if "rerank" in sys.argv[2:]:  # `gold rerank` = full Phase-2 pipeline
            from engine.reranker import Reranker
            reranker = Reranker()
        run_gold_eval(questions, store, model, reranker=reranker)
    else:
        print(f"unknown mode '{mode}' — use: prefix | scores | gold [rerank]")
        sys.exit(1)


if __name__ == "__main__":
    main()
