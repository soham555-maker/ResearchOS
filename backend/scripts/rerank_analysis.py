"""
rerank_analysis.py — Phase-2 Step 2a: the MEASUREMENT GATE (no integration).

Question it answers, quantitatively: how drastically does a cross-encoder
reranker (ms-marco-MiniLM) change the order that Phase-1 hybrid (dense+BM25+RRF)
already produces? If it barely reorders and doesn't improve quality, the
reranker is churn and shouldn't ship — hybrid alone stands.

It reproduces the Retriever's candidate generation + RRF fusion (does NOT touch
production code), reranks the fused pool per gold question, and reports:

  HOW MUCH THE ORDER MOVES
    - mean Kendall's tau (1 = identical order, 0 = fully reshuffled)
    - reorder intensity = 1 - mean tau
    - top-1 change rate (% of questions whose #1 chunk changed) -- the key number
    - mean rank displacement (avg positions a candidate moves)
  DOES THE MOVE HELP
    - hit@1 before (RRF) vs after (rerank), on in-corpus gold questions
      (hit@any is unchanged: reranking reorders the SAME candidate set)
    - OOC separation: gap between in-corpus and out-of-corpus TOP rerank scores
      (compare to cosine's razor-thin 0.02 gap from docs/rag.md §3.2)
  COST
    - CPU rerank latency per query (the deploy host is CPU)

Run:  python rerank_analysis.py
"""

import json
import time

# pyrefly: ignore [missing-import]
import numpy as np
from scipy.stats import kendalltau

from engine import hybrid
from engine.retrieval import load_default_retriever

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_POOL = 15   # rerank this many top fused candidates per query


def fused_candidates(retriever, question):
    """Reproduce Retriever.retrieve's candidate gen + RRF (no threshold/cap),
    returning the top-RERANK_POOL fused hits in fused order."""
    cfg = retriever.config
    qv = retriever.embed_query(question)
    dense_hits = (retriever._search_modality(qv, "text", cfg.candidate_k_text)
                  + retriever._search_modality(qv, "table", cfg.candidate_k_table))
    dense_by_index = {h["index"]: h for h in dense_hits}
    dense_order = [h["index"] for h in
                   sorted(dense_hits, key=lambda h: h["score"], reverse=True)]
    sparse_order = [idx for idx, _ in retriever.keyword.search(question, cfg.candidate_k_sparse)]
    fused_order, _ = hybrid.rrf_fuse([dense_order, sparse_order], k=cfg.rrf_k)
    hits = [dense_by_index[i] if i in dense_by_index
            else retriever.store.hit_for_index(i, qv)
            for i in fused_order]
    return hits[:RERANK_POOL]


def main():
    print("Loading retriever (hybrid) + reranker...")
    retriever = load_default_retriever()
    # pyrefly: ignore [missing-import]
    from sentence_transformers import CrossEncoder
    reranker = CrossEncoder(RERANK_MODEL, device="cpu")  # CPU = what the deploy host pays
    gold = json.load(open("eval_questions.json"))

    taus, top1_changed, displacements = [], 0, []
    hit1_before, hit1_after, n_incorpus = 0, 0, 0
    incorpus_top_scores, ooc_top_scores = [], []
    latencies = []

    for g in gold:
        q = g["question"]
        cand = fused_candidates(retriever, q)
        if len(cand) < 2:
            continue

        t0 = time.time()
        scores = reranker.predict([(q, h["text"]) for h in cand])
        latencies.append(time.time() - t0)

        # fused order is 0..N-1 (cand is already fused-ordered);
        # rerank order = candidates sorted by rerank score desc
        rerank_order = list(np.argsort(scores)[::-1])
        rerank_pos = [0] * len(cand)
        for new_rank, cand_i in enumerate(rerank_order):
            rerank_pos[cand_i] = new_rank

        tau, _ = kendalltau(range(len(cand)), rerank_pos)
        taus.append(tau)
        if rerank_order[0] != 0:          # fused #1 was candidate 0
            top1_changed += 1
        displacements.append(np.mean([abs(i - rerank_pos[i]) for i in range(len(cand))]))

        top_rerank_score = float(scores[rerank_order[0]])
        expected = set(g["expected_paper_ids"])
        if expected:  # in-corpus
            n_incorpus += 1
            incorpus_top_scores.append(top_rerank_score)
            if cand[0]["metadata"].get("paper_id") in expected:
                hit1_before += 1
            if cand[rerank_order[0]]["metadata"].get("paper_id") in expected:
                hit1_after += 1
        else:  # out-of-corpus
            ooc_top_scores.append(top_rerank_score)

    n = len(taus)
    mean_tau = float(np.mean(taus))
    print("\n" + "=" * 74)
    print("RANK-CHANGE ANALYSIS — Phase-1 RRF order vs ms-marco rerank order")
    print("=" * 74)
    print(f"  questions analyzed          : {n}  (pool of top {RERANK_POOL} fused candidates each)")
    print("\n  HOW MUCH THE ORDER MOVES")
    print(f"    mean Kendall's tau        : {mean_tau:.3f}   (1.0 = identical order)")
    print(f"    reorder intensity (1-tau) : {1 - mean_tau:.3f}")
    print(f"    top-1 change rate         : {top1_changed}/{n}  ({100*top1_changed/n:.0f}% of questions' #1 chunk changed)")
    print(f"    mean rank displacement    : {np.mean(displacements):.2f} positions")
    print("\n  DOES THE MOVE HELP")
    print(f"    hit@1 (in-corpus): RRF {hit1_before}/{n_incorpus}  ->  rerank {hit1_after}/{n_incorpus}")
    if incorpus_top_scores and ooc_top_scores:
        gap = min(incorpus_top_scores) - max(ooc_top_scores)
        print(f"    OOC separation (rerank score): worst in-corpus {min(incorpus_top_scores):.2f} "
              f"vs best OOC {max(ooc_top_scores):.2f}  ->  gap {gap:+.2f}")
        print(f"      (cosine's gap was a razor-thin 0.02 per docs/rag.md §3.2)")
    print("\n  COST")
    print(f"    CPU rerank latency/query  : {1000*np.mean(latencies):.0f} ms  (pool of {RERANK_POOL})")
    print("=" * 74)


if __name__ == "__main__":
    main()
