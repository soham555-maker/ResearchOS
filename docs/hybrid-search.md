# Hybrid Search + Reranking (design + build plan)

Status: **Phase 1 (hybrid BM25 + RRF) and Phase 2 (cross-encoder reranking) both DONE + measured (2026-07-10).** Scope: **both the shared corpus (`retrieval.py`) and user uploads (`documents.py`)**. Concept primer (dense vs keyword, RRF, cross-encoders) was explained in chat; this doc is the plan + record.

> **Phase 2 (Step 2b) result — shipped and verified:**
> - New `reranker.py` (`Reranker` over `CrossEncoder`, ms-marco-MiniLM); ONE instance loaded at startup serves both paths (scores commensurable at merge). `/health` reports it.
> - `Retriever.retrieve`: fused pool (top 15) → rerank → keep ≥ `rerank_threshold` → cap 12 → floor+flag. `documents.hybrid_search`: same gate via the shared instance (no floor — uploads may contribute nothing; the corpus owns the floor). Pre-rerank cosine preserved on hits as `dense_score`.
> - **Recalibrated confidence gate: `rerank_threshold = -6.0`** — mid-gap of the measured separation (worst in-corpus top **−2.00** vs best OOC top **−9.92**), ~±4 logits of margin each side vs cosine's ±0.01. One threshold for all modalities (the cross-encoder scores content, so the per-modality cosine split doesn't apply).
> - **Gold set through the full pipeline (`eval_retrieval.py gold rerank`): hit@any 21/21, hit@1 20/21 (exactly as Step 2a predicted), OOC 3/3** with top scores −9.92/−10.78/−11.20 — far below the gate. Context is adaptive again in a meaningful way: the hardest question (GAN minimax, top −2.00) keeps 4 chunks instead of padding to 12.
> - Deterministic rerank-gate tests via a `FakeReranker` in `test_retrieval.py` §6 and `test_documents.py` §5 (no model download in tests). All 7 suites green. Live verified: in-corpus cited (top source rerank score 6.66), OOC refused, upload path reranked + merged + cited, delete clean.
> - `rerank_analysis.py` stays as the Step-2a rank-change probe (τ / top-1 change metrics the gold eval doesn't compute); `eval_retrieval.py gold rerank` is the ongoing regression check.

> **Phase 1 result (measured on the gold set, `eval_retrieval.py gold`):**
> - **hit@any 21/21 (100%)** — no recall regression; every expected paper still retrieved.
> - **hit@1 20/21 (95%)** — down from dense-only's 21/21 by exactly one: *"what size conv filters does VGG use"* now ranks a ResNet chunk #1 (ResNet cites VGG and both discuss 3×3 filters, so BM25's tokens match both — a same-topic-pair swap at rank 1). The VGG paper is still in the set. **This is the textbook case Phase-2 reranking fixes** (a cross-encoder reads content, not token overlap).
> - **OOC low_confidence 3/3** — refusal gate intact.
> - **Keyword precision demonstrated:** for a rare-token query ("AdaMax"), BM25's top-5 are all the correct paper with strong scores while dense-only let in 2 topical distractors (ResNet, Transformer) at ranks 3/5; RRF promotes the agreed chunks and demotes the distractors.
> - Files: new `hybrid.py` (tokenize + `rrf_fuse`, pure) + `test_hybrid.py`; `KeywordIndex` (BM25) in `retrieval.py`; `FaissStore` gained `index` on hits + `hit_for_index()`; `documents.hybrid_search`; `api.py` `/chat` uses it. `rank-bm25` added to requirements. All 7 suites green; live end-to-end verified.

## Goal

Upgrade retrieval from pure semantic (dense) search to a **hybrid + reranked** pipeline:

```
query
 ├─ dense  (bge-small + FAISS / brute-force cosine)  → top-N candidates
 └─ sparse (BM25 keyword)                             → top-N candidates
        ↓  Reciprocal Rank Fusion (RRF)
   fused candidate pool (~30)
        ↓  cross-encoder reranker (query,doc scored together)
   reordered by true relevance
        ↓  threshold + cap + floor + low_confidence   (same contract, new score scale)
   top-k → generation
```

### Locked decisions

| Question | Decision |
|---|---|
| Scope | **Corpus AND uploads.** Both paths get hybrid + rerank. |
| Reranker model | **`cross-encoder/ms-marco-MiniLM-L-6-v2` only** (~22M, ~90MB, deploy-friendly). No conflict with `bge-small` — different jobs (bge embeds, ms-marco reranks), both just loaded once at startup. (Revised 2026-07-10 from "benchmark both" — user chose the light model outright.) |
| **Ship the reranker at all?** | **Decide from data** — Phase 2 opens with a rank-change measurement gate (below). If reranking barely reorders what hybrid already produces, it's churn and we DON'T ship it; hybrid alone stands. |
| Keyword engine | **`rank-bm25` (BM25Okapi), pure-Python, in-memory** — no new infra, consistent with the flat-FAISS/no-extra-service philosophy. Corpus BM25 built once at startup; per-user BM25 built on the fly (small N). |
| Fusion | **RRF (k=60)** — rank-based, no score-scale mixing, no tuning. |
| Where rerank runs | **Per path, independently**, then the existing merge combines them. Both paths rerank with the SAME cross-encoder, so the two reranked lists are directly comparable — `merge_extra_chunks` keeps merging by score, now the rerank score. This avoids moving the threshold/cap/floor contract out of `retrieval.py`. |

### Why this is worth it (honest version)

The corpus already scores 100% hit@1 on the gold set (`docs/rag.md §3.3`), so this is NOT about fixing broken ranking. The real wins:
1. **The refusal boundary.** `docs/rag.md §3.2` documents that the cosine threshold separating "hard in-corpus" from "out-of-corpus" is a razor-thin **0.02 gap, ~0.01 headroom**. A cross-encoder separates relevant/irrelevant far more cleanly than bge's compressed cosine band, so reranking is the principled fix for that documented fragility. **This is the headline motivation.**
2. **Uploads** aren't topically curated like the corpus → more near-miss distractors → rerank precision helps most here.
3. **Keyword-exact queries** (rare names, acronyms, exact numbers like "AdaMax", "CoinTossX", "β2 = 0.999") that dense embeddings under-weight.

And it's **measurable**: `eval_retrieval.py` + the gold set already exist, so every claim gets numbers (same evidence-driven approach as `docs/rag.md`).

## Consistency contract (what must stay true)

Extends the invariants already in `docs/upload-visual-pipeline.md`:

1. **Hit dict shape stays `{score, text, metadata}`.** After fusion/rerank, `score` is the fused/rerank score; add `dense_score` / `sparse_rank` / `rerank_score` as extra keys if useful for debugging, but the primary `score` is what everything sorts on.
2. **The retrieval contract shape is unchanged**: still threshold → cap → floor → `low_confidence` flag. Only the *signal* the threshold reads changes (cosine → rerank score) and gets recalibrated with numbers.
3. **`documents.cosine_search` output shape unchanged** so `rag.merge_extra_chunks` and generation need no branching.
4. **Corpus and upload candidates are reranked by the same cross-encoder** → their scores are commensurable → merging by score stays valid (the same "same model, same metric" argument RRF and the text/table merge already use).
5. **Models load once at startup** (embedding model + BM25 index + reranker), held for the process life, exactly like FAISS + bge today.
6. **Per-modality coverage is preserved at candidate generation** — dense text and dense table candidates are both pulled (so a table can't be crowded out of the candidate pool), then fusion + rerank do final ordering.

## Verified / to-verify facts

- `rank-bm25` — DONE in Phase 1 (in `requirements.txt`); pure Python, tiny.
- Cross-encoder reranking uses `sentence_transformers.CrossEncoder` (already have `sentence-transformers` installed) — `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2").predict([(query, doc), ...])` returns a relevance score (logit) per pair.
- Reranker weight: `ms-marco-MiniLM-L-6-v2` ≈ 22M (~90MB), on top of bge-small (~130MB) + BM25 (negligible). Light for the deploy tier.
- Rank-change metrics need a Kendall's-τ implementation: `scipy.stats.kendalltau` if scipy is present (it usually rides in with sentence-transformers/scikit-learn), else a ~10-line hand-rolled concordant/discordant-pair count — verify at build time.
- GPU present (`cuda:0`) locally → reranking is fast locally; the deploy host is CPU — Step 2a measures CPU latency-per-query, since that's what production pays.

---

## Phase 1 — Hybrid (BM25 + RRF), no reranker yet

Improves candidate *ordering* by adding keyword recall. The `low_confidence` gate stays on the existing dense cosine signal for now (Phase 2 moves it to the rerank score).

**Corpus (`retrieval.py`):**
- New `KeywordIndex` (wraps `BM25Okapi`): built from `FaissStore.texts` at load time. `tokenize(text)` = lowercase + split on `\W+`, drop empties. `search(query, k)` → ranked list aligned to the same chunk indices FAISS uses (so dense and sparse refer to the same chunks).
- `Retriever.retrieve` becomes: dense candidates (existing per-modality FAISS search, widened to top-N each) **merged** into one dense-ranked list + BM25 top-N sparse list → `rrf_fuse([dense_list, sparse_list])` → top-M pool → existing threshold/cap/floor on the underlying dense cosine of the fused items → return.
- `load_default_retriever` also builds the `KeywordIndex`.

**Uploads (`documents.py`):**
- `hybrid_search(query, query_vec, chunks, ...)` replaces/wraps `cosine_search`: brute-force cosine (existing) as the dense list + a per-request `BM25Okapi` over the user's chunk texts as the sparse list → RRF fuse → threshold → return. Same `{score, text, metadata}` output, so `merge_extra_chunks` is untouched. (Per-user N is small, so building BM25 per request is cheap.)

**New shared util** `rrf_fuse(ranked_lists, k=60)` (put it where both can import — e.g. a small `hybrid.py`, or in `retrieval.py`): takes lists of hit dicts, returns one list scored by `sum 1/(k + rank)` across the lists an item appears in, sorted desc. Pure function → unit-testable with fake lists (project convention).

**Verify Phase 1:** extend `eval_retrieval.py` with a `hybrid` mode; re-run the gold set → confirm hit@any stays 100%, and add keyword-flavored gold questions (exact names/numbers) to show sparse recall the dense-only path missed. `test_hybrid.py` for `rrf_fuse` + tokenization (pure, no model).

---

## Phase 2 — Cross-encoder reranking (`ms-marco-MiniLM`), gated on a measured rank-change number

> **STEP 2a RESULT (measured 2026-07-10, `rerank_analysis.py`, gold set, ms-marco-MiniLM on CPU, pool of top-15 fused candidates) → VERDICT: SHIP (for the refusal boundary).**
>
> | Metric | Value | Read |
> |---|---|---|
> | **mean Kendall's τ** | **0.438** (reorder intensity 0.562) | reranking substantially reorders — NOT churn |
> | **top-1 change rate** | **15/24 = 62%** | the #1 chunk changes on nearly two-thirds of questions |
> | mean rank displacement | 3.03 positions | real movement |
> | hit@1 (in-corpus) | RRF 20/21 → rerank **20/21** (unchanged) | does NOT fix the VGG same-topic miss at paper level |
> | **OOC separation (rerank score)** | worst in-corpus **−2.00** vs best OOC **−9.92** → **gap +7.92** | vs cosine's razor-thin **0.02** — the refusal boundary goes from fragile to bulletproof |
> | CPU latency/query | **~157 ms** steady-state (pool 15; 87 ms at pool 8) | modest; deploy-friendly |
>
> **Interpretation:** reranking *drastically* changes the order (τ 0.438, 62% top-1 flips), so it is emphatically not a no-op. But it does NOT improve **hit@1** — the reshuffle is mostly *within the correct paper's chunks* (right paper still on top the same 20/21; the VGG↔ResNet miss persists at paper level). The decisive win is the **OOC separation: +7.92 vs cosine's 0.02** — every in-corpus question's best chunk now out-scores every out-of-corpus question's best by ~8 logits, so a single threshold cleanly separates "answer" from "refuse." That is exactly the documented §3.2 fragility this was meant to fix. **Decision per the rule (non-trivial reorder AND OOC gap widens dramatically): proceed to Step 2b.** Caveat to keep honest: the justification is the refusal boundary (and likely better chunk-level answer grounding from the within-paper reordering, which paper-level hit@1 can't measure), NOT hit@1 — that was never the motive.

**Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2` only. It does NOT conflict with `bge-small` — they do different jobs (bge produces embeddings for candidate retrieval; ms-marco scores `(query, chunk)` pairs to reorder). Both are just loaded once at startup and held for the process. Cost is ~90MB RAM + a few ms/candidate on CPU.

### Step 2a — THE MEASUREMENT GATE (do this first; it decides whether Phase 2 ships at all)

The user's exact concern, made quantitative: **how drastically does reranking change the order that hybrid already produces?** If it barely moves things, the reranker isn't worth its weight — hybrid alone stands. So before wiring anything into the live path, run a standalone analysis over the gold set (`eval_retrieval.py rerank-analysis`) that, for each question, takes the SAME fused candidate list Phase 1 produces and compares its order **before** rerank (RRF order) vs **after** rerank (ms-marco order), reporting:

**Rank-change metrics (how much the order moves):**
1. **Kendall's τ (tau)** — of all pairs of candidate chunks, the fraction that keep the same relative order after reranking. **τ = 1** → identical order (reranker did nothing). **τ = 0** → totally reshuffled. Report the mean τ across all gold questions. Headline number: `reorder intensity = 1 − mean τ`.
2. **Top-1 change rate** — the % of questions where the #1 chunk *changed* after reranking. This is the most decision-relevant single number: if the top chunk (the one the LLM leans on hardest) rarely changes, reranking barely affects answers.
3. **Mean rank displacement @k** — average number of positions a top-k chunk moves. Concrete magnitude of the shuffle.

**Quality metrics (does the change actually help, or is it just churn?):**
4. **hit@1 / hit@any delta** vs Phase 1 — does the VGG-vs-ResNet swap (Phase 1's one hit@1 loss) *recover*? Does anything regress?
5. **OOC separation on rerank scores** — the gap between the top rerank score of in-corpus vs out-of-corpus gold questions. Phase 1's cosine gap is a razor-thin 0.02 (`docs/rag.md §3.2`); the hope is the cross-encoder's gap is much wider (the refusal-boundary win). Report the actual number.

**The decision rule (write the verdict in the doc with the real numbers):**
- **Ship it** if the reorder is *both* non-trivial *and* net-positive — e.g. top-1 changes on a meaningful share of questions (say ≥15–20%) AND (hit@1 recovers to 21/21 OR the OOC gap widens materially).
- **Don't ship it** if reranking is churn — e.g. top-1 change rate is tiny (<~10%), mean τ is very high (>~0.85), and hit@1 doesn't improve. Then the reranker only adds RAM + latency for a reshuffle nobody would notice, and Phase 1 hybrid is the final answer. (Those cutoffs are guides, not gospel — the call is made from the actual numbers.)

This step needs NO integration — just load the model, rerank the gold candidates, compute the metrics. Cheap to run, and it's the honest gate the user asked for.

### Step 2b — Integration (ONLY if 2a says ship)

- New `Reranker` wrapper over `sentence_transformers.CrossEncoder` (`rerank(query, hits, top_n)` → scores each `(query, hit["text"])` pair, sets `hit["score"] = rerank_score`, returns re-sorted). Loaded once at startup (api.py lifespan), passed into `Retriever` and `documents.hybrid_search`.
- Both the corpus and upload paths rerank their fused candidate pool with this SAME reranker → scores commensurable → `merge_extra_chunks` still merges by score correctly.
- **Recalibrate the confidence gate** on the rerank score scale (ms-marco outputs a logit; sigmoid → 0–1). Re-run the §3.2 in-vs-out analysis on rerank scores → pick the new `low_confidence` cutoff in the separation gap. `low_confidence` = top rerank score below the cutoff; floor keeps top-N (same shape). This is where the refusal-boundary hardening lands — and 2a already produced the OOC-gap number that justifies it.

**Verify Phase 2:** gold no-regression (ideally hit@1 back to 21/21); OOC gap wider than Phase 1; a formula/figure/upload query still cites correctly (rerank treats them as plain hit dicts); all suites green.

---

## Deployment note (matters for tomorrow)

Reranking adds one small model (`ms-marco-MiniLM`, ~90MB) to the backend image + startup download + a few ms/candidate CPU cost over the ~12–30 candidates. Light enough for the Railway/Fly tier. Step 2a's latency-per-query measurement confirms the CPU cost is acceptable before shipping. Hybrid (Phase 1, BM25) adds negligible weight — `rank-bm25` is tiny.

## Risks & mitigations

- **Latency creep on CPU deploy** → cross-encoder over ~12–30 candidates is the cost; Step 2a measures CPU latency-per-query on the light model before shipping.
- **Building a reranker that doesn't earn its place** → Step 2a is the explicit gate: if the measured reorder is trivial and quality doesn't improve, we DON'T ship it. That's the whole point of measuring first.
- **RRF hides a strong single-method hit** → k=60 is standard and conservative; the gold-set eval catches regressions.
- **Threshold recalibration done sloppily** → it's a measured step against the gold set with recorded numbers, not a guess (same rigor as §3.2).
- **Over-engineering a corpus that's already at 100% hit@1** → acknowledged; the justification is the refusal boundary + uploads + keyword queries — and Step 2a's numbers decide it, not vibes.

## Out of scope (future)

Learned sparse retrieval (SPLADE), query expansion/rewriting, HyDE, ANN indexes for BM25/dense at scale (corpus is small — flat is correct here too), reranking the corpus+upload union in a single pass (kept as two commensurable passes for architectural simplicity).
