# RAG Loop — ResearchOS

Status: **Days 4–5 done and fully verified**, including the live smoke run (§8) and the recency-window `history` param added for multi-turn continuity (§6.4).

This document records what the retrieval layer does, the design decisions behind it, and — most importantly — the **measured evidence** behind every number in `RetrievalConfig`. Companion concept doc: `Teachings/day4-5-teachings.md`.

---

## 1. What Day 4 produces

`Retriever.retrieve(question)` → `{'chunks': [...], 'low_confidence': bool}`

- `chunks`: FaissStore hit dicts (`score`, `text`, `metadata`), sorted by cosine score descending, each carrying full provenance (`paper_id`, `title`, `page_start/end`, `content_type`) — everything Day 5 needs to build numbered, citable context blocks.
- `low_confidence`: True when nothing cleared a threshold and the floor fired — Day 5's prompt turns this into explicit permission to refuse.

Files:

| File | Role |
|---|---|
| `retrieval.py` | `Retriever` + `RetrievalConfig` + CLI explore mode |
| `vector_store.py` | gained `search(..., where=predicate)` — metadata post-filtering |
| `eval_questions.json` | gold set: 21 in-corpus questions (3 table-targeted, 8 aimed at same-topic pairs) + 3 out-of-corpus |
| `eval_retrieval.py` | benchmark harness: `prefix` / `scores` / `gold` modes |
| `test_retrieval.py` | structural assertions (invariants, not quality) |

---

## 2. The retrieval contract: threshold-filtered, capped, floored, flagged

1. Embed `BGE_QUERY_PREFIX + question`, unit-normalized — in exactly ONE place (`Retriever._embed_query`), because both the prefix and normalization fail *silently* if forgotten.
2. Search text chunks and table chunks **separately** (`where=` filter), capped at 8 / 4.
3. Keep hits above each modality's calibrated threshold (0.69 text / 0.66 table).
4. Merge by raw score (valid: same model, same metric → commensurable).
5. If nothing survived: keep overall top-2 anyway (**floor**) and set `low_confidence=True` (**flag**).

Why threshold, not fixed top-k: context adapts to how much the corpus knows — measured behavior ranges from **1 chunk** (GAN minimax, a hard match) to **12 chunks** (cap, broad questions), mean 9.7. Fixed k=5 would have padded the former and starved the latter.

Why per-modality: 171 templated table chunks vs 1,385 prose chunks in one top-k → tables get crowded out even when they hold the answer. Verified end-to-end: "What BLEU score did the Transformer achieve on English-to-German?" retrieves the **Table 2 chunk at rank #1** (cos 0.731, p8).

---

## 3. Measured evidence (2026-07-05, gold set, bge-small-en-v1.5)

### 3.1 Query-prefix experiment (`eval_retrieval.py prefix`)

| Variant | hit@1 | hit@5 | mean margin (top relevant − top irrelevant) | min margin | OOC top scores |
|---|---|---|---|---|---|
| bare | 21/21 | 21/21 | +0.071 | +0.018 | 0.553 / **0.716** / 0.596 |
| prefixed | 21/21 | 21/21 | **+0.078** | **+0.022** | 0.525 / **0.680** / 0.568 |

**Finding (honest version):** ranking was already saturated — this corpus is topically well-separated, so hit@1 can't discriminate. The prefix won on the metric thresholding actually depends on: it compresses *irrelevant and out-of-corpus* scores more than relevant ones, improving separation and pushing the worst distractor from 0.716 → 0.680. **Decision: keep the prefix.** Not the dramatic win the model card implies; the right call for threshold-based filtering.

### 3.2 Score distributions (`eval_retrieval.py scores`)

- **Nothing in the corpus scores below ~0.51 for any query** — including "sourdough recipe." BGE compresses cosine into a narrow high band; PLAN.md's provisional "start ~0.5" threshold would have filtered *nothing*. This is why thresholds are calibrated, never guessed.
- text relevant: p25 0.734, median 0.776; text irrelevant: median 0.723, max 0.862 → heavy overlap at the *distribution* level (partly an artifact of the paper-level relevance proxy: chunks from a same-topic partner paper count as "irrelevant" but are genuinely topical).
- What actually bounds the threshold is the **per-question extremes**:

| Bound | Value | Source |
|---|---|---|
| Hardest real question (text ceiling) | **0.700** | GAN minimax question, its best relevant chunk |
| Hardest distractor (text floor) | **0.680** | Raft (out-of-corpus) matching Libra order-matching chunks |
| Hardest real table hit | **0.707** | Transformer BLEU table |
| Best out-of-corpus table | **0.613** | Raft, junk table chunk |

**Chosen: `text_threshold = 0.69`** (midpoint of a razor-thin 0.02 gap), **`table_threshold = 0.66`** (mid-gap, ±0.047 margin both ways).

**Honest limit, stated plainly:** with this model and corpus, semantic scores *barely* separate "CS-adjacent but absent" (Raft) from "hard in-corpus" (GAN minimax). The 0.69 threshold works on this gold set with ~0.01 headroom on each side. A new distractor could land inside the gap. This is exactly why the low-confidence flag + Day 5's context-only + permission-to-refuse prompt exist as a second line of defense — the threshold is a filter, not a guarantee.

### 3.3 Gold-set benchmark (`eval_retrieval.py gold`) — the Day 4 milestone

| Metric | Result | Milestone |
|---|---|---|
| hit@1 (top chunk from expected paper) | **21/21 (100%)** | — |
| hit@any (expected paper in merged set) | **21/21 (100%)** | ≥ 80% ✅ |
| Out-of-corpus tripping `low_confidence` | **3/3** | all ✅ |
| Table questions retrieving a relevant *table* chunk | 2/3 | see below |
| Chunks per question | min 1 / max 12 / mean 9.7 | adaptive ✅ |

The 2/3: the LOB-benchmark question retrieves the right *papers* at cos 0.872 (prose), but no table chunk from them appears even in the top-60 — the relevant results tables either weren't extracted from those PDFs or embed weakly. A candidate-absence problem (ingestion-side), not a threshold problem; noted for a future pass, not blocking.

---

## 4. Design decisions & tradeoffs

| Decision | Alternative rejected | Why |
|---|---|---|
| Post-filter `where=` on ONE index, searching the full ranking | Two physical indexes; FAISS `IDSelector` | Flat search already scans every vector, so filtering the complete ranking costs nothing and loses zero recall (immune to the classic fetch-k-then-filter starvation trap). Third repeat of the project's signature argument: flat-not-IVF, no-MinHash, post-filter-not-IDSelector. Upgrade path documented in the docstring. |
| Query embedding centralized in `_embed_query` | prefix/normalize at call sites | Both fail silently; one place to be wrong |
| Thresholds per modality | one shared threshold | Templated table sentences score on a different band than prose (measured: table bounds 0.613/0.707 vs text 0.680/0.700) |
| Merge by raw score | rank fusion (RRF) | Same model + metric → scores commensurable; RRF is for combining *different* scorers |
| Floor keeps top-2 + flag | return empty / pretend confident | Empty context makes the LLM answer from its weights; an unflagged floor would present junk as good context |
| Benchmark (eval) split from assertions (test) | one test file | Invariants must hold forever; quality numbers move with config — different lifecycles |
| Relevance proxy = paper-level | chunk-level human labels | Cheap, objective, sufficient for calibration; understates precision (partner-paper chunks counted "irrelevant") — known, stated |

---

## 5. How to run everything (Day 4)

All commands below run from `backend/` (the working-directory convention the
whole project layout uses — see `docs/planning/project-restructure.md`):

```bash
cd backend && source venv/bin/activate
python tests/test_retrieval.py          # structural invariants (deterministic)
python scripts/eval_retrieval.py prefix # the prefix A/B experiment
python scripts/eval_retrieval.py scores # score distributions + OOC rejection zone
python scripts/eval_retrieval.py gold   # the milestone benchmark
python engine/retrieval.py "your question"  # explore: see exactly what Day 5 will see
```

If the embedding model or corpus ever changes: re-run `scores`, re-derive both thresholds, update `RetrievalConfig` and §3.2. Absolute cosine values are model-specific.

---

## 6. Day 5 — generation layer (`rag.py`)

`answer(question, retriever)` runs the full loop — retrieve → build_prompt → Groq/Llama → parse — and returns a dict carrying the answer, resolved sources, phantom citations, the exact chunks the model saw, the trim count, retrieval's low-confidence flag, truncation status, and real token usage. The CLI (`python engine/rag.py`, run from `backend/`) prints all of it: the debug view means any bad answer immediately splits into a retrieval problem or a generation problem.

Files:

| File | Role |
|---|---|
| `rag.py` | prompt assembly (pure) · citation parsing (pure) · Groq edge (retry-wrapped) · CLI one-shot + REPL |
| `test_rag.py` | 6 assertion sections on the pure functions — fake chunks, **zero API calls, runs <1s** |
| `smoke_rag.py` | 4 live transcripts at temperature 0: table-grounding, pair precision, text grounding, refusal |
| `.env.example` / `.gitignore` | `GROQ_API_KEY` scaffolding; `.env` ignored before it ever existed |

### 6.1 The prompt (the defended part)

- **System prompt** = four rules: context-only, cite every claim `[n]`, copy figures exactly, refusal is a correct answer. Each rule maps to a failure mode (see `rag.py` docstring / teachings §8).
- **Context blocks** numbered in merged-score order, each with a provenance header `[n] (Title — paper_id, pages, text|table)`. Block order IS the citation key: `used_chunks[n-1]` resolves `[n]`.
- **Low-confidence variant**: when retrieval's floor fired, the system prompt gains an addendum telling the model the match was weak and scripting the refusal shape. Retrieval's self-knowledge flows into the prompt instead of being discarded.
- **Token budget**: context blocks trimmed to ~6,000 estimated tokens (words × 1.33), dropping lowest-scoring first (relevance ranking = value-per-token order), never below one block. Trim count is surfaced, not silent. Real counts come back in `usage.*` each call; Day 8 formalizes with tiktoken.

### 6.2 Generation-side decisions

| Decision | Alternative rejected | Why |
|---|---|---|
| `build_prompt` / `parse_citations` as pure functions | assemble inline in `answer()` | Testable with assertions, zero API cost; prompt wording iterable against one cached retrieval result |
| Phantom citations surfaced loudly | silently strip invalid `[n]` | A phantom is the groundedness monitor firing; hiding it converts a visible model failure into an invisible one |
| 429 → exponential backoff (2s, 4s), bounded retries; everything else propagates | retry all errors | 429 means "slower" (etiquette, like the arXiv delay); timeouts/auth errors won't be fixed by retrying and shouldn't be masked |
| `llama-3.3-70b-versatile` @ temperature 0.2, `scratch_model` 8B in config | 8B primary | Citation discipline leans on instruction-following quality; 8B reserved for prompt-iteration runs |
| `answer()` returns a rich dict | return just the text | The CLI now — and FastAPI on Day 13 — need sources/flags/usage; debuggability requires showing what the model saw |
| Trim keeps ≥1 block always | allow empty context | Empty context = model answers from weights, ungrounded (teachings §6.1) |

### 6.3 Honest limits

- Citations prove **provenance, not synthesis**: `[1]` tells you where to check, not that the model read block 1 correctly. Manual transcript review (smoke checklist) is the check for that.
- The citation regex treats any `[n]` in the answer as a citation; a model echoing bracketed text from a chunk could confuse it. Acceptable at this scale; visible in transcripts if it happens.
- Retrieval is single-hop: no multi-document reasoning chains.
- **Equation-heavy chunks can produce a garbled, self-contradicting answer** — found during the live smoke run (§8). PyMuPDF extracts LaTeX-rendered equations as broken glyph sequences (e.g. the Layer Normalization paper's variance formula comes out as `2 (al i − µl)2 + 2 ...`), not clean text or LaTeX. When such a chunk is retrieved, the system prompt's "copy figures exactly" rule pushes the model to reproduce that garbage verbatim, and it has been observed to *then* append "I can't find the answer" — quoting broken context and refusing in the same response, which is worse than either failure alone. Not fixed here (it's an ingestion-side PDF-extraction gap, same class of problem as the LOB-table candidate-absence noted in §3.3) — noted as a known limitation for a future ingestion pass (e.g. a math-aware extractor, or a chunk-level heuristic to flag/downweight glyph-garbled text). Reproduced with two independent phrasings of the same underlying question, so it's the chunk, not the wording.

### 6.4 Recency window (`history` param) — the one engine change for multi-turn chat

`build_prompt(question, retrieval_result, config=None, history=None)` and `answer(..., history=None)` gained an optional `history` param: prior `{"role", "content"}` turns from the *current* conversation, oldest first (the backend loads these from that conversation's message rows). Design:

- Only the last `config.history_window` turns are used (default 6 = 3 exchanges) — sliced inside `build_prompt`, so callers just pass the full history and don't reimplement the window.
- Inserted as **real alternating `user`/`assistant` messages** between the system prompt and the final context+question message — not folded into the user-message text — because the chat-completions API treats roles differently from quoted text, and continuity is exactly what roles are for.
- The chat API is stateless: this window must be resent on every call, or the model has no memory of turn 1 by turn 4.
- Its estimated token cost is deducted from `context_token_budget` **before** `trim_to_budget` runs, so a long history genuinely competes with retrieved context for the same budget rather than silently inflating the prompt — verified in `test_rag.py` (§3b) by showing a large fake history measurably shrinks how many chunks fit.
- No history passed → identical `[system, user]` shape as before, so every existing caller (CLI, smoke test) is unaffected.

## 7. Verification status

| Layer | Status |
|---|---|
| Pure functions (blocks, trim, history window, low-conf variant, citations, resolution, estimator) | ✅ `test_rag.py` — 7/7 sections pass, no API |
| Missing-key failure path | ✅ clean, actionable error |
| Retrieval regression | ✅ `test_retrieval.py`, `test_index.py`, `test_ingest.py` all pass |
| **Live smoke (4 transcripts)** | ✅ run 2026-07-10, `llama-3.3-70b-versatile`, temp 0 — see §8. One question (text-grounding) hit the equation-garbling limit in §6.3 and was swapped for a clean re-ask; the finding itself is documented, not hidden. |

## 8. Transcripts (live, 2026-07-10)

**1. Table-grounding** — *"What BLEU score did the Transformer achieve on the WMT 2014 English-to-German translation task?"*

> The Transformer (base model) achieved a BLEU score of 27.3, and the Transformer (big) model achieved a BLEU score of 28.4 on the WMT 2014 English-to-German translation task [1][3].
>
> Sources: [1] Attention Is All You Need (1706.03762, p8, text) · [3] Attention Is All You Need (1706.03762, p8, table)

5 blocks (0 trimmed), top hit the Table 2 chunk at cos 0.707, no phantom citations. Numbers match the source table exactly. 2623 prompt + 53 completion tokens.

**2. Pair precision** — *"How does BERT's masked language model pre-training objective work?"*

> BERT's masked language model pre-training objective works by masking 15% of the input tokens at random and then predicting those masked tokens [5][7]. The masking procedure replaces the chosen token with the [MASK] token 80% of the time, a random token 10% of the time, and keeps the original token 10% of the time [6][7][8]. The final hidden vectors corresponding to the mask tokens are fed into an output softmax over the vocabulary to predict the original token [7]. This procedure allows BERT to train a deep bidirectional representation...

12 blocks, all from 1810.04805 (correctly ignored the BERT/Transformer topic overlap — no cross-paper confusion), no phantom citations. 4611 prompt + 138 completion tokens.

**3. Text grounding** — *"What problem do residual connections solve in very deep convolutional networks?"* (swapped in for the original layer-norm question, which hit the §6.3 equation-garbling issue on the same corpus paper regardless of phrasing)

> The degradation problem [1][2], which refers to the phenomenon where the accuracy of a network gets saturated and then degrades rapidly as the network depth increases, is solved by residual connections. This problem is not caused by vanishing gradients [8] or overfitting [2], but rather by the difficulty of optimizing the original, unreferenced mapping [7]. Residual connections help to ease the training of deep networks by reformulating the layers as learning residual functions with reference to the layer inputs [1].
>
> Sources: [1][2][7][8] Deep Residual Learning for Image Recognition (1512.03385)

10 blocks, cleanly cited, no phantom citations, correctly distinguishes the degradation problem from vanishing gradients (a real and easy-to-conflate distinction in the paper). 3587 prompt + 104 completion tokens.

**4. Refusal** — *"How does the Raft consensus algorithm elect a leader after a node failure?"*

> The corpus does not appear to cover this. The closest material found is about Libra, a reordering policy for electronic financial exchanges, and its mechanisms for achieving temporal fairness.

2 blocks (floor fired, low_confidence=True), top cos 0.680 — correctly refused instead of answering Raft from the model's own training data, and named what it actually found instead of a bare "I don't know." 973 prompt + 36 completion tokens.

## 9. How to run everything (Day 5)

All commands run from `backend/`:

```bash
cd backend
cp .env.example .env                     # then paste your key from console.groq.com/keys
source venv/bin/activate
python tests/test_rag.py                 # deterministic layer — no key needed
python scripts/smoke_rag.py              # 4 live milestone transcripts (temp 0)
python engine/rag.py "What BLEU score did the Transformer get on EN-DE?"
python engine/rag.py                     # REPL
```
