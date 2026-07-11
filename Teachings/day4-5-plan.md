# Days 4–5 Plan — Core RAG Loop

**Goal:** ask a real question about a corpus paper → get a grounded answer with a page citation, from a pipeline you can defend line-by-line.

**How this doc is organized:** §1 is where you stand. §2 is the architecture and the decisions it locks in (read this first and slowly — everything else is execution). §3–4 are the step-by-step build for Day 4 (retrieval, no LLM) and Day 5 (generation). §5 is the full "things to learn" list with *why* each matters. §6 is testing/eval. §7 is pitfalls. §8 is what this adds to the interview-defense checklist.

**The single most important framing:** Days 4–5 are really two different systems glued together.

- **Day 4 — Retrieval.** Deterministic, testable, no API key, no randomness. Question in → ranked chunks out. You can write real assertions against it.
- **Day 5 — Generation.** Non-deterministic, external dependency (Groq), rate-limited. Retrieved chunks + question in → cited answer out. You test it by inspection and smoke tests, not assertions.

Keeping them in separate modules (`retrieval.py`, `rag.py`) isn't just tidiness — it means every retrieval bug is debuggable without burning API calls, and Day 11's plagiarism threshold tuning reuses the same retrieval muscle. Build Day 4 fully and *prove it* before touching the LLM.

---

## 1. Where you stand (verified state, 2026-07-04)

| Piece | State |
|---|---|
| Ingestion pipeline (`ingest.py`) | ✅ PDF → normalized 384-dim chunks, prose + caption-first table chunks, `content_type` tagged |
| Corpus index (`index/`) | ✅ Built: **1,556 chunks** (1,385 text / 171 table) from **28 papers**, all invariants pass |
| `FaissStore` (`vector_store.py`) | ✅ add/search/save/load, cosine contract, atomic saves |
| Verification (`test_index.py`) | ✅ Integrity, overview, search demos, same-topic pairs, round-trip |

Two gaps in the existing code that Days 4–5 must address (not bugs — just features that weren't needed until now):

1. **`FaissStore.search()` can't filter by metadata.** Per-modality retrieval needs "search only `content_type == 'text'`" and "only `'table'`". Decision in §2.2.
2. **Queries are embedded bare.** `test_index.py` does `model.encode([query])` with no instruction prefix. BGE v1.5 was trained expecting short queries to be prefixed with `"Represent this sentence for searching relevant passages: "` for retrieval tasks. This is measurable, not cosmetic — §3, step 2 makes it an experiment.

---

## 2. Architecture

### 2.1 The shape of the whole loop

```
                      ┌──────────────────────────── Day 4 ────────────────────────────┐
question ──► embed ──► search text chunks ──► threshold-filter ─┐
  (BGE, query prefix)  search table chunks ─► threshold-filter ─┴─► merge by score,
                                                                    floor + cap
                      └───────────────────────────────────────────────────────────────┘
                      ┌──────────────────────────── Day 5 ────────────────────────────┐
merged chunks ──► assemble prompt ──► Groq / Llama ──► answer + [n] citations ──► map
                  (numbered context     (temperature 0.2,                        [n] back to
                   blocks + rules)       capped tokens)                          paper + pages
                      └───────────────────────────────────────────────────────────────┘
```

New files:

| File | Role |
|---|---|
| `retrieval.py` | `Retriever` class — the whole Day 4 box. Owns thresholds, modality split, merge. |
| `rag.py` | Prompt assembly + Groq call + citation mapping + CLI. The Day 5 box. |
| `eval_retrieval.py` + `eval_questions.json` | Gold-set evaluation: measures retrieval hit-rate, prints score distributions, justifies thresholds with numbers. |
| `docs/rag.md` | Write-up in the `docs/ingest.md` style (what/why/tradeoffs/defences). |

Edited files: `vector_store.py` (one small addition, §2.2), `requirements.txt` (`groq`, `python-dotenv`), `.gitignore` (`.env`), new `.env` + `.env.example`.

### 2.2 Decision: per-modality search on ONE index, via post-filtering

The options for "search only text chunks" on a FAISS index that knows nothing about metadata:

| Option | How | Verdict |
|---|---|---|
| **A. Two FAISS indexes** (one text, one table) | Split at build time | Clean searches, but complicates `FaissStore` save/load, breaks the "one shared store" that plagiarism (Days 9–10) reuses, and solves a speed problem that doesn't exist |
| **B. Post-filter a full scan** | `search(k=ntotal)`, then filter by predicate, keep top-k | ✅ **Chosen.** Flat search is already O(n) over 1,556 vectors (sub-millisecond); filtering the ranked list in Python costs nothing extra |
| **C. FAISS `IDSelector`** | Native pre-filtering via `SearchParameters` | The "proper" FAISS way, but more API surface for identical results at this scale |

**The change:** add an optional `where=` predicate to `FaissStore.search()`:

```python
def search(self, query_embedding, k=5, where=None):
    # if where is given: search k=ntotal, keep hits where where(metadata) is True,
    # truncate to k. Flat search already scans everything, so this costs nothing.
```

This is the same argument shape as flat-vs-IVF and no-MinHash: *don't add machinery to solve a scale problem you don't have.* If the corpus grew 100×, option C (or A) becomes right. Say exactly that in an interview.

### 2.3 Decision: threshold filtering with guardrails (from PLAN.md, made concrete)

Per modality:

```python
@dataclass
class RetrievalConfig:
    text_threshold: float = ???   # set from Day 4's score study — NOT trusted at 0.5
    table_threshold: float = ???  # likely different: templated sentences score differently
    max_text_k: int = 8           # cap: don't overflow the prompt
    max_table_k: int = 4
    floor_k: int = 2              # always keep the top-2 overall, even below threshold
    query_prefix: str = "Represent this sentence for searching relevant passages: "
```

The logic, per query:
1. Embed `query_prefix + question` (normalized — same one-liner as ingestion).
2. Text search (`where=content_type=='text'`) → keep hits ≥ `text_threshold`, cap at `max_text_k`.
3. Table search (`where=content_type=='table'`) → keep hits ≥ `table_threshold`, cap at `max_table_k`.
4. Merge the two lists, sort by score descending.
5. **Floor:** if the merged list is empty (hard/out-of-corpus query), keep the overall top `floor_k` anyway *and mark the result low-confidence* — Day 5's prompt uses that mark to let the model say "the corpus doesn't cover this."

Why thresholds instead of fixed top-k (the interview answer): a fixed k=5 pads easy queries with junk and starves multi-faceted queries. A threshold adapts context size to how much the corpus actually knows about the question. The cap and floor are the two failure-mode guards: prompt overflow and empty context.

Why *per-modality* (the other interview answer): table sentences are templated prose ("In this row: row_name is X, MSFT is 0.0117…"). In a single top-k they'd be systematically crowded out by natural prose even when a table literally contains the answer. Searching separately and merging guarantees a table that best answers the question is never invisible.

### 2.4 Decision: LLM = Groq official SDK, not LangChain, not raw HTTP

- **`groq` Python SDK** — a thin, official client over an OpenAI-compatible chat-completions API. It hides nothing you'd need to defend (you still write the messages, pick the model, handle errors). Raw `requests` would only re-implement retries and JSON parsing for zero learning value; LangChain is already ruled out by your own project philosophy.
- **Model: `llama-3.3-70b-versatile`** (free tier) — best free quality for grounded synthesis. Keep `llama-3.1-8b-instant` in your pocket as a fallback when rate limits bite during iteration. Model name is one config constant; verify current names/limits at console.groq.com when you get your key (they rotate deprecations).
- **`temperature=0.2`, cap `max_tokens`** (~1024). Low temperature because a RAG answerer should be boring and faithful; not 0.0 across the board, but use 0.0 while writing tests so outputs are (near-)reproducible.
- **Secrets:** `GROQ_API_KEY` in `.env`, loaded with `python-dotenv`, `.env` gitignored, `.env.example` committed with the key blanked. Never in code, never in git history.

### 2.5 Decision: prompt structure (the part you'll be asked to defend)

One system prompt + one user message. The retrieved chunks become **numbered context blocks**, and the numbering is what makes citations checkable:

```
SYSTEM:
You answer questions about a fixed corpus of research papers, using ONLY the
provided context blocks. Rules:
- Every claim must cite its source block like [1] or [2][3].
- If the context does not contain the answer, say so plainly — do not guess.
- Prefer exact numbers from the context; never invent figures.

USER:
Context:
[1] (Attention Is All You Need — 1706.03762, pages 7-8, table)
<chunk text>

[2] (BERT — 1810.04805, page 3, text)
<chunk text>

Question: <question>
```

After the model answers, `rag.py` maps every `[n]` back to `(paper_id, title, page range)` from the chunk metadata and prints a source list. **The citation isn't decoration — it's the verification mechanism**: you can open the paper at that page and check. This is what "grounded" means operationally.

Token budget (rough for now, formalized Day 8): estimate `tokens ≈ words × 1.33`; keep total context under ~6,000 estimated tokens by trimming the lowest-scoring merged chunks first. Write the budget split down when you pick it — PLAN.md flags it as an interview question.

---

## 3. Day 4 — Retrieval layer (no LLM anywhere)

### Step 1 — `FaissStore.search(where=...)` (~30 min)
Add the predicate parameter per §2.2. Then in `test_index.py`-style verification: assert a text-only search returns only `content_type=='text'`, same for table, and that an unfiltered search still matches old behavior exactly.

### Step 2 — Query-prefix experiment (~45 min, do this BEFORE fixing thresholds)
Take ~10 questions you know the corpus answers (write them while looking at the papers — e.g. "What BLEU score did the Transformer achieve on EN-DE?", "How does BERT's masked language modeling work?", "What does the KL term in a VAE loss do?"). For each, embed **with and without** the BGE query prefix and compare: top-1 paper hit-rate and the score of the best correct chunk. Keep whichever wins (expect: prefix wins on short questions). Record the numbers in `docs/rag.md`. *This is a real experiment about asymmetric retrieval, 45 minutes long, and it's exactly the kind of concrete evidence your plan values.*

### Step 3 — Score-distribution study → pick thresholds (~1 hr)
The `0.5` in PLAN.md is a placeholder. BGE cosine scores are **compressed into a narrow band** (unrelated text doesn't score near 0 — it often scores 0.4–0.6), so absolute thresholds must be calibrated per model, empirically:
- Run your gold questions + a few deliberately out-of-corpus ones ("geohash indexing", "recipe for sourdough").
- Print score distributions: relevant hits vs. irrelevant hits, text vs. table.
- Pick `text_threshold` and `table_threshold` where the distributions separate. Write down the two numbers *and the evidence*.

### Step 4 — Build `Retriever` (~2 hrs)
Implement §2.3 exactly: prefix → embed → two filtered searches → per-modality threshold → merge → floor/cap. Return rich results: `{'chunks': [...], 'low_confidence': bool}` where each chunk keeps score + full metadata (Day 5 needs pages/titles for citations).

### Step 5 — Gold-set eval, `eval_retrieval.py` (~1.5 hrs)
`eval_questions.json`: ~12–15 entries of `{question, expected_paper_id, note}` — include 2–3 table-targeted questions (BLEU tables, hyperparameter tables) and 2 out-of-corpus questions (expected: low-confidence flag). The script reports: hit@1 and hit@k per question, mean chunks returned, and the low-confidence behavior. **Milestone for Day 4: ≥80% of gold questions retrieve the right paper in the merged set, and out-of-corpus questions trip the floor path.** These numbers go straight into `docs/rag.md` and get reused as the methodology template for Day 11's plagiarism tuning.

---

## 4. Day 5 — Generation layer

### Step 1 — Groq setup (~30 min)
Sign up → API key → `.env` / `.env.example` / `.gitignore` → `pip install groq python-dotenv` → append to `requirements.txt` → hello-world completion to prove the plumbing.

### Step 2 — Prompt assembly (~1.5 hrs)
`build_prompt(question, retrieval_result)` per §2.5. Details that matter:
- Number blocks `[1]..[n]` in merged-score order; header line carries title, paper_id, page range, and `text`/`table` tag.
- Apply the rough token budget: trim lowest-score chunks if over.
- `low_confidence=True` → the system prompt gains: *"The retrieved context matched this question only weakly. If it does not actually answer the question, say the corpus does not cover it."*
- Build it as a pure function returning the messages list — testable without any API call.

### Step 3 — The `answer()` function (~1.5 hrs)
`retrieve → build_prompt → Groq → parse`. Return `{'answer', 'citations', 'chunks', 'model'}` where citations maps each `[n]` used in the answer text back to paper + pages (regex the `[n]` tokens, look up the block). Handle the three real failure modes: `429` rate limit (retry once with backoff, then a clean error message), timeout, and answers citing a block number that doesn't exist (flag it loudly — that's a groundedness bug you want to see, not hide).

### Step 4 — CLI (~1 hr)
Follow the `test_index.py` pattern:
```bash
python rag.py "What BLEU score did the Transformer get on EN-DE?"   # one-shot
python rag.py                                                        # interactive REPL
```
Print, in order: the retrieved chunks with scores (transparency — you always see what the model saw), the answer, then the resolved source list ("[1] Attention Is All You Need, pp. 7–8"). The debug view is what makes every future bad answer diagnosable in seconds: was it retrieval (wrong chunks) or generation (right chunks, wrong answer)?

### Step 5 — Milestone verification (~1 hr)
Run the whole gold set end-to-end. Check by hand: answers grounded in the cited blocks? Numbers copied, not invented? Out-of-corpus questions refused? A table question answered *from the table chunk*? Save 3–4 best transcripts (including one refusal) into `docs/rag.md` — these are your demo artifacts.

### Step 6 — `docs/rag.md` write-up (~1 hr)
Same skeleton as `docs/ingest.md`: what it produces, each decision + tradeoff, the prefix-experiment and threshold numbers from Day 4, honest limits, interview defences (§8 below is the checklist).

---

## 5. Things to learn (ordered; ~half study, half hands-on)

**Before/during Day 4:**

1. **BGE query instructions & asymmetric retrieval in practice.** You know the theory from Day 3 (§1.5). Now the practice: bge-*-v1.5 models expect retrieval *queries* (not documents) prefixed with `"Represent this sentence for searching relevant passages: "`. Understand why only the query side gets it: documents are indexed once, neutrally; the prefix steers the *query* into the region where answering passages live. Read the model card of `BAAI/bge-small-en-v1.5` (5 min).
2. **Similarity-score calibration.** Cosine values are only comparable *within one model*. BGE compresses scores into a narrow band, so "0.5 = moderately related" is folklore, not fact. The transferable skill: never pick a threshold from intuition — plot the two distributions (relevant/irrelevant) and put the cut where they separate. This exact skill is Day 11's core.
3. **Ranked-list merging.** Why can you merge text-hits and table-hits by raw score? Because both come from the same model and metric — scores are commensurable. Why might you *still* want different thresholds per modality? Because templated table sentences occupy a different region of embedding space than prose. (If scores came from different models, merging by raw score would be meaningless — you'd need rank-based fusion like RRF. Know the name, don't build it.)
4. **Metadata filtering in vector search.** The three patterns from §2.2 (separate indexes / post-filter / native pre-filter), and where each wins. In production vector DBs (pgvector, Pinecone) this is called "filtered search" and is a genuinely hard problem at scale — you get to say why it's trivial at yours.

**Before/during Day 5:**

5. **Chat-completions API anatomy.** `messages` with `system`/`user`/`assistant` roles; what the system message is for; `temperature` (sampling randomness — why low for RAG), `max_tokens` (output cap, not input), and where the context-window limit actually bites (input + output combined). This API shape is universal — Groq, OpenAI, Anthropic all speak a dialect of it.
6. **Grounded prompting.** The three mechanics that turn "LLM with pasted text" into RAG you can defend: (a) explicit *only-use-context* instruction, (b) numbered blocks so citations are mechanically checkable, (c) an explicit *permission to refuse* — models hallucinate most when they think they must answer. Understand why hallucination happens (next-token plausibility ≠ truth) so your mitigation isn't cargo cult.
7. **Rate limits & retries.** Free-tier reality: requests/min and tokens/min ceilings, `429` responses, exponential backoff, and why you retry *once or twice with a delay* rather than hammering. Ten minutes of reading, saves an evening of confusion.
8. **Secrets hygiene.** `.env` + dotenv + gitignore + `.env.example`. Also: a key that ever touches a commit is burned — revoke and reissue, don't just delete the line.
9. **Token estimation.** words × 1.33 as the interim heuristic; know that real counting (tiktoken, Day 8) exists and why budgets are in tokens not characters (the model's context window is measured in tokens).

**Optional / stretch (only if Days 4–5 land early):** streaming responses (nicer REPL feel, teaches server-sent events); merging adjacent overlapping chunks from the same paper before prompting (dedupes your 50-word overlaps).

---

## 6. Testing strategy

| Layer | How tested | Determinism |
|---|---|---|
| `search(where=...)` | assertions (only right modality returned; unfiltered unchanged) | fully deterministic |
| `Retriever` | assertions + gold-set hit-rates via `eval_retrieval.py` | fully deterministic |
| `build_prompt` | assertions (block numbering, budget trim, low-confidence variant) — pure function, no API | fully deterministic |
| `answer()` | smoke tests at temperature 0 + manual transcript review | inspect, don't assert |

The rule that keeps this cheap: **everything below the Groq call is testable for free.** If an answer is wrong, the debug view (CLI step 4) tells you which layer to blame before you spend a single extra API call.

---

## 7. Pitfalls (each of these is an hour of confusion if hit blind)

1. **Un-prefixed or un-normalized query embedding.** Both failure modes are silent — retrieval still returns *something*, just worse. Centralize query embedding in ONE place (`Retriever._embed_query`) so there's a single line to get right.
2. **Threshold too high → empty context → model freelances.** The floor (§2.3) plus the low-confidence prompt variant is the defense. Test the out-of-corpus questions explicitly.
3. **Fake citations.** The model will sometimes cite `[4]` when there are 3 blocks, or cite a block that doesn't support the claim. Detect the first mechanically (regex + range check); spot-check the second by hand in step 5. Don't silently drop bad citations — surface them.
4. **Rate-limit spiral during iteration.** You'll re-run `answer()` dozens of times while tuning the prompt. Iterate the prompt against ONE cached retrieval result (build_prompt is pure — you don't need fresh retrieval per attempt), and keep the 8B model handy for throwaway runs.
5. **Prompt overflow on multi-faceted questions.** 12 chunks × 250 words ≈ 4k tokens — fine; but table chunks can be long and a generous threshold can pass more. The budget trim in build_prompt is the guard; log when it triggers.
6. **Testing generation with temperature > 0 and wondering why results differ.** Temperature 0 for anything you want reproducible.
7. **Committing the API key.** Set up `.gitignore` *before* creating `.env`, not after.

---## 8. What Days 4–5 add to the interview-defense checklist

- [ ] Why retrieval and generation are separate modules, and how that made the system debuggable/testable (deterministic layer vs. LLM layer)
- [ ] Per-modality retrieval: why tables get their own search + threshold, and what would go wrong in a single top-k
- [ ] Threshold-vs-top-k: what adaptive context buys, and the two guardrails (floor, cap) with the failure mode each one prevents
- [ ] How the thresholds were actually chosen — score-distribution evidence, not intuition (and why absolute cosine values are model-specific)
- [ ] The BGE query prefix: what asymmetric retrieval means *operationally*, with your own before/after hit-rate numbers
- [ ] Metadata filtering on a flat index: post-filter now, `IDSelector`/partitioned indexes at scale — same "no machinery before its time" argument as flat-vs-IVF
- [ ] How groundedness is enforced (context-only instruction, numbered citations mapped back to pages, permission to refuse) and what each mechanic prevents
- [ ] Why citations make answers *verifiable*, and how the page provenance from Day 1–2 chunking is what makes them possible
- [ ] Prompt token budget: the split you chose and why (formalized Day 8)
- [ ] Honest limits: retrieval is single-hop (no multi-document reasoning chains), citations prove *provenance* not *correctness of synthesis*, and the model can still misread a correct chunk
