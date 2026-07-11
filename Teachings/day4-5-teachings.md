# Day 4–5 Teachings — Core RAG Loop

**Purpose of this document:** teach you the concepts underneath the Day 4–5 plan (`Teachings/day4-5-plan.md`), not just hand you code. Every section answers "why does this work this way," grounded in your actual codebase where possible. Read Part I before writing `retrieval.py` and Part II before writing `rag.py` — the standard, as always, is that you could defend every decision under questioning.

**How to use this doc:** Part I (§1–5) is the retrieval layer — fully deterministic, testable, no API. Part II (§6–12) is the generation layer — the LLM, the prompt, the operational realities. Sections 1–2 and 6–8 are load-bearing: get those wrong and the system produces *plausible-looking wrong behavior* (bad retrieval that still returns something; confident answers that aren't grounded) — the worst kind of failure, because nothing crashes. The rest is mechanical but easy to get wrong in small ways.

**The one framing to hold onto throughout:** Days 4–5 glue together two systems with opposite characters.

| | Retrieval (Day 4) | Generation (Day 5) |
|---|---|---|
| Deterministic? | Yes — same query, same chunks, forever | No — sampling, model updates |
| External dependency? | None (local model + local index) | Groq API (network, rate limits, key) |
| How you test it | Assertions + measured hit-rates | Smoke tests + reading transcripts |
| When it fails | Silently returns worse chunks | Confidently states false things |

Everything in the plan — separate modules, the eval gold set, temperature 0 for tests, the debug view in the CLI — falls out of respecting this boundary.

---

# Part I — Retrieval (Day 4)

## 1. Asymmetric retrieval, operationally: the BGE query prefix

### 1.1 From theory to practice

Day 3's teachings (§1.5) covered the *theory*: BGE-small was fine-tuned on (query, document) pairs so a short question embeds close to the long passage that answers it. Here's the part the theory section didn't cover: **the fine-tuning used an instruction prefix on the query side**, and the model card for `BAAI/bge-small-en-v1.5` tells you to reproduce it at inference time for retrieval tasks:

```
"Represent this sentence for searching relevant passages: " + your question
```

During training, query texts were fed with this prefix and passage texts without it. The prefix is effectively a *mode switch* baked into the model's learned behavior: it tells the encoder "you are embedding a search query, place it near answering passages," rather than "you are embedding a sentence, place it near similar sentences."

### 1.2 Why the prefix goes on the query only — never the documents

This trips people up, so reason it through rather than memorizing it:

- **Documents are indexed once, neutrally.** Your 1,556 corpus chunks were embedded as *passages* — plain text, no prefix — which is exactly right, and it's what `ingest.py:271-272` does (`model.encode(texts, ..., normalize_embeddings=True)`). A passage doesn't know what question will be asked of it; it just has to sit at the point in space that represents its meaning.
- **The query is the moving part.** The prefix steers the *query's* embedding into the region where answering passages live, bridging the structural gap (short question ↔ long jargon-dense paragraph). Prefixing the documents too would be actively wrong — you'd be telling the model every passage is a search query, distorting the very index you're searching against.

**A subtle consequence:** this makes query embedding and document embedding *two different operations* even though they call the same `model.encode`. Your code should reflect that — one place embeds documents (ingestion, already done), one place embeds queries (`Retriever._embed_query`, to be written), and the prefix + `normalize_embeddings=True` live in that one query place. Centralizing it isn't just tidiness: both the prefix and normalization fail *silently* if forgotten (see §1.3), so you want exactly one line in the codebase where they can be wrong.

### 1.3 What silently breaks

Your current query path — `test_index.py:198`, `pipeline.model.encode([query], normalize_embeddings=True)` — embeds the query **bare**. Nothing crashes. Retrieval still returns results, and they even look reasonable, because BGE without the prefix is still a decent symmetric embedder. What you lose is the asymmetric fine-tuning benefit — precisely the reason you chose BGE over MiniLM in the first place (Day 1–2's headline model decision). You'd be paying for the specialist model and using it in generalist mode.

This is why the plan makes it an **experiment, not an edict** (Day 4, step 2): run your gold questions with and without the prefix, compare top-1 hit-rate and best-correct-chunk scores, keep the winner, write the numbers down. Expected outcome: the prefix wins on short natural questions, and the margin is your concrete evidence. If it *doesn't* win on your corpus, that's a finding too — record it and move on. Either way you'll have measured, not assumed.

Note the pattern: this has the same shape as Day 3's normalization lesson. A one-line flag (`normalize_embeddings=True` there, the prefix string here) that changes no code paths, throws no errors, and quietly determines whether your similarity scores mean what you think they mean.

---

## 2. Similarity scores are model-specific: threshold calibration

### 2.1 The folklore mental model, and why it's wrong in practice

Cosine similarity is mathematically bounded in [-1, 1], and PLAN.md's plain-language gloss ("0 = unrelated, 1 = identical meaning") describes the *idealized* semantics. But real embedding models don't spread their outputs across that whole range. BGE — like most modern text embedders — produces vectors that occupy a **narrow cone** of the 384-dimensional space (the literature calls this *anisotropy*). The practical effect:

- Two completely unrelated texts ("sourdough recipe" vs. "self-attention mechanism") typically score **0.4–0.6**, not 0.
- Genuinely relevant query–passage pairs might score **0.6–0.8**, not 0.95.
- The *entire useful signal* lives in a compressed band maybe 0.2–0.3 wide.

So the `~0.5` starting threshold in PLAN.md is folklore — a placeholder number from the idealized model. Under real BGE score distributions, 0.5 might keep literally everything (useless as a filter) or, for another model, cut everything. **Absolute cosine values are only meaningful relative to one specific model's distribution.** Swap the embedding model and every threshold must be re-calibrated — worth saying in an interview, because it shows you understand the numbers rather than trusting them.

### 2.2 The calibration method (the transferable skill)

Never pick a threshold from intuition. The method — which you'll use *twice*, here and again on Day 11 for plagiarism:

1. Assemble queries with known answers (your gold set) and queries with known *non*-answers (out-of-corpus questions: "geohash indexing", "sourdough recipe").
2. Run them all; collect scores of **relevant hits** (right paper, actually answers) and **irrelevant hits** (everything else) into two piles.
3. Look at the two distributions — even just printed as sorted lists or a crude text histogram. If retrieval is working, they separate: relevant hits cluster higher, irrelevant lower, with some overlap zone.
4. Put the threshold in the separation gap, and *note which way you lean*: a lower cut keeps more marginal-but-maybe-useful chunks (recall-leaning); a higher cut keeps only confident hits (precision-leaning). For RAG context you generally lean recall — a marginal chunk in the prompt is cheap, a missing answer is fatal — whereas Day 11's plagiarism flagging leans precision (false accusations are the expensive error). Same method, opposite lean: that contrast *is* the interview answer.

5. **Do it separately for text and table chunks.** Table sentences are templated prose ("In this row: row_name is X…") — they occupy their own region of embedding space, so their relevant/irrelevant distributions sit at different levels than natural prose. That's the concrete justification for `text_threshold` and `table_threshold` being two config values, not one.

### 2.3 Precision and recall, arriving early

Day 3's teachings (§6.1) previewed precision/recall for Day 11. The threshold study above is your first *hands-on* contact with the tradeoff: every candidate threshold implies "of the chunks I kept, how many were actually relevant" (precision) and "of the relevant chunks that existed, how many did I keep" (recall). You don't need formal metrics for Day 4 — the two-pile eyeball test is enough — but recognize that you're standing on the same tradeoff you'll quantify properly on Day 11.

---

## 3. Threshold retrieval vs. fixed top-k

### 3.1 Why fixed k fails in both directions

`search(query, k=5)` always returns exactly 5 chunks, no matter what:

- **Easy, narrow query** ("what does BLEU stand for?") — maybe 2 chunks genuinely answer it. Fixed k=5 pads the prompt with 3 semi-related chunks. Cost: noise in the context, and LLMs are *suggestible* — an irrelevant chunk about a different metric can leak into the answer.
- **Broad, multi-faceted query** ("compare how ResNet and VGG handle depth") — relevant material might span 10 chunks across 2 papers. Fixed k=5 starves it.

A threshold flips the question from "give me the 5 nearest things" to "give me everything that's *actually relevant*, however many that is." Context size adapts to how much the corpus knows about the question — which is the honest answer to "how much context should I retrieve?": *it depends on the question*, so let the scores decide.

### 3.2 The two guardrails, and the failure mode each prevents

A bare threshold has two sharp edges, each needing one guard:

- **Cap (`max_text_k`, `max_table_k`)** guards against *prompt overflow*: a query that matches the corpus broadly (e.g., "what is deep learning?") could pass 40 chunks over the threshold and blow the token budget. The cap says: relevance-ranked truncation kicks in past a ceiling.
- **Floor (`floor_k`)** guards against *empty context*: a hard or out-of-corpus query where nothing clears the threshold. Empty context is the single most dangerous state for a RAG system — the LLM, given a question and no material, will answer from its own weights, fluently and unverifiably (see §6). The floor keeps the overall top-2 *anyway*, **and sets a `low_confidence` flag** that Day 5's prompt uses to explicitly invite refusal ("if this context doesn't answer the question, say the corpus doesn't cover it").

The flag is the important part. The floor without the flag would just feed the model two bad chunks and hope; the flag converts "retrieval failed" from a hidden state into an explicit signal the prompt can act on. Retrieval *knows* it failed — don't throw that knowledge away.

### 3.3 One decision, stated plainly

So the retrieval contract is: *threshold-filtered, capped, floored, flagged.* Four words, each answering a failure mode: adaptivity (threshold), overflow (cap), emptiness (floor), honesty (flag). If you can say that sentence and unpack any word on demand, you own this design.

---

## 4. Per-modality retrieval and merging ranked lists

### 4.1 Why tables lose in a single top-k

Day 1–2 already made the key move: tables are chunked separately, caption-first, tagged `content_type: 'table'` (`ingest.py`, `build_table_chunks`) — 171 table chunks alongside 1,385 prose chunks in your index. But if you run *one* search over all 1,556, table chunks systematically lose even when a table literally contains the answer:

- Table sentences are **templated** ("In this row: row_name is Mean bid–ask spread [$], MSFT is 0.0117…") — robotic phrasing that a natural-language question matches less strongly than flowing prose *about* the same numbers.
- They're **outnumbered 8:1**, so the top-k fills with prose statistically even at equal match quality.

The result: "which model had the best BLEU score" retrieves five prose paragraphs *discussing* results and never the results table itself. The fix is structural, not a weight tweak: **search the two modalities separately** (text-only search, table-only search), threshold each with its own calibrated cutoff (§2.2), then merge. A table that best answers the query now competes only against other tables for its slots — it can never be crowded out by prose.

### 4.2 When merging by raw score is valid — and when it wouldn't be

Merging the two result lists by raw cosine score works here for one specific reason: **both lists come from the same embedding model and the same metric**, so a 0.72 in one list means the same thing as a 0.72 in the other — the scores are *commensurable*.

Know the counterfactual, because it's a classic interview probe: if the two lists came from *different* scorers (say, BM25 keyword scores and cosine scores — the "hybrid search" setup), raw scores would be apples and oranges, and you'd need **rank-based fusion** — e.g. Reciprocal Rank Fusion (RRF), which ignores score magnitudes entirely and combines items by their *positions* in each list (`score = Σ 1/(60 + rank)`). You don't need RRF — and being able to say precisely *why* you don't ("one model, one metric, commensurable scores") is worth more than building it.

The per-modality *thresholds* differing (§2.2) doesn't break commensurability, by the way — the thresholds are admission rules for each list; once admitted, chunks are compared on the shared scale.

---

## 5. Metadata filtering in vector search

### 5.1 The problem, and the three patterns

FAISS stores vectors and positions, nothing else (Day 3, §2.5) — so "search only table chunks" isn't a FAISS-native concept. Three standard patterns exist, and this is a real design axis in every production vector system (pgvector, Pinecone, Weaviate all call it *filtered search*):

| Pattern | How | Wins when |
|---|---|---|
| **Partitioned indexes** | One physical index per filter value (text-index, table-index) | Few, fixed, coarse partitions; huge scale |
| **Post-filtering** | Search wide, drop non-matching results, truncate to k | Small corpus, or filters that match most rows |
| **Native pre-filtering** | The index skips non-matching vectors *during* search (FAISS `IDSelector` via `SearchParameters`) | Big corpus + selective filters |

### 5.2 The post-filtering trap — and why you're immune to it

Post-filtering has a genuine failure mode worth understanding even though it won't bite you: if you search with `k=10` and then filter, and only 1 of the 10 nearest neighbors passes the filter, you return 1 result even though 50 matching chunks exist slightly further out. The naive fix (over-fetch: search `k=100`, hope enough survive) is a heuristic with no guarantee — this is why filtered search at scale is a genuinely hard problem and why pre-filtering machinery exists.

Your escape hatch is scale, again: **flat search already scans every vector** (that's what "Flat" means — Day 3, §2.2), so searching `k = ntotal` costs the same as `k = 10`. Retrieve the *complete* ranked list of all 1,556 chunks, filter by predicate, truncate. Zero recall loss, zero extra cost, ~three lines of Python. Hence the plan's chosen design: an optional `where=` predicate on `FaissStore.search()` that, when present, searches everything and filters the ranked results.

Recognize the argument's shape — it's the third repetition of your project's signature move: flat-not-IVF (Day 3), no-MinHash/LSH (PLAN.md), post-filter-not-IDSelector (now). *Don't add machinery to solve a scale problem you don't have — and know exactly which machinery you'd reach for when scale arrives.* Interviewers reward the second half of that sentence as much as the first.

### 5.3 Why not two physical indexes?

Partitioned indexes (option A) would also work and searches would be "clean." Rejected because: `FaissStore` save/load and the sidecar invariant would double; `build_index.py` would need routing; and Days 9–10 plagiarism searches the corpus *without* caring about modality, which would then require searching two indexes and merging *there* too. One store, one invariant, one predicate parameter — the filter lives at query time where the requirement actually is, not baked into the storage layer where it would constrain every other consumer.

---

# Part II — Generation (Day 5)

## 6. What an LLM actually does (enough to reason about hallucination)

### 6.1 Next-token prediction, and why it produces confident falsehoods

An LLM is a function that, given a sequence of tokens, outputs a probability distribution over the next token. Generation = sample a token, append, repeat. Everything the model "knows" is compressed into weights that make *plausible continuations* likely.

The crucial word is **plausible, not true**. There is no internal fact-checker, no database lookup, no "I'm not sure" signal in the machinery — the model produces the continuation that best resembles its training data. For well-represented facts, plausible and true usually coincide. For rare specifics — *exact BLEU scores, hyperparameter values, page numbers, the precise claims of one arXiv paper* — the plausible continuation is often a **confabulation**: a number that *looks like* a BLEU score, formatted correctly, stated confidently, and wrong. That's hallucination, and it's not a bug to be patched — it's the native behavior of a plausibility machine asked for facts it doesn't reliably encode.

Two conditions make it worse, and both are states your system can enter:

- **Weak or empty context.** Given nothing relevant to condition on, the model falls back entirely on its weights. This is why §3.2 called empty context the most dangerous retrieval state.
- **Pressure to answer.** Models are trained to be helpful; a direct question "wants" an answer. Without explicit permission to refuse, the model will produce *something* rather than nothing.

### 6.2 What RAG actually changes — mitigation, not elimination

RAG doesn't make the model truthful; it changes what "plausible" means. With the answering passage physically present in the prompt, the most plausible continuation of "according to context block [1], the BLEU score was…" is to *copy the number from block [1]*. You've moved the task from **recall** (retrieve a fact from weights — unreliable) to **transcription/synthesis** (read a fact from provided text — much more reliable, still not perfect).

Still not perfect, because the model can: misread a correct chunk, blend two chunks wrongly, cite block [2] for a claim block [3] made, or ignore the context entirely when it "knows better." Hence §8's mechanics, and hence the honest limit for your write-up: *citations prove provenance, not correctness of synthesis* — a cited answer tells you where to look to verify, not that the synthesis is right.

### 6.3 The context window

The model processes a fixed maximum number of tokens per request — **input and output combined**. For Llama-3.3-70B on Groq that's large (128k), so you won't hit the hard wall; but the *practical* budget is tighter than the technical one: more context = more tokens billed against rate limits (§9), slower responses, and — a real empirical effect — degraded attention to material buried in the middle of very long prompts ("lost in the middle"). The retrieval cap (§3.2) plus the prompt-assembly trim are what keep you in the comfortable zone. Budgets are measured in tokens, not characters or words — §11 covers what a token is.

---

## 7. Chat-completions API anatomy

### 7.1 The universal shape

Groq's API is OpenAI-compatible — the same `messages` schema used (with dialect differences) by OpenAI, Anthropic, and virtually everyone. Learn it once, use it everywhere:

```python
from groq import Groq

client = Groq()  # reads GROQ_API_KEY from the environment

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {"role": "system", "content": "You answer questions about ..."},   # the rules
        {"role": "user",   "content": "Context:\n[1] ...\n\nQuestion: ..."} # the request
    ],
    temperature=0.2,
    max_tokens=1024,
)
answer = response.choices[0].message.content
```

The three roles:

- **`system`** — standing instructions: who the model is, what rules bind it. Models are specifically trained to weight this message heavily; behavioral rules (only use context, always cite, refuse when unsupported) belong here, not mixed into the user turn.
- **`user`** — the request. For you: the numbered context blocks plus the question.
- **`assistant`** — the model's replies. In multi-turn chat you resend the whole conversation history as alternating user/assistant messages every call — **the API is stateless**; the model has no memory between requests. (This single fact is why Days 6–7 memory exists as a feature to *build* rather than something you get for free.)

### 7.2 The parameters that matter

**`temperature`** — controls sampling randomness. Mechanically: the model's output scores are turned into a probability distribution, and temperature rescales it before sampling. Low temperature (→0) concentrates probability on the top choices — output becomes near-deterministic, conservative, repetitive-safe. High (→1+) flattens the distribution — more diverse, more creative, more error-prone. A RAG answerer should be *boring and faithful*: *0.2* for real use, **0.0 when you want reproducible outputs for testing** (§12). (Even 0.0 isn't a hard guarantee of bit-identical output across infrastructure, but it's close enough to diff transcripts.)

**`max_tokens`** — a cap on the *output* length only, a cost/runaway guard. It does not compress the answer to fit; generation just stops mid-sentence at the limit. If answers truncate, raise it or tighten the prompt's answer-length instruction.

**`top_p`** — an alternative sampling knob (nucleus sampling: sample only from the smallest set of tokens whose probabilities sum to p). Convention: tune temperature *or* top_p, not both. Leave it at default; know what it is if asked.

### 7.3 What comes back

The response carries the message content, a `finish_reason` (`"stop"` = natural end, `"length"` = hit max_tokens — check this to detect truncation), and a `usage` block with `prompt_tokens` / `completion_tokens` — the *actual* token counts, from the server. Day 8's token display can lean on this; it's also how you'll sanity-check the words×1.33 estimate (§11).

---

## 8. Grounded prompting: the three mechanics

"Grounding" is not a vibe — it's three specific, separately-justified mechanics. Know what each one prevents.

### 8.1 The context-only instruction

> *"Answer using ONLY the provided context blocks. Prefer exact numbers from the context; never invent figures."*

This redirects the model from recall to transcription (§6.2). Without it, the model treats your context as *optional background* and freely blends in its own training-data knowledge — which for your corpus is especially insidious, because Llama has read all these arXiv classics (Transformer, BERT, ResNet…) and can produce plausible answers *while ignoring your context entirely*. The failure would be invisible: right-ish answers that owe nothing to your retrieval. The instruction (plus citation enforcement, next) is what makes the pipeline's work actually load-bearing.

### 8.2 Numbered blocks + mandatory citations

Each context block gets a number and a provenance header:

```
[1] (Attention Is All You Need — 1706.03762, pages 7-8, table)
<chunk text>
```

and the system prompt requires every claim to cite like `[1]` or `[2][3]`. Two distinct payoffs:

- **Mechanical checkability.** After the answer comes back, `rag.py` regexes the `[n]` tokens and maps each to (paper, pages) from chunk metadata. A citation to a block that doesn't exist (`[4]` when there are 3) is *detected automatically* — a groundedness bug surfaced, not hidden. This is the moment Day 1–2's page-tracking decision pays off for the second time (Day 3's teachings §5.2 predicted this): provenance attached at ingestion is what makes a checkable citation even possible.
- **A forcing function on the model itself.** Having to attach `[n]` to each claim pushes the model to actually consult the blocks — claims it can't source become conspicuous. Not a guarantee (it can still cite the wrong block for a true statement), but a measurable pressure.

### 8.3 Permission to refuse

> *"If the context does not contain the answer, say so plainly — do not guess."*

Section 6.1's second hallucination driver was pressure to answer. This line removes it by making refusal an *explicitly sanctioned outcome*. And it composes with retrieval's `low_confidence` flag (§3.2): when the floor fired, the prompt strengthens to *"the retrieved context matched this question only weakly — if it does not actually answer the question, say the corpus does not cover it."* Retrieval's knowledge of its own failure flows through to the generation layer instead of being discarded. A clean refusal transcript is one of your Day 5 milestone artifacts — in a demo, a system that says "my corpus doesn't cover that" is *more* impressive than one that always answers.

### 8.4 Prompt assembly as a pure function

`build_prompt(question, retrieval_result) -> messages` should be a pure function: no API call, no randomness, no I/O. Consequences: it's testable with plain assertions (block numbering correct, budget trim triggers, low-confidence variant selected); and you can iterate on prompt wording against one *cached* retrieval result without re-running retrieval or burning rate limit. The prompt is data, not side effects.

---

## 9. Groq mechanics: rate limits, retries, model choice

### 9.1 What Groq is

Groq serves open models (Llama, among others) on custom inference hardware (LPUs) at unusual speed, with a free tier and an OpenAI-compatible API. You're using it as: *free, fast Llama behind a standard API*. The model is Meta's; Groq is the serving layer.

**Model choice:** `llama-3.3-70b-versatile` as primary — the free tier's best quality for grounded synthesis, and instruction-following quality is what citation discipline (§8.2) leans on. `llama-3.1-8b-instant` as the iteration workhorse — when you're tuning prompt wording and don't care about answer quality, don't spend 70B rate budget. One config constant to swap. Check current model names and limits at console.groq.com when you get your key — providers rotate deprecations, and this doc will age.

### 9.2 Rate limits and the 429

Free tiers meter along two independent axes: **requests per minute** and **tokens per minute** (your generous retrieval contexts spend the second one — another reason the cap in §3.2 exists). Exceed either → HTTP `429 Too Many Requests`.

The standard client etiquette — same spirit as Day 3's arXiv politeness section (§4.3), different protocol:

- **Exponential backoff:** on 429, wait then retry once or twice with growing delays (2s, then 4s), then fail with a clean message. Never retry in a tight loop — you're extending your own lockout and hammering a free service.
- A 429 is not an error in your code — it's the service saying "slower." Distinguish it in handling and in messaging from real failures (timeouts, malformed requests).

**The iteration-workflow corollary** (this is the pitfall that actually bites): while tuning prompts you'll want dozens of runs per hour. Cached retrieval + pure `build_prompt` (§8.4) + the 8B model for throwaways keeps iteration almost free; save 70B calls for judging real answer quality.

### 9.3 Failure modes to handle in `answer()`

Three, each with a different correct response:

| Failure | Response |
|---|---|
| `429` rate limit | Backoff, retry once or twice, then clean error |
| Network timeout | Fail with a clear message (don't hang the REPL) |
| Phantom citation (`[4]` of 3 blocks) | **Surface it loudly** — never silently drop it |

The third deserves its own row because the temptation is to quietly strip invalid citations for a cleaner display. Don't: a phantom citation is your groundedness monitoring working. Hiding it converts a visible model failure into an invisible one.

---

## 10. Secrets hygiene

Small section, career-long habit:

- **The key lives in the environment, never in code.** `.env` file at repo root (`GROQ_API_KEY=...`), loaded by `python-dotenv` at startup; the Groq SDK reads the env var itself.
- **Order of operations matters:** add `.env` to `.gitignore` *before* creating the file. Git can't leak what it never tracked.
- **`.env.example` is committed** with the key blanked (`GROQ_API_KEY=`) — it documents what configuration exists without containing any of it. A new machine (or Day 15's deploy host) copies it to `.env` and fills it in; in deployment the same variable is set through the host's env-var UI, no file at all. That continuity — env var locally, env var in prod — is *why* this pattern is the standard.
- **A key that ever touches a commit is burned.** Deleting the line in a later commit doesn't help — history retains it, and scrapers scan public git history for exactly this. The only fix is revoke and reissue at the provider. Cheap lesson now; expensive with an AWS key later.

---

## 11. Tokens and budgets

### 11.1 What a token is

Models don't read words or characters — they read **tokens**, chunks from a fixed subword vocabulary learned by frequency (byte-pair encoding and kin). Common words are one token (` the`); rarer words split (`tokenization` → `token` + `ization`); numbers, LaTeX residue, and jargon-dense arXiv prose fragment heavily. Rules of thumb for English: **1 token ≈ 0.75 words**, i.e. **tokens ≈ words × 1.33** — but expect your corpus chunks to run above that average because of the technical-text fragmentation.

Everything is denominated in tokens because *the model's costs are*: context window (§6.3), rate limits (§9.2), pricing, `max_tokens` — all token-counted. A character budget would be measuring fuel in liters for an engine billed by the joule.

### 11.2 The interim heuristic, and the budget split

For Days 4–5, `words × 1.33` is your estimator — good enough to keep prompts in a safe zone, and you can check it against the server's `usage.prompt_tokens` (§7.3) on every response. Day 8 replaces estimation with exact counting (tiktoken) — note the wrinkle, so it doesn't surprise you: tiktoken implements *OpenAI's* tokenizers, not Llama's, so even "exact" counting will be approximate for this model. Fine for budgeting; just say it honestly.

The budget itself — PLAN.md flags this as a deliberate design decision and a likely interview question, so *write your split down when you pick it*. A sane starting shape for a ~6,000-token prompt ceiling: the overwhelming majority to retrieved context (it's the whole point), a small fixed cost for system prompt + question, and remember the answer needs headroom too (input + output share the window, §6.3). Days 6–7 will claim a slice for the recency window — leave that decision until the memory design is in front of you, but know it's coming.

Trim rule when over budget: drop the *lowest-scoring* merged chunks first — the relevance ranking is exactly the value order, so the cheapest token to cut is the least-relevant one.

---

## 12. Testing a system with a non-deterministic component

### 12.1 The boundary principle

Everything below the Groq call is deterministic and testable for free; everything above it is probabilistic and costs rate limit. So push as much logic as possible *below* the line:

| Component | Test style |
|---|---|
| `search(where=...)` | Assertions: only the right modality returned; unfiltered search byte-identical to old behavior |
| `Retriever` | Assertions + **measured hit-rates** on the gold set (`eval_retrieval.py`) |
| `build_prompt` | Assertions: numbering, trim, low-confidence variant — pure function, no API |
| `answer()` | Smoke tests at temperature 0 + human-read transcripts |

The gold set deserves emphasis: it's not a unit test, it's a *benchmark* — ~12–15 questions with known source papers, giving you hit@1 / hit@k numbers that (a) told you the prefix and threshold decisions (§1.3, §2.2), (b) guard against regressions when you later touch retrieval, and (c) are the methodology template Day 11 reuses for plagiarism. "Concrete numbers >> it seemed to work" is your own plan's standard; the gold set is what makes it achievable.

### 12.2 Judging generation without assertions

You can't `assert answer == expected` against an LLM. What you can do:

- **Mechanical checks** that *are* assertable: every `[n]` in the answer maps to a real block; `finish_reason == "stop"` (no truncation); refusal-phrasing present for the out-of-corpus gold questions.
- **Transcript review** for the rest: is the cited block the one that actually supports the claim? Are numbers transcribed, not invented? Keep the best transcripts (including one refusal) in `docs/rag.md` — they're simultaneously test evidence and demo material.
- **Temperature 0 for anything you want to compare across runs** — otherwise you can't tell whether a changed answer means a changed prompt or just a different sample.

The debug view in the CLI (retrieved chunks + scores printed before the answer) is this section's philosophy made permanent: every bad answer immediately splits into "retrieval fetched the wrong material" (fix Day 4 code, no API needed) or "generation misused the right material" (fix the prompt). Systems that don't show you what the model saw make that diagnosis a guessing game.

---

## Summary Table — What to Actually Remember

| Concept | One-line takeaway |
|---|---|
| BGE query prefix | Queries get the instruction prefix, documents never — reproduces the asymmetric fine-tuning; forget it and retrieval silently degrades to symmetric mode |
| One place to embed queries | Prefix + normalization both fail silently → centralize in `Retriever._embed_query`, one line to get right |
| Score calibration | Absolute cosine values are model-specific (BGE compresses into a narrow band) — thresholds come from plotting relevant vs. irrelevant score distributions, never intuition |
| Threshold + cap + floor + flag | Adaptive context (threshold), no prompt overflow (cap), never-empty context (floor), honesty signal to the prompt (flag) |
| Per-modality retrieval | Templated table sentences lose to prose in one top-k; separate searches + merge means the best table is never crowded out |
| Merging by raw score | Valid because one model, one metric → commensurable; different scorers would need rank fusion (RRF — know the name, don't build it) |
| Filtered vector search | Partition / post-filter / pre-filter; flat search already scans everything, so post-filter with k=ntotal loses nothing — third repeat of "no machinery before its scale" |
| Hallucination | LLMs emit *plausible*, not *true*; worst with empty context and pressure to answer — exactly the two states your floor + refusal-permission eliminate |
| RAG's real effect | Moves the task from recall (weights) to transcription (provided text) — mitigation, not elimination; citations prove provenance, not synthesis |
| Chat API | Stateless `messages` list; system = rules, user = context + question; resend history every turn (why Days 6–7 memory must be built) |
| Temperature | Sampling spread: 0.2 for faithful answers, 0.0 for reproducible tests |
| Grounded prompting | Three mechanics, three preventions: context-only (model ignoring your retrieval), numbered citations (uncheckable claims), permission to refuse (forced guessing) |
| Phantom citations | Detect mechanically, surface loudly — it's your groundedness monitor, never silently strip it |
| 429 / backoff | Two metered axes (requests + tokens per minute); retry with growing delays, never hammer; iterate prompts on cached retrieval + the 8B model |
| Secrets | `.gitignore` before `.env`; commit `.env.example`; a key that touched a commit is burned — revoke, don't delete |
| Tokens | Subword units, ≈ words × 1.33 (worse on arXiv prose); every real budget (window, limits, cost) is token-denominated |
| Testing boundary | Everything below the LLM call: assert + benchmark (gold set). Above it: mechanical checks + transcripts at temp 0. Push logic below the line |
