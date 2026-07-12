# ResearchOS — Build Plan (full-vision reference)
**Multi-User RAG Chatbot with Per-Account Memory + Plagiarism Detection — deployed web app**

> **⚠ RESCOPED 2026-07-10 — the active plan is `SPRINT.md`, a 3-day plan. This document is now only the full-vision reference and the design record for the deferred features.**
> Days 1–5 (engine: ingestion → corpus index → retrieval → Groq generation) are ✅ done and verified.
> The active scope is **RAG chat + multiple accounts + multiple isolated chats + a token system + a deployed web app** (Next.js + shadcn frontend, FastAPI backend). Build today, learn+deploy tomorrow, assess scalability/LangGraph the day after.
> **Fully out of scope (future work):** plagiarism detection (Days 8–11 below — *removed from this build entirely*, engine stays plagiarism-ready by construction); per-account vector-memory merge (Days 6–7 — shipped as a recency window instead); tiktoken (Day 8 — obsolete; Groq returns real token counts).
> Everything below documents the full vision and the deferred features' designs — it is not the schedule being executed.

---

## Project Summary

A deployed, multi-user research-paper web app. Each user signs in to their own account and gets:

1. **RAG chat** grounded in a shared corpus of ~30 arXiv papers, with **per-account memory** — the chatbot remembers *that user's* past conversations, retrieved by relevance alongside the corpus, plus a raw recency window for conversational continuity.
2. **Plagiarism detection** — a user uploads a paper; it's chunked and embedded with the *same* function used for the corpus, then compared against the corpus using cosine similarity. Results are stored against that user's account.

The core engine is one hand-built pipeline: PDF → chunk → local embedding → cosine search. Plagiarism is a second *use* of it, not a parallel build. Everything is wrapped in a minimalist web app (FastAPI backend + Next.js frontend) with simple email/password accounts, so different users' chats and uploads never mix.

**Deliberate non-goals:** No MinHash/LSH (that's for corpus sizes in the millions). No external paper-search API — the corpus is a static fixture built once. No fancy auth (no OAuth/social login/magic links) — plain email + password is enough. The frontend is intentionally minimal: login, chat, plagiarism upload. Nothing else.

**Stack:**
- **Ingestion/ML:** PyMuPDF (PDF text) · pdfplumber (tables) · sentence-transformers `bge-small-en-v1.5` (local, free, 384-dim embeddings) · FAISS (corpus vector index) · tiktoken (token counting)
- **LLM:** Groq + Llama (free tier)
- **Backend:** FastAPI (Python) — reuses the ingestion pipeline directly
- **Frontend:** Next.js (minimalist — chat + plagiarism only)
- **Data + Auth:** Supabase (Postgres for accounts/chats/per-user vectors; Supabase Auth for email/password + JWT)

---

## Core Concepts (plain-language reference)

- **Embedding** — a pretrained function that turns text into a 384-number vector such that similar meaning lands close together. Downloaded, not built.
- **Chunking** — splitting a paper into ~250-word overlapping pieces before embedding, since whole-document vectors are too coarse for retrieval.
- **FAISS** — a library that stores vectors and answers "give me the k closest to this one" fast. Used here for the **shared, read-only corpus**.
- **Cosine similarity** — measures how close two vectors are (0 = unrelated, 1 = identical meaning). Powers RAG retrieval *and* the plagiarism score — same math, two purposes. On unit-normalized vectors it's just the dot product.
- **Multi-tenancy / data isolation** — the principle that User A can never see User B's chats or uploads. Enforced by tagging every private row with `user_id` and filtering on it (with Supabase Row-Level Security as the backstop).
- **Auth / JWT** — a signed token proving "this request is from user X." Issued at login by Supabase Auth, verified by FastAPI on every request to know whose data to touch.

---

## Architecture — Shared Corpus vs. Per-User Memory

The single most important design decision, and the one that answers "how do multiple users not step on each other." **Vectors live in two places, split by who owns them:**

| Data | Owner | Store | Why there |
|---|---|---|---|
| **Corpus** (~30 arXiv papers) | everyone (shared) | **FAISS, in-memory**, loaded once at server startup | Static, read-only, identical for all users → no isolation needed, and in-memory flat search is exact + instant at a few thousand vectors |
| **Chat memory** (past Q&A per user) | one user | **Postgres** (Supabase), row tagged `user_id` | Mutable, private, must survive restarts and stay isolated → needs a real DB, not an in-process file |
| **Upload/plagiarism results** | one user | **Postgres** (Supabase), row tagged `user_id` | Same: private, durable, per-account |

**Retrieval is a merge, not a single index.** On each question:
1. Embed the query (normalized).
2. Search the **shared FAISS corpus** → top-k corpus chunks.
3. Fetch **this user's** memory rows from Postgres (`WHERE user_id = me`) and cosine-rank them in Python → top-k memory chunks. (Per-user memory is small — dozens/hundreds of rows — so exact brute-force cosine over the user's own rows is instant, same "no approximate index at this scale" logic as the flat FAISS corpus.)
4. **Merge both result sets by score**, take the overall top-k, **plus** a raw recency window of the last few messages in the current conversation regardless of similarity.
5. Assemble the prompt, call Groq/Llama, return the answer.
6. Store the (question, answer) as messages **and** as a new embedded memory row for this user.

This is why the original "one combined index" becomes "one shared index + per-user rows, merged at query time." The isolation requirement *justifies* the physical split; merging result sets preserves the unified-retrieval behavior. **This is the headline interview point of the whole project.**

**Request/auth flow:** Next.js → login via Supabase Auth → holds JWT → sends it on every API call → FastAPI verifies the JWT, extracts `user_id` → all DB reads/writes are scoped to that `user_id` (with RLS enforcing it at the database layer as a backstop). The shared FAISS corpus needs no user scoping — it's the same for everyone.

---

## Week 1 — Foundation + RAG Engine (single-user first)

*Build and prove the engine standalone before wrapping it in accounts. Multi-tenancy is layered on in Week 3 — the engine doesn't need to know about users yet.*

### Days 1–2: Ingestion Pipeline ✅ (done)
- PDF text extraction (PyMuPDF), overlapping ~250-word chunks, local `bge-small` embeddings, table→sentence extraction.
- **End state:** any PDF in → list of `{text, embedding, metadata}` out. Embeddings L2-normalized so dot product = cosine.
- See `docs/ingest.md`.

### Day 3: Static Corpus + FAISS Index ✅ (done — 1,556 chunks, 28 papers, verified)
- ~28 arXiv papers curated in `corpus_manifest.json`, including deliberate same-topic pairs (for plagiarism false-positive testing).
- `fetch_corpus.py` downloads PDFs → `build_index.py` runs the pipeline → `FaissStore` (`vector_store.py`) persists a shared corpus index (`source_type: corpus`, `paper_id` tagged).
- **End state:** a saved, reloadable FAISS index of the whole corpus.

### Days 4–5: Core RAG Loop ✅ (done — see `docs/rag.md` for measured evidence)
- Embed question → retrieve relevant corpus chunks → assemble prompt → call Groq/Llama → return grounded answer.
- **Per-modality retrieval.** Chunks are tagged `content_type` (`text` | `table`) at ingestion (tables are chunked separately, caption-first, so they aren't diluted by surrounding prose). Retrieval searches the two modalities *separately* and merges, so a table that best answers a query is never crowded out of a single top-k by prose chunks.
- **Threshold filtering instead of fixed top-k.** Keep chunks scoring above a similarity cutoff (start ~0.5, to be tuned) rather than a fixed count, so context adapts to the query. Guardrails: a max-k cap (don't overflow the prompt), a floor (always keep the top 1–2 so a hard query never yields empty context), and possibly *different* thresholds for text vs. table chunks (templated table sentences score differently from prose).
- **Milestone:** ask a real question about a corpus paper, get a grounded answer with a page citation.
- Build this against the FAISS corpus only (no user memory yet). The same threshold-tuning muscle is reused for plagiarism on Day 11.

### Days 6–7: Memory (single-user prototype)
- After each exchange, embed the (question + answer) pair and keep it in a memory store; on each query, retrieve top-k memory + top-k corpus, merged, plus a recency window.
- Prototype the merge logic in-memory first; **Week 3 moves the memory store to per-user Postgres rows.** The merge/recency logic is identical — only where memory lives changes.
- Decide and write down the prompt-token budget split: retrieved-context vs. recency-window vs. question. *Deliberate design decision — likely interview question.*

---

## Week 2 — Plagiarism + Token Counting

### Day 8: Token Counting
- Wire in `tiktoken`; display tokens-used per query + running session total. Half-day — don't let it expand.

### Days 9–10: Plagiarism Detection (single-user prototype)
- User uploads a paper → chunk + embed with the **exact same pipeline** (zero new ingestion code).
- For each chunk, cosine-search against **corpus-only** chunks in the FAISS index.
- Flag anything above a threshold (start ~0.85 — to be tuned). Aggregate into a per-paper overall score, each flagged chunk paired to its matched source (paper + page).
- **Week 3 scopes uploads + results to the user's account** — the detection logic is unchanged; only storage becomes per-user.

### Day 11: Build Test Set + Tune Threshold

| Test case | How to create it | Expected result |
|---|---|---|
| Exact copy | Paste a real paragraph from a corpus paper | Near-100% similarity, flagged |
| Light paraphrase | Claude: same meaning, light wording changes | Still flagged, slightly lower |
| Heavy rewrite | Claude: same claim, different structure | Near/below threshold |
| Unrelated paper | Claude: completely different topic | Low score (false-positive baseline) |
| Same-topic, different paper | **Two real corpus papers** on overlapping topics (you have 4 deliberate pairs) | Strongest false-positive test |

- Run ~10–15 test docs at thresholds 0.75 / 0.85 / 0.90. Pick one deliberately; keep the precision/recall numbers. *Concrete numbers >> "it seemed to work."*

---

## Week 3 — Accounts, Web App, Deployment

*Wrap the proven engine in multi-user accounts and a minimal web UI, then ship it.*

### Day 12: Auth + Data Model
- **Supabase Auth** for email/password sign-up/login (issues JWTs). No OAuth, no magic links — plain and simple.
- **Postgres schema** (Supabase):
  - `conversations` (id, user_id, title, created_at)
  - `messages` (id, conversation_id, role [user|assistant], content, tokens, created_at)
  - `memory_vectors` (id, user_id, conversation_id, content, embedding `float8[]` (384), created_at) — per-user chat memory
  - `uploads` (id, user_id, filename, overall_score, created_at)
  - `upload_flags` (id, upload_id, chunk_text, matched_paper_id, matched_page, score)
- **Row-Level Security** on every user-owned table: a user can read/write only rows where `user_id = auth.uid()`. This is the enforced backstop for isolation.

### Day 13: Multi-Tenant Backend (FastAPI)
- FastAPI verifies the Supabase JWT on every request → extracts `user_id`.
- **Refactor memory (Days 6–7):** memory now reads/writes `memory_vectors` scoped to `user_id`; retrieval = FAISS corpus (shared) **merged** with the user's cosine-ranked memory rows + recency window.
- **Refactor plagiarism (Days 9–10):** uploads + flags are written per-user; corpus search is unchanged (shared).
- Load the FAISS corpus into memory once at startup (see deployment note on where the index file comes from).
- Endpoints (minimal): `POST /auth/*` (via Supabase), `GET/POST /conversations`, `POST /chat`, `POST /plagiarism/check`, `GET /plagiarism/{id}`.

### Day 14: Minimalist Frontend (Next.js)
- **Only three surfaces:** (1) login/register, (2) chat (message list + input + per-query/session token count), (3) plagiarism (upload + report: overall score + side-by-side highlighted matches).
- Attach the JWT to every API call. No dashboard, no settings, no extras.

### Day 15: Deployment
- **Frontend → Vercel** (Next.js).
- **Backend → Render/Railway/Fly** (FastAPI + in-memory FAISS). The corpus index is a **build artifact** (gitignored), so decide how it reaches the host: bake it into the container image, or store it in Supabase Storage and download at startup — *not* rebuilt on every cold start.
- **Supabase** hosts Postgres + Auth. Secrets (Groq key, Supabase keys, JWT secret) as env vars.
- Smoke-test the deployed multi-user flow: two accounts, confirm chats/uploads never cross.

### Day 16: Buffer + Write-Up
Plain-language design notes (the "defensible under questioning" deliverable):
- Why the corpus is shared FAISS but memory/uploads are per-user Postgres rows — and how retrieval merges them.
- How multi-tenant isolation is enforced (user_id filter + RLS), and why RLS matters over app-level filtering alone.
- How the prompt-token budget is split and why.
- Why cosine-on-embeddings over TF-IDF/MinHash-LSH — and why LSH wasn't needed at this corpus size.
- What the chosen threshold trades off, backed by Day 11 numbers.
- Honest limits: catches verbatim + light paraphrase well; heavy rewording is a genuinely harder, open problem.

---

## Interview-Defense Checklist

Be ready to explain, unprompted:

- [ ] **The store split:** why the shared corpus lives in in-memory FAISS but per-user chat memory + uploads live in Postgres rows — and how retrieval merges the two result sets by cosine score
- [ ] **Multi-tenant isolation:** how User A never sees User B's data (`user_id` filtering + Supabase RLS), and why database-enforced RLS beats relying on remembering to filter in app code
- [ ] **Auth:** how a request proves who it's from (Supabase JWT verified in FastAPI) and how `user_id` scopes every private query
- [ ] How the prompt-token budget is split (retrieved context vs. recency window vs. question) and why
- [ ] Why cosine similarity on embeddings over TF-IDF or MinHash/LSH — and why MinHash/LSH wasn't needed at this corpus size
- [ ] Why exact brute-force cosine (flat FAISS for corpus, in-Python for per-user memory) instead of an approximate index — the "no approximation at this scale" call
- [ ] How the similarity threshold was tuned, with actual test numbers
- [ ] What causes plagiarism false positives (shared terminology, citations, boilerplate methodology) and why the same-topic test matters
- [ ] The honest limits of the approach — what it catches well, what it doesn't
- [ ] **Deployment:** why the corpus index is a build artifact baked into the image / pulled from object storage rather than rebuilt on cold start

---

## Key Architecture Decisions (confirm or override)

I set sensible defaults; flag any you'd change:

1. **Auth = Supabase Auth** (email/password + JWT), verified in FastAPI. *Alternative:* hand-rolled FastAPI JWT + a `users` table if you'd rather not couple auth to Supabase.
2. **Per-user memory = Postgres rows + brute-force cosine in Python** (small N, consistent with the flat-index philosophy, no extra dependency). *Alternative:* Supabase **pgvector** if per-user memory ever grows large enough to need an indexed vector search.
3. **Corpus stays in FAISS in-memory** (not migrated to pgvector) — preserves the hand-built vector-search core that's the project's interview centerpiece, and it's read-only so multi-tenancy doesn't apply.
4. **Deploy:** Vercel (frontend) + Render/Railway/Fly (backend) + Supabase (data/auth). Corpus index baked into the backend image or pulled from Supabase Storage at startup.
