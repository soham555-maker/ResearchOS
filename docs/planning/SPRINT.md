# SPRINT — 3-Day Plan (build today · learn+deploy tomorrow · scale after)

**This is the active plan. It supersedes the Week 2–3 schedule in `PLAN.md`** (which stays as the full-vision reference). The RAG engine (ingestion → corpus index → retrieval → Groq generation, Days 1–5) is **done and verified**; these three days wrap it in accounts, isolated chats, a token system, and a minimal web app — then deploy it, then make it scalable.

> **Status (2026-07-10, end of "today"): all of "TODAY" below is done and live-verified**, including the two-account isolation test (both via `curl` against the real API and via the actual browser UI, including a sign-out/sign-in cycle between two accounts). `api.py` (FastAPI) and `web/` (Next.js + shadcn) both exist and run locally against the live "ResearchAI" Supabase project. **Added post-sprint (same day): user document uploads** — see "User-uploaded documents" below; this was originally the deferred "per-account vector memory" line, un-deferred for uploaded papers specifically (chat-memory embedding is still deferred). See "What actually exists" just below before starting tomorrow's read-through.

### What actually exists (map for tomorrow's read-through)

> **Layout note (2026-07-11):** the project was restructured into `frontend/` + `backend/{app,engine,tests,scripts,legacy}` — see `docs/planning/project-restructure.md`. Paths below reflect the new layout; all backend commands run with `backend/` as the working directory.

| Piece | File(s) | Run it |
|---|---|---|
| Ingestion + corpus index | `backend/engine/ingest.py`, `backend/scripts/build_index.py`, `backend/engine/vector_store.py`, `backend/index/` | `python tests/test_ingest.py`, `python tests/test_index.py` |
| Retrieval (hybrid: dense+BM25+RRF+rerank) | `backend/engine/retrieval.py`, `backend/engine/hybrid.py`, `backend/engine/reranker.py` | `python tests/test_retrieval.py`, `python engine/retrieval.py "question"` |
| Generation + recency window + upload merge | `backend/engine/rag.py` | `python tests/test_rag.py` (no API), `python engine/rag.py "question"` (REPL) |
| **User document uploads** | `backend/engine/documents.py` | `python tests/test_documents.py` (`hybrid_search`; the superseded `cosine_search` moved to `backend/legacy/`) |
| **Backend** | `backend/app/main.py` | `cd backend && source venv/bin/activate && uvicorn app.main:app --reload --port 8000` |
| **Frontend** | `frontend/` (Next.js + shadcn) | `cd frontend && npm run dev` (port 3000 by default; this session used port 3002 for the preview tool — see `.claude/launch.json` in the primary working directory) |
| Supabase project | "ResearchAI", ref `dlycoxpszqsbpyikkbvf`, ap-south-1 | dashboard at supabase.com, or via the Supabase MCP tools with that project id |
| Env files | `backend/.env` (backend secrets), `frontend/.env.local` (frontend — anon key only) | both gitignored; `backend/.env.example` documents the shape |

Two test accounts exist in Supabase for manual testing: `alice.researchos.test@gmail.com` / `bob.researchos.test@gmail.com`, password `TestPass123!demo` (both pre-confirmed via SQL since the dashboard "Confirm email" toggle is still on — see Block 1).

## Final scope (locked)

**In:** RAG chat · multiple accounts · multiple isolated chats per account · token tracking + daily limit · **user-uploaded documents merged into that user's retrieval** · deployed web app.

**Out (future scope — not in this build):**

| Cut | Why it's safe to cut |
|---|---|
| **Plagiarism detection** | Removed entirely from scope. The engine stays *plagiarism-ready by construction* (one shared pipeline, `source_type`/`content_type` tags on every chunk) — zero code deleted — but no upload-vs-corpus compare/score flow is built. (Uploads themselves now exist — see below — plagiarism would be a second *use* of the same rows, not new ingestion.) |
| **Chat-memory vector merge** (embedding past Q&A exchanges, merged into retrieval) | The narrower "upload merge" half of this line shipped (see below); embedding *conversation history itself* as searchable memory is still deferred. Continuity for conversation context ships as a **recency window** instead. |
| tiktoken counting | Obsolete — Groq returns exact `prompt_tokens`/`completion_tokens` per call; we store the real numbers. |
| OAuth / social login / magic links / dashboards / settings / streaming | Never in scope. Plain email + password (Supabase Auth) is enough. |

**Deliberately tiny surface:** 4 DB tables (2 chat + 2 documents), ~9 endpoints, 2 frontend pages. The value is a *correct, understandable* end-to-end system, not feature count.

### User-uploaded documents (added 2026-07-10, post-sprint)

A user can upload a PDF that isn't in the shared corpus; it's ingested through the **exact same pipeline** that built the corpus (`ingest.py`'s `IngestionPipeline`, reusing the already-loaded embedding model — zero duplicated ingestion code), stored as that user's own private rows, and merged into their retrieval on every future question in this session.

- **Why Postgres, not the shared FAISS index:** same split PLAN.md always drew — the corpus is shared/read-only (in-memory FAISS); an upload is private/mutable/must survive restarts (Postgres rows tagged `user_id`, RLS on). `documents` (one row per upload: filename, title, status, chunk_count) + `document_chunks` (one row per chunk: content, embedding as `double precision[]`, and `metadata` as jsonb in the **exact same shape** `ingest.py` already produces — zero translation code needed to reuse `rag.py`'s citation/formatting functions on either source).
- **Why brute-force cosine, not pgvector:** per-user scale is small (a handful of papers, at most a few hundred chunks) — same "no premature approximation" call the flat FAISS corpus index already makes. `documents.py`'s `cosine_search()` is the per-user equivalent of `FaissStore.search()`, same output shape.
- **Merge, not a separate feature:** `retrieval.py`'s `Retriever` is untouched — it stays "the shared corpus contract." `rag.py`'s `answer()` gained an `extra_chunks` param and a pure `merge_extra_chunks()` helper (tested in `test_rag.py` §3c): upload hits are fetched separately in `api.py`'s `/chat` handler and merged by score (same model + metric ⇒ commensurable scores, the same argument used for merging text/table hits). A confident upload hit always clears `low_confidence`, even if the corpus alone came up empty — the corpus not knowing something doesn't mean the user's own paper doesn't.
- **Uncalibrated threshold, stated honestly:** `retrieval.py`'s 0.69/0.66 corpus thresholds are measured against a 21-question gold set (`docs/rag.md` §3). No such gold set exists for an arbitrary upload, so `documents.DOCUMENT_SEARCH_THRESHOLD = 0.55` is a deliberately lenient, uncalibrated default — false negatives (a user's own paper not surfacing) are worse here than false positives, since the candidate pool is just that user's own few papers, not a full corpus of distractors.
- **Endpoints:** `GET /documents`, `POST /documents` (multipart, PDF only, 20MB cap, synchronous — no background job queue, matching the rest of this sprint's "no infra we don't need yet" stance), `DELETE /documents/{id}` (cascades to chunks).
- **Frontend:** a "My papers" section in the `/chat` sidebar — upload button, list with per-item delete. Citations from an upload are visually tagged **"· your upload"** and use a different badge color, so it's never ambiguous whether an answer came from the shared corpus or the user's own paper.
- **Verified live:** real 2.7MB non-corpus PDF (68 chunks) uploaded via `curl`, confirmed unanswerable *before* upload and correctly answered+cited *after*; Bob confirmed unable to see or benefit from Alice's upload (empty `/documents`, still refuses the same question); cascade delete confirmed via direct DB query (0 chunks remaining); the full upload→ask→cite→delete round trip re-verified through the actual browser UI via the preview tool (a real `File` dispatched to the real file input, exercising the real `onChange` handler, not a shortcut).

---

## The 3 days at a glance

| Day | Availability | Goal |
|---|---|---|
| **Today** | Full day (AI-assisted build) | Make the whole thing **work end to end locally** — finish the RAG pipeline remainder, build the FastAPI backend, build the Next.js + shadcn frontend. By tonight: two accounts, isolated chats, cited answers, live token counting, all running on localhost. |
| **Tomorrow** | Limited time | **Understand what got built** (read the code, this is the point — see the "AI-assisted learning" note), then **learn deployment and deploy** so anyone can visit the site. |
| **Day after** | Limited time | **Scalability**: understand where this design would strain, learn **LangGraph**, and reimplement the RAG orchestration in LangGraph **only if it genuinely improves scalability** — not for its own sake. |

> **On pacing:** the point of today is a working system you *understand*, not a race. The blocks below are logical units, not a stopwatch. Since the build is AI-assisted, budget real time to read each piece as it lands — that reading is what tomorrow's "learn what was built" depends on, so doing it inline today makes tomorrow lighter.

---

## Architecture (this build)

```
Next.js + shadcn (web/)        FastAPI (api.py)                     Supabase
┌─────────────┐   Bearer JWT  ┌──────────────────────────┐   ┌──────────────────┐
│ /login      │──────────────▶│ auth dep: verify JWT      │──▶│ Auth (email/pw)  │
│ /chat       │               │  → user_id                │   │ Postgres:        │
│  sidebar    │               │ POST /chat                │   │  conversations   │
│  messages   │               │  quota check → retrieve → │   │  messages (+RLS) │
│  tokens bar │               │  prompt(+recency) → Groq →│   └──────────────────┘
└─────────────┘               │  persist + usage          │      ┌──────────┐
                              │ GET /conversations, /msgs │      │ Groq API │
                              │ GET /usage                │      └──────────┘
                              │ startup: FAISS + bge-small│
                              └──────────────────────────┘
```

- **The frontend never talks to Groq or the Postgres data tables directly.** `supabase-js` is used *only* for auth (sign-up / sign-in / holding the JWT). Every piece of data flows through FastAPI — one enforcement point for quota + isolation.
- **The backend uses the service-role key** (trusted server, bypasses RLS) and scopes every query by the `user_id` extracted from the verified JWT. **RLS stays enabled** on both tables as the backstop: even if a bug ever exposed the anon path, the DB itself refuses cross-user reads. App-level filter + DB-level backstop = the isolation answer.
- **The engine loads once at startup** (FAISS index + bge-small embedding model), exactly like the CLI (`rag.py`) does today.

### Data model (the whole thing)

```sql
create table conversations (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  title text not null default 'New chat',
  created_at timestamptz not null default now()
);

create table messages (
  id uuid primary key default gen_random_uuid(),
  conversation_id uuid not null references conversations(id) on delete cascade,
  user_id uuid not null references auth.users(id) on delete cascade, -- denormalized: cheap quota sums + direct RLS
  role text not null check (role in ('user','assistant')),
  content text not null,
  prompt_tokens int not null default 0,      -- real numbers from Groq usage.*
  completion_tokens int not null default 0,
  sources jsonb,                             -- resolved citations, rendered by the UI
  low_confidence boolean not null default false,
  created_at timestamptz not null default now()
);

alter table conversations enable row level security;
alter table messages enable row level security;
create policy "own conversations" on conversations for all using (auth.uid() = user_id);
create policy "own messages" on messages for all using (auth.uid() = user_id);
create index on messages (user_id, created_at);         -- quota query
create index on messages (conversation_id, created_at); -- history query
```

No `memory_vectors`, no `uploads` — those return only with the deferred features.

### Endpoints (all JWT-protected except `/health`)

| Endpoint | Does |
|---|---|
| `GET /health` | index size + model name (deploy smoke check) |
| `GET /conversations` | this user's conversations, newest first |
| `POST /conversations` | create (title = first question, truncated) |
| `GET /conversations/{id}/messages` | history — 404 if not this user's |
| `POST /chat` `{conversation_id?, question}` | quota check → retrieve → prompt (context + recency window) → Groq → persist both messages → return answer + sources + usage + quota state |
| `GET /usage` | tokens used today, daily limit, remaining |

### Token system (tracking + limiting)

- Every assistant message stores its real `prompt_tokens` + `completion_tokens` (straight from Groq's `usage.*` — already returned by `answer()`).
- **Quota = sum of both across this user's messages where `created_at::date = today` (UTC), checked BEFORE calling Groq.** Over quota → HTTP 429 with a friendly body; the UI shows "daily limit reached."
- Default `DAILY_TOKEN_LIMIT = 80_000` (env var) — roomy for a demo, and it protects the shared Groq free tier from one heavy user. Prompt tokens count too, deliberately: the retrieval context is the expensive part, and a user pays for what they trigger.
- The UI footer shows per-query + running-today totals, from each `/chat` response and `/usage`.

### The one engine change: recency window

`build_prompt` gains an optional `history` param — the last **6** messages (3 exchanges) of the current conversation, inserted as real alternating `user`/`assistant` turns between the system prompt and the final context+question message. *Real turns, not text pasted into the user message* — that's what the messages API is for, and the model treats roles differently from quoted text. The window's token cost is bounded (~6 × ~200 tokens) and comes out of the same estimated budget before context blocks are trimmed. Unit-test it in `test_rag.py` (no API needed).

---

## TODAY — build it end to end (localhost) — ✅ ALL DONE (2026-07-10)

Ordered so each block ends at something you can *see working* before moving on.

**Block 0 — Finish the RAG pipeline remainder. ✅**
- `.env` created, live smoke test run for real (4 Groq calls) — transcripts are now in `docs/rag.md` §8.
- Added `history` param to `build_prompt` + `answer()` (`rag.py`) — last 6 turns, real alternating roles, deducted from the context budget before trim. Unit-tested in `test_rag.py` §3b.
- **Honest limit found and documented** (`docs/rag.md` §6.3): PyMuPDF extracts LaTeX equations as garbled glyphs; when such a chunk is retrieved, the model can quote the garbage *and* refuse in the same answer. Not fixed (ingestion-side gap) — noted for a future pass.

**Block 1 — Supabase setup. ✅**
- Project "ResearchAI" (`dlycoxpszqsbpyikkbvf`, ap-south-1) already existed and is MCP-connected — schema applied directly via `apply_migration`, no manual SQL-editor step needed. `conversations` + `messages` live, RLS on, indexed.
- `SUPABASE_URL` + `SUPABASE_SERVICE_ROLE_KEY` in root `.env`; anon key in `web/.env.local`.
- **Manual step still open:** dashboard → Authentication → Sign In / Providers → Email → toggle off "Confirm email" for instant real-user sign-up. Worked around for today's two test accounts by confirming them directly via SQL — this doesn't replace flipping the toggle for actual future signups.

**Block 2 — Backend skeleton. ✅**
- `api.py` at repo root. FastAPI + CORS (env-driven, comma-separated origins). Lifespan loads retriever + Groq client + Supabase client once at startup.
- `get_user_id()` dependency: `supabase.auth.get_user(token)` → `user_id`, collapses every failure to one 401.

**Block 3 — Persistence + isolation. ✅**
- All 6 endpoints live: `/health`, `/conversations` (GET/POST), `/conversations/{id}/messages`, `/chat`, `/usage`.
- Cross-user access to `/conversations/{id}/messages` returns 404 (not 403) — deliberate, so a wrong ID doesn't confirm another user's conversation exists.
- **Verified live** with two real Supabase-authenticated accounts (alice/bob) via `curl`: separate conversation lists, independent quotas, 404 on cross-access, multi-turn history persists and reloads correctly.
- **Honest limit found:** retrieval embeds only the raw question, not the conversation history — a pronoun-heavy follow-up ("what about the base model instead") got a *conversationally correct* refusal (the model understood context via the recency window) but retrieval itself didn't refetch the right chunk for the rephrased query. Matches the scoped design (recency window = generation continuity, not retrieval rewriting) — a query-rewrite-before-retrieval step is the future fix if this matters later.

**Block 4 — Token system. ✅**
- Live-tested the 429 path: restarted the server with `DAILY_TOKEN_LIMIT=100`, confirmed the friendly 429 body, then restored the real limit (80,000).

**Block 5 — Frontend (Next.js + shadcn). ✅**
- `web/` — Next.js 16 (App Router, Turbopack) + TypeScript + Tailwind v4 + shadcn (button, input, card, sonner, scroll-area, avatar, skeleton, textarea, separator, label, badge, alert) + `@supabase/supabase-js`.
- `src/lib/supabase.ts` (auth-only client), `src/lib/api.ts` (typed fetch wrapper, JWT on every call, `ApiError`), `src/lib/auth-context.tsx` (session state via `onAuthStateChange`).
- `/login` (sign-in/sign-up toggle), `/chat` (sidebar + message list with `[n]` source badges + low-confidence banner + token footer), `/` (redirect based on session).
- `npx tsc --noEmit` and `npm run build` both clean.

**Block 6 — The definition of done. ✅ — verified TWICE**
- Once via `curl` against the live API (two Supabase-auth'd accounts: separate conversations, separate quotas, 404 on cross-access).
- Once through the actual browser UI via the preview tool: logged in as Alice, sent messages, saw real cited answers + live token footer; **signed out and back in as Bob in the same tab** — confirmed React state fully cleared, Bob saw only Bob's conversation and Bob's own quota, zero leakage. This is the harder test (frontend state, not just API isolation) and it passed clean.

---

## TOMORROW — understand it, then deploy it (limited time)

Two goals; do them in this order because deploying something you don't understand is how you get stuck on a deploy bug you can't read.

**1. Learn what got built (the point of AI-assisted building).** Read, in this order — each has a docstring/doc written to be read as a lesson:
- `docs/rag.md` + `rag.py` (generation, prompt, grounding, token budget) → `retrieval.py` + the `Teachings/` notes (threshold-filtered per-modality retrieval) → `api.py` (auth dependency, isolation, quota) → `web/` (auth flow, JWT on every call).
- Five concepts that are new vs. HelperHub/CampusFlow, worth pinning down (~15–30 min total): FastAPI `Depends` + `HTTPBearer` as *the* multi-tenancy mechanism · RLS as a DB-enforced WHERE clause (backstop, not primary) · anon key vs service-role key · why the recency window has to be re-sent every call (the chat API is stateless) · CORS in one sentence.

**2. Deploy so the site is publicly visitable.**
- **Backend → Railway or Fly** (**not** Render's free tier — torch + bge-small + FAISS wants ~1GB+ RAM; the 512MB tier will OOM). A `Dockerfile` bakes `index/` in as a build artifact (it's ~5MB — trivial, don't rebuild it on cold start). Env vars: Groq key, `SUPABASE_URL` + service key, `DAILY_TOKEN_LIMIT`, CORS origin.
- **Frontend → Vercel.** Env: `SUPABASE_URL` + anon key, API base URL.
- **Supabase** is already hosted — just update the auth redirect / allowed URLs to the Vercel domain.
- **Re-run the Block 6 two-account test against production.** That's the deploy's definition of done.

*Deliverables to write down while it's fresh (short, plain-language — these are your interview defense):* why the corpus is a baked-in build artifact rather than rebuilt on cold start; why the backend needs a paid/RAM-adequate tier; how secrets are split (anon key ships to the browser, service key never does).

---

## DAY AFTER — scalability, and LangGraph *only if it earns its place* (limited time)

The rule: **LangGraph is a means, not the goal.** Reimplement the RAG orchestration in it *iff* it makes the system more scalable or clearly more maintainable — otherwise the current linear `answer()` pipeline stays and LangGraph goes on the future-scope list with a written reason.

**1. Learn LangGraph (concepts first).** What a graph of nodes + a shared state buys you over a straight function: explicit branching (e.g. low-confidence → refuse vs. answer), retries/checkpoints per node, streaming, and — the scalability angle — the ability to fan out or parallelize steps and to swap/insert stages (rerank, multi-hop, per-user memory merge) without rewriting the flow.

**2. Honestly assess where *this* design strains before adding anything.** Candidate pressure points, each with the current answer and where it'd break:
- FAISS is in-process per backend instance → doesn't shard across replicas (fine at one box + a few thousand vectors; the deferred pgvector/managed-index path is the answer if the corpus grows).
- `supabase.auth.get_user()` is a network hop per request → local JWT verification is the upgrade under load.
- Groq free-tier rate limits → the daily quota already protects it; a real queue/backpressure is the next step.
- Single synchronous `answer()` call → where LangGraph's node model would actually help (parallel retrieval + rerank, streaming tokens, resumable runs).

**3. Decide, then act.** If LangGraph clearly helps: port `answer()` into a small graph (retrieve → build_prompt → generate → parse, with the low-confidence branch as an explicit edge), keeping the *pure functions* from `rag.py` as node bodies so nothing is thrown away and `test_rag.py` still guards them. If it doesn't clearly help yet: write one paragraph on why, and stop. Either outcome is a good outcome — the reasoning is the deliverable.

---

## Interview-defense checklist (what this build lets you claim, unprompted)

- [ ] **The store split & why:** shared corpus in in-memory FAISS (static, read-only, exact flat search at a few thousand vectors); per-user chats in Postgres rows (mutable, private, must survive restarts + stay isolated).
- [ ] **Multi-tenant isolation, enforced twice:** app-level `user_id` scoping from the verified JWT + Supabase RLS as the DB backstop — and *why* a DB-enforced backstop beats trusting yourself to always filter in app code.
- [ ] **Auth:** how a request proves who it's from (Supabase JWT verified in FastAPI) and how `user_id` scopes every private query.
- [ ] **Token system:** provider's *real* counts (not estimates), summed per-user-per-day, checked before the call; why prompt tokens count against quota.
- [ ] **Retrieval:** threshold-filtered (not fixed top-k), per-modality (text vs table searched separately then merged), floored + low-confidence-flagged — backed by the measured numbers in `docs/rag.md`.
- [ ] **Grounding:** context-only + mandatory `[n]` citations + permission-to-refuse, each rule mapped to a failure mode; phantom citations surfaced, not stripped.
- [ ] **Why cosine-on-embeddings over TF-IDF/MinHash-LSH,** and why exact brute-force (flat FAISS) instead of an approximate index at this scale.
- [ ] **Continuity:** shipped as a recency window; per-account *vector* memory is designed (merge of shared FAISS + per-user rows) but deferred — know the difference cold.
- [ ] **Deployment:** why the corpus index is a baked-in build artifact, why the backend needs adequate RAM, how anon vs service keys split.
- [ ] **Scalability:** where this design strains and what the next move is at each point (and whether LangGraph earned its place, with the reason).
- [ ] **Honest scope:** plagiarism is future scope, but the engine is plagiarism-ready by construction — same pipeline, `content_type`/`source_type` tags already on every chunk. Scoping maturity, not absence.
