# Deployment — plan + reference (Google Cloud Run)

Status: **ready to execute.** `backend/Dockerfile` + `backend/.dockerignore` are built and correct (multi-stage, models pre-baked, non-root, `$PORT`-driven). This doc is the actual step-by-step for getting that image onto Cloud Run. Read [`docs/teachings/deployment-teachings.md`](../teachings/deployment-teachings.md) first if any term below (region, concurrency, revision, Secret Manager) isn't already familiar — that doc explains the *why* behind every flag used here.

## 1. Architecture recap

| Piece | Where | Docker? | Why |
|---|---|---|---|
| Backend (FastAPI + torch + faiss + sentence-transformers + pymupdf4llm + reranker) | **Google Cloud Run** | **Yes** | A real, persistent Python service with heavy exact-version ML dependencies. Needs a container host, not a static-site host. |
| Frontend (Next.js) | **Vercel** | No | Vercel deploys Next.js natively from a GitHub repo — no Dockerfile needed. |
| Database / Auth / Storage | **Supabase** (`ap-south-1`, Mumbai) | N/A | Already fully hosted. Nothing to deploy — just point env vars at it. |

**Why Cloud Run, not Railway/Fly (correcting the earlier draft of this doc):** Railway's free tier is now a 30-day/$5 trial only; Fly.io removed its permanent free tier in 2024 and gives a 2-hour trial. Neither fits "least/no payment" for an ongoing personal project. Cloud Run has a genuine **perpetual** free tier — 2,000,000 requests + 180,000 vCPU-seconds + 360,000 GiB-seconds *every month, indefinitely* — which comfortably covers a low-traffic personal project at $0.

**Measured, not guessed, RAM requirement**: loading the embedding model + reranker + FAISS index at startup — before serving a single request — uses **~917MB RSS**, with `torch` alone accounting for ~760MB of that just from being imported. This number drives every sizing decision below.

## 2. Server sizing — the `gcloud run deploy` resource flags

| Flag | Value | Why |
|---|---|---|
| `--memory` | `2Gi` | Headroom above the measured ~917MB baseline, plus room for the PDF-upload path (loads pymupdf4llm's ONNX layout model on top of the baseline) and normal request handling. |
| `--cpu` | `2` | Embedding, reranking, and prompt assembly are CPU-bound work. 1 vCPU risks visibly slower responses under any concurrent load. Real tradeoff to know: since the free tier is metered in vCPU-*seconds*, 2 vCPU burns through the 180,000/month free budget roughly twice as fast as 1 vCPU would for the same wall-clock time — still trivial at personal-project traffic, but worth knowing the mechanism. |
| `--concurrency` | `8` | Cloud Run's *default* is 80 simultaneous requests per instance. That default assumes I/O-bound work where requests mostly wait, not compute. This app's hot path (embed → dense search → BM25 → rerank → LLM call) is CPU-bound; FastAPI runs its sync route handlers in a threadpool, but Python's GIL still serializes the CPU-heavy inner work. At 80 concurrent requests, they'd queue behind each other on the same 2 vCPUs rather than genuinely parallelize — worse latency than just spinning up a second instance. Lowering concurrency makes Cloud Run autoscale out (new instances) sooner instead of piling requests onto one instance that can't actually run them in parallel. |
| `--min-instances` | `0` | Matches the "least/no payment" priority — costs nothing while idle. Trade-off: the next request after any idle period pays the full cold-start cost (see §4 of the teaching doc). Switch to `--min-instances=1` temporarily before a live interview demo if you want zero cold-start risk during that window — small, bounded cost, easy to revert after. |
| `--max-instances` | `5` | A cost safety net, not a performance tune. Caps the worst case (a traffic spike, a client bug retry-looping, a bot hitting the endpoint) at 5× the per-instance cost instead of unbounded. |
| `--cpu-boost` | on | Cloud Run's flag for temporarily allocating extra CPU *during startup only*. Directly targets this app's specific problem — a heavy model/index load at cold start — without paying for the boost during steady-state request handling. |
| startup probe timeout | generous (e.g. `--timeout` on the startup probe, ~30s failure threshold) | Even with models pre-baked into the image (no network fetch), cold start still does real disk I/O + deserialization for ~900MB of state. Give it room before Cloud Run decides the container is unhealthy and restarts it. |

## 3. Region choice

**Goal:** minimize latency on every `/chat` request's calls to Supabase, which lives in `ap-south-1` (Mumbai, AWS).

**Do not assume `asia-south1` (Cloud Run's Mumbai region) is available** — as of this research pass it's listed as invitation-only, not self-serve for a standard account. Before deploying, run:
```bash
gcloud run regions list
```
and pick the closest **generally-available** region to Mumbai from what that command actually shows you at the time — availability changes, so this is a "check now" step, not a fact to hardcode.

One honest caveat worth knowing regardless of which region you land on: Cloud Run (Google Cloud) calling Supabase (hosted on AWS) is a cross-cloud network hop no matter what — traffic leaves Google's backbone at some point either way. Matching regions saves real latency (likely tens of milliseconds), but it's not the dominant factor in this app's response time (the LLM generation call to Groq dwarfs it). Worth doing because it's free, not because it's the main lever.

## 4. Handling the FAISS vector store under autoscaling

This matters because Cloud Run can run **multiple instances of this container simultaneously** under load, and the app has no external vector database — the index lives in the container's own memory.

- **The corpus index is baked into the image** (`COPY index/ ./index/` in the Dockerfile, ~5.7MB, git-tracked deliberately — see `.gitignore`'s own comment). It's read-only: nothing in the running app ever writes to it. Every Cloud Run replica loads its own independent, identical copy into its own RAM at container startup (`load_default_retriever()` in `app/main.py`'s `lifespan()`).
- This is the *clean* case for horizontal scaling: **no shared mutable state, no coordination, no cache invalidation.** Scaling out just means "run more copies of the same read-only data" — no synchronization problem exists because nothing changes after the image is built.
- **Per-user data is a different, already-correct story.** Uploaded document chunks live in Supabase Postgres (`document_chunks` table); uploaded figure/formula image crops live in Supabase Storage. Neither lives on local disk or in-process memory. Every replica queries the same shared Postgres/Storage regardless of which instance happens to handle a given request — so there's no session-stickiness requirement anywhere in this app. A user's second message can land on a completely different Cloud Run instance than their first, and nothing breaks.
- **Known operational gotcha** (already flagged in `.gitignore`'s own comment, restated here because it's easy to hit): if you rebuild the corpus locally (`scripts/build_index.py`) — say, to add new papers — but forget to `git commit` the updated `index/corpus.index` + `corpus_meta.json` and redeploy, the live service keeps running fine and **silently serves the old corpus.** No crash, no error, no warning — just answers that don't reflect the papers you thought you'd added. The only defense is discipline: rebuild → commit → redeploy, every time, as one unit.
- **Upgrade path if the corpus outgrows "bake it into the image"** (not needed today at 5.7MB, but worth having thought through): move `index/` to a Cloud Storage bucket and download it once at container **startup**, not per-request — same "build artifact, not rebuilt live" principle as today, just fetched from object storage instead of baked in. This is a real, standard pattern for larger indexes and a good answer if asked "how would this scale to a 10,000-paper corpus."

## 5. Prerequisites (do these before deploying anything)

1. Create a GCP project (or use an existing one) and link a billing account. A card must be on file even for free-tier-only usage — Google's Feb 2026 policy requires it — but usage within the Always Free limits bills exactly $0.
2. Enable the required APIs: Cloud Run API, Artifact Registry API, (Cloud Build API if you plan to use git-triggered builds later).
3. **Set a budget alert before deploying anything** — e.g. a $5 or $10 threshold in GCP Billing → Budgets & alerts. This is the single highest-leverage, five-minute safety net for the "least/no payment" priority: it emails you long before any config mistake (a forgotten `--max-instances`, a retry loop, an actual traffic spike) turns into a real bill. Do this first, not as an afterthought.

## 6. IAM — the deploying account needs these roles

- `roles/run.admin` — deploy and manage Cloud Run services
- `roles/iam.serviceAccountUser` — let Cloud Run act as its runtime service account
- `roles/artifactregistry.writer` — push images

Missing any of these produces an opaque "permission denied" error with no obvious next step — confirm them before the first deploy attempt, not after hitting the error.

## 7. Artifact Registry setup (one-time)

```bash
gcloud artifacts repositories create researchos \
  --repository-format=docker \
  --location=<your chosen region> \
  --description="ResearchOS backend images"
```
Use Artifact Registry, not the old Google Container Registry (`gcr.io`) — GCR is deprecated; tutorials that reference it are outdated.

## 8. Build + push the image

**First deploy — local build, full visibility:**
```bash
cd backend
docker build --platform linux/amd64 -t <region>-docker.pkg.dev/<project-id>/researchos/backend:latest .
docker push <region>-docker.pkg.dev/<project-id>/researchos/backend:latest
```
`--platform linux/amd64` is required if building on a non-x86 machine (e.g. Apple Silicon) — Cloud Run only runs x86-64 images. On this project's Linux x86_64 dev machine it's a no-op, but it's cheap insurance and worth keeping in the command regardless.

**Later — automate it:** connect a Cloud Build trigger to the GitHub repo (build on every push to `main`, path-filtered to `backend/**`) once the manual flow above is familiar. This is the "push to deploy" experience Vercel already gives you for the frontend, applied to the backend.

## 9. Secrets handling

**Required environment variables** (verified directly against the code — note these are enforced in *two different files*, easy to miss if you only check one):

| Var | Required? | Default | Enforced in |
|---|---|---|---|
| `SUPABASE_URL` | **Yes** | — | `backend/app/main.py:70`, `_required_env()` |
| `SUPABASE_SERVICE_ROLE_KEY` | **Yes** | — | `backend/app/main.py:71`, `_required_env()` |
| `GROQ_API_KEY` | **Yes** | — | `backend/engine/rag.py`'s `make_client()` — **not** checked by `main.py`'s own helper |
| `DAILY_TOKEN_LIMIT` | No | `80000` | `backend/app/main.py:72` |
| `CORS_ORIGIN` | No | `http://localhost:3000` | `backend/app/main.py:73-74` — **comma-separated** if you need more than one allowed origin |

All three required values fail loud **at container startup**, not later at request time — `make_client()` and the Supabase client are both constructed eagerly inside `lifespan()` (`app/main.py:86-93`). A missing secret shows up as a crashed revision / failed deploy, not a mysterious runtime 500 discovered days later. That's a real design strength worth being able to state explicitly.

**Staged approach:**
- **First deploy:** pass everything via `--set-env-vars` directly on `gcloud run deploy`. Fewer new concepts to juggle on the first attempt. One thing to know: these values are visible in plaintext to anyone with read access to the project, via `gcloud run services describe` or the Console UI — this is the exact reason Secret Manager exists.
- **Recommended upgrade, once comfortable:** move the two genuinely sensitive values — `GROQ_API_KEY` and `SUPABASE_SERVICE_ROLE_KEY` — into Google Secret Manager, referenced via `--set-secrets` instead of `--set-env-vars`. The service-role key in particular bypasses Row Level Security (see `app/main.py`'s own module docstring), so it's meaningfully more dangerous if leaked than a typical API key. Keep `CORS_ORIGIN` and `DAILY_TOKEN_LIMIT` as plain env vars — they're not secrets.
- The interview-defensible part isn't "I used Secret Manager" — it's correctly identifying *which* two values needed it and being able to explain *when* you'd introduce it (secret reuse across multiple services, audit-log requirements, rotating a key without a redeploy). Doing this staged, and being able to explain the staging, demonstrates that more clearly than jumping straight to Secret Manager without being able to say why.

## 10. First deploy command

```bash
gcloud run deploy researchos-backend \
  --image=<region>-docker.pkg.dev/<project-id>/researchos/backend:latest \
  --region=<your chosen region> \
  --memory=2Gi \
  --cpu=2 \
  --concurrency=8 \
  --min-instances=0 \
  --max-instances=5 \
  --cpu-boost \
  --set-env-vars="SUPABASE_URL=...,SUPABASE_SERVICE_ROLE_KEY=...,GROQ_API_KEY=...,DAILY_TOKEN_LIMIT=80000,CORS_ORIGIN=http://localhost:3000" \
  --allow-unauthenticated
```

One thing to know before running this: **Cloud Run injects its own `PORT` environment variable at runtime — it defaults to `8080`, not the `8000` the Dockerfile uses for local `docker run` testing.** The app doesn't care either way (`uvicorn`'s `--port ${PORT}` in the Dockerfile CMD reads whatever it's given), but if you ever get a "connection refused" debugging a live deploy, don't assume 8000 — check what Cloud Run actually set.

`--allow-unauthenticated` is needed because this is a public API the frontend calls directly (auth is handled at the application layer via Supabase JWTs, not at the Cloud Run IAM layer).

## 11. Verify the deploy — two distinct checks, not one

1. **`GET /health`** — confirms models + FAISS index loaded successfully (`app/main.py:204-213` reads `app.state`, no external calls). A 200 here proves the container started correctly. It does **not** prove Groq or Supabase are actually reachable from this deployment — `/health` never pings either of them.
2. **A real end-to-end smoke test**: one full `/chat` request (proves Supabase read/write + the Groq call + retrieval all work together, not just that the clients constructed without error) and one `/documents` upload (proves the ONNX layout-model path, which neither `/health` nor `/chat` touches at all).

## 12. Connect to the frontend

- `CORS_ORIGIN` can't be set correctly until the Vercel URL exists — deploy the backend first with a placeholder (e.g. `http://localhost:3000`), deploy the frontend to Vercel, then come back and update `CORS_ORIGIN` to the real Vercel domain via `gcloud run services update researchos-backend --update-env-vars CORS_ORIGIN=<real-vercel-domain>,...`. Two passes, not one — don't expect to know the final value upfront.
- In Supabase → Authentication → URL Configuration, add the Vercel domain to the allowed redirect URLs.
- Re-run the **two-account isolation test** (the existing definition-of-done from local dev) against the live URLs: two accounts, confirm chats/uploads never cross, quota counts independently.

## 13. What you do vs. what I do

| You | Me |
|---|---|
| Create the GCP project, link billing, enter any payment method | Write and review every `gcloud`/`docker` command before you run it |
| Approve the IAM roles in §6 | Build and test the image locally once Docker is running |
| Confirm the budget alert threshold | Debug deploy failures, read logs, adjust config |
| Create the Vercel account, connect the repo | Keep this doc and the teaching doc up to date as things change |

I can't create accounts, enter payment details, or approve IAM permissions on your behalf — those are yours by design, not a limitation I'm working around.

## 14. Risks / gotchas

- **Cold starts.** At `--min-instances=0`, the first request after any idle period pays the full ~917MB model-load cost — several seconds. This was **already solved for the "re-download from HuggingFace" version of this problem** (models are pre-baked into the image, `HF_HUB_OFFLINE=1` guarantees no network fetch) — what remains is just the cost of loading that pre-baked state into memory, which `--cpu-boost` (§2) directly targets.
- **Concurrent cold starts under burst traffic.** If several requests arrive simultaneously while scaled to zero, Cloud Run can spin up *multiple* instances in parallel — each independently paying the full model-load cost, not queued behind one shared warm-up. Slightly counterintuitive, worth being able to explain if asked "what happens under a traffic spike from zero."
- **Image size.** `torch` alone is large; expect a multi-GB image even after the multi-stage trim. Affects deploy (build/push) time, not runtime cost.
- **Request timeout.** Cloud Run's default is 5 minutes (configurable up to 60). This pipeline's worst-case latency (embed → hybrid search → rerank → LLM generation) comfortably fits inside the default — a confirm-it's-fine note, not something to change.
- **Artifact Registry storage isn't free and isn't self-cleaning.** Every `docker push` adds a new image version; old ones aren't automatically deleted and their storage isn't covered by Cloud Run's free tier. Set a cleanup policy once this becomes a habit: `gcloud artifacts repositories set-cleanup-policies`.
