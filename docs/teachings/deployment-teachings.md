# Deployment Teachings — Google Cloud Run

**Purpose of this document:** teach you the concepts underneath [`docs/planning/deployment.md`](../planning/deployment.md), not just hand you commands to copy. Every section is grounded in this project's actual numbers and code — the goal is that you could explain any flag in the deployment doc under questioning, in an interview or otherwise.

**How to use this doc:** Part 1 is load-bearing — read it before you run your first `gcloud run deploy`. Part 2 is real but not urgent — CI/CD, custom domains, and observability matter once the app is live and stable, not on day one. Don't let Part 2 block you from actually deploying.

---

# Part 1 — read this before you deploy

## 1. What a cloud region is, and why it matters here

A "region" is a physical cluster of Google's data centers in one geographic area (`asia-south2` is Delhi, `asia-southeast1` is Singapore, and so on). Every request your deployed backend makes to Supabase has to physically travel from wherever Cloud Run is running to wherever Supabase's `ap-south-1` (Mumbai, on AWS) servers are. Distance costs real, measurable milliseconds.

**The twist specific to this project:** Cloud Run is a Google Cloud product; Supabase is hosted on AWS. Even if you pick the Cloud Run region physically closest to Mumbai, you're still making a *cross-cloud* network call — the two providers don't share a backbone the way, say, two services inside the same AWS region would. Matching regions still helps (it minimizes the "last mile" on each end), but it doesn't make the call free or eliminate cross-cloud latency entirely. This is worth being able to say plainly in an interview: **"I picked a Cloud Run region close to my database's region to minimize latency, understanding that a cross-cloud provider boundary still exists regardless — that's an inherent characteristic of using best-of-breed managed services from different vendors, not something region choice alone solves."** That's a more accurate and more impressive answer than pretending region-matching makes the problem disappear.

## 2. Container registries — why `docker run` on your laptop can't reach "the cloud"

When you run `docker build` on your machine, the resulting image exists only in your machine's local Docker daemon. Cloud Run can't see your laptop — it needs the image to live somewhere it *can* reach over the network. That's what a **container registry** is: a storage service specifically for Docker images, with versioning (tags) built in.

Google's current one is **Artifact Registry**. You'll see older tutorials reference **Container Registry** (`gcr.io`) — that's the deprecated predecessor; don't follow instructions built around it. The workflow is always the same three steps: `docker build` (create the image locally) → `docker push` (upload it to the registry) → tell Cloud Run which image+tag in the registry to run.

## 3. IAM and service accounts

**IAM** (Identity and Access Management) is Google Cloud's permission system — it answers "is this identity allowed to do this action on this resource." Two identities matter for this deployment:

- **You** (the human deploying) need permission to *create and manage* Cloud Run services and *push images* to Artifact Registry. That's the three roles in the deployment doc's §6 (`run.admin`, `iam.serviceAccountUser`, `artifactregistry.writer`).
- **The running container itself** also has an identity — a **service account** — that it uses to make its own calls (though in this app, the actual Supabase/Groq calls are authenticated via API keys passed as env vars, not via GCP's own service-account identity, so this matters less here than in apps that call other GCP services directly).

Get a role wrong and you get "permission denied" with no further explanation — it doesn't tell you *which* role was missing. That's why the deployment doc calls this out as its own step, before the first deploy attempt, not as a thing to debug reactively.

## 4. Secrets vs. environment variables

Both are ways to get a value (an API key, a URL) into your running container without hardcoding it in the source code. The difference is **who can see the value afterward**:

- **Plain environment variables** (`--set-env-vars` on Cloud Run) are stored as part of the service's configuration and are visible in plaintext to anyone with read access to the project — via `gcloud run services describe` or the Cloud Console. Convenient, but not access-controlled at the value level.
- **Secret Manager** (`--set-secrets`) stores the value in a separate, access-controlled vault. Reading it requires an explicit IAM grant, every access is logged (audit trail), and you can rotate the value without redeploying the service (the running container just needs to be told to reload it, depending on how you wire the reference).

For this project: `GROQ_API_KEY` and `SUPABASE_SERVICE_ROLE_KEY` are the two values worth graduating to Secret Manager once you're comfortable with the basic deploy flow — the service-role key in particular bypasses Supabase's Row Level Security entirely, so it's a meaningfully bigger blast radius if it leaks than a typical API key. `CORS_ORIGIN` and `DAILY_TOKEN_LIMIT` aren't secrets at all; there's no reason to move them.

## 5. Autoscaling mechanics — the Cloud Run vocabulary

This is the core of "how would this handle real traffic," and it's worth understanding precisely, not just knowing the flag names.

- **Instance**: one running copy of your container. Cloud Run can run zero, one, or many simultaneously.
- **Concurrency**: how many requests one instance will accept *at the same time* before Cloud Run decides to start a second instance instead of queueing more work onto the first. Default is 80. This project sets it to **8**, deliberately lower — reasoning below.
- **Cold start**: what happens when a request arrives and there are zero warm instances. Cloud Run has to start a brand-new container from scratch — for this app, that means importing `torch` (~760MB just from the import), loading the embedding model, the reranker, and the FAISS index (~917MB total measured) before it can even accept the request. That takes real, multi-second wall-clock time.
- **`min-instances`**: the floor. `min-instances=0` means Cloud Run is allowed to scale all the way down to nothing when there's no traffic — you pay $0 while idle, but the *next* request after any idle period is a cold start. `min-instances=1` keeps one instance permanently warm — you pay a small continuous cost, but every request is fast, no cold starts ever.
- **`max-instances`**: the ceiling. Caps how many simultaneous instances can exist, which caps your worst-case cost under a traffic spike or a bug.
- **CPU boost**: a Cloud-Run-specific feature that allocates *extra* CPU only during the container's startup phase, then drops back to the configured `--cpu` value once it's serving requests. It exists specifically for apps like this one, where startup is expensive (model loading) but steady-state serving isn't as CPU-hungry.

**Why concurrency was lowered from the default of 80, specifically:** this app's per-request hot path — embed the query, search the FAISS index, run BM25, rerank candidates through a cross-encoder, assemble the prompt — is genuinely CPU-bound work, not I/O-bound waiting. Python's GIL means only one thread can execute Python bytecode at a time per process, even though FastAPI runs sync route handlers in a thread pool. If Cloud Run let 80 requests pile onto one instance's 2 vCPUs, they'd mostly queue behind each other rather than run in parallel — you'd get worse latency than if Cloud Run had just started a second instance sooner. Lowering concurrency tells Cloud Run "don't overload one instance with CPU-bound work — scale out instead."

## 6. Health, startup, and liveness probes

A **probe** is Cloud Run periodically hitting an endpoint on your container to answer a specific question:
- **Startup probe**: "has this container finished initializing?" Checked once, right after the container starts, before Cloud Run will route any real traffic to it. This app's startup does real work (load ~917MB of models) — the probe needs a generous timeout, or Cloud Run will decide the container is broken and restart it mid-load.
- **Liveness probe**: "is this container still healthy, ongoing?" Checked repeatedly for the life of the instance. If it fails, Cloud Run restarts the container.

**A precise, important limitation to know about this app's own `/health` endpoint** (`backend/app/main.py:204-213`): it reports whether the models and FAISS index loaded successfully — it reads values already sitting in `app.state`. It does **not** make a live call to Groq or to Supabase. A 200 from `/health` proves the container started correctly; it does not prove your `GROQ_API_KEY` or Supabase credentials are actually valid and reachable right now. That's exactly why the deployment doc's verification step (§11) insists on a *second*, separate check — an actual `/chat` request — rather than treating `/health` alone as proof the deploy works end-to-end.

## 7. What a "revision" is

Every time you deploy (a new image, or even just changed config flags), Cloud Run creates a new, **immutable revision** — it never modifies a running one in place. By default, 100% of traffic moves to the newest revision, but you can split traffic between revisions (e.g. 90% new / 10% old, a canary rollout) or roll back instantly by pointing traffic at a previous revision — no rebuild needed, since the old revision's image still exists.

If you've already deployed the frontend to Vercel, this is the same mental model Vercel uses for its own deployments — every push creates a new, addressable deployment, and "production" is just whichever one currently has traffic pointed at it. Same idea, different vendor.

## 8. Statelessness — why the FAISS index setup already fits this model

An instance is "stateless" if you could kill it and start a brand-new one without losing anything that matters. This app already satisfies that:
- The shared corpus (FAISS index) is read-only and baked into every image — killing an instance and starting a new one just means the new one re-loads the same unchanging data.
- Per-user data (uploaded documents, chat history) lives in Supabase, not on any instance's local disk or in-process memory — it survives regardless of which instance (or how many) handled past requests.

This is *why* autoscaling — running N identical copies simultaneously — works cleanly here with zero extra engineering. Contrast with an app that kept, say, an in-memory session cache per instance: that app would need "sticky sessions" (routing a given user's requests back to the same instance every time) or a shared cache (Redis) to scale out correctly. This app needs neither, because nothing mutable lives inside any single instance.

## 9. Cost and billing mechanics

Cloud Run bills based on **actual resource consumption while handling requests** (not while idle, if `min-instances=0`): roughly `vCPU-seconds used × price + GiB-seconds used × price + request count × price`, each metered against its own monthly free-tier bucket (180,000 vCPU-seconds / 360,000 GiB-seconds / 2,000,000 requests) before any charge applies.

The one **non-negotiable first step**, before any of this becomes relevant: **set a budget alert** in GCP Billing (a $5 or $10 threshold takes five minutes to configure). It's not a spending cap — it just emails you the moment projected spend crosses the threshold, which is the cheapest possible insurance against a config mistake (forgetting `--max-instances`, a client stuck in a retry loop, a genuine unexpected traffic spike) turning into a real bill before you notice. Do this *before* the first deploy, not after something goes wrong.

---

# Part 2 — future scope (not needed for your first deploy)

## 10. CI/CD basics — what a Cloud Build trigger actually automates

Right now, deploying means: you run `docker build` and `docker push` locally, then `gcloud run deploy`, by hand. A **Cloud Build trigger** automates that: connect the GitHub repo, and every push to `main` (optionally filtered to only trigger when files under `backend/**` change) kicks off the same build-and-deploy sequence in Google's cloud instead of on your machine. This is the same "push to deploy" experience Vercel already gives you for the frontend — worth setting up once the manual flow is second nature, not before.

## 11. Custom domains and DNS

Cloud Run gives you a generated `*.run.app` URL by default — perfectly fine for a personal project. Pointing a real domain at it later is a DNS configuration step (a `CNAME` or `A` record at your domain registrar, plus verifying domain ownership in Cloud Run's domain mappings) — not a code or Dockerfile change.

## 12. Observability

Cloud Run automatically captures anything your app writes to `stdout`/`stderr` and sends it to **Cloud Logging** — no setup required, this already works the moment you deploy. What you get for free from that is plain-text log lines, searchable but not structured. The natural next step, if you want to *filter by severity* or query specific fields later, is switching to **structured JSON logging** (each log line is a JSON object with fields like `severity`, `message`, `user_id`) — Cloud Logging parses that automatically into filterable fields in its UI. Not needed to get started; worth knowing as the answer to "how would you add production-grade observability to this" if asked.
