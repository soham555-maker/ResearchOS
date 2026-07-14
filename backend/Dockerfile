# syntax=docker/dockerfile:1
#
# Multi-stage build: the "builder" stage has pip's build tools, cache, and
# the model pre-download step; the "runtime" stage copies ONLY the installed
# packages + model cache + actual app code out of it, so none of that
# build-time weight (pip's download cache, wheel files) ends up shipped.
#
# WHY THIS SET OF FILES, NO MORE: only app/, engine/, and index/ are copied
# into the runtime stage. tests/, scripts/, legacy/, corpus/ (the raw PDFs,
# re-downloadable via scripts/fetch_corpus.py), test_pdfs/, and .env are all
# dev-only or secret — none of them are read by the running API
# (see docs/planning/project-restructure.md's file-by-file map). This keeps
# the image lean and makes sure no secret ever gets baked into a layer.
#
# THE CORPUS INDEX IS A BUILD ARTIFACT, NOT REBUILT HERE: index/ (~6MB) is
# COPYd in directly, and is DELIBERATELY git-tracked (see .gitignore) so a
# git-based build (Cloud Build reading this repo) actually has it to copy.
# Rebuilding it here would mean re-downloading the corpus and re-embedding
# 1,878 chunks on every deploy — slow, and pointless since the corpus
# doesn't change between deploys. If the corpus ever grows past a few tens
# of MB, the upgrade path is: stop committing it, store it in a Cloud
# Storage bucket instead, and download it once at container STARTUP (not
# per-request) — same "build artifact, not rebuilt live" principle, just
# fetched from object storage instead of baked into the image. Not needed
# at today's ~6MB.
#
# MODELS ARE PRE-DOWNLOADED AT BUILD TIME, NOT LEFT TO RUNTIME: without this,
# every cold start (Cloud Run's scale-to-zero, in particular) would re-fetch
# ~220MB of HuggingFace model weights (bge-small + the cross-encoder) over
# the network before it could serve a single request — real added latency,
# and a hard dependency on HuggingFace's servers being reachable at that
# exact moment. Baking them in means a cold start only ever reads local
# disk. HF_HUB_OFFLINE=1 at runtime makes this a hard guarantee: if the
# cache is ever incomplete, the app fails loudly at startup instead of
# silently hanging on a network call in production.

FROM python:3.14-slim AS builder

WORKDIR /build

COPY requirements.txt ./
# torch's default PyPI wheel pulls in GPU/CUDA dependencies (hundreds of MB of
# nvidia_* packages) that this app never uses — the reranker and embedding
# model both run CPU-only (see engine/reranker.py's device='cpu'). Installing
# from PyTorch's own CPU-only wheel index first means the later
# `pip install -r requirements.txt` finds torch's requirement already
# satisfied and skips it, so no CUDA packages ever get pulled at all — a
# smaller, faster, more reliable build, not just a smaller final image.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download both models into a fixed, known cache directory. This is the
# SAME two constructor calls api.py's lifespan makes at real startup
# (Reranker() -> CrossEncoder(...), load_default_retriever() ->
# SentenceTransformer(...)) — running them here at build time, once, is what
# lets the runtime stage skip the network entirely.
ENV HF_HOME=/opt/hf_cache
RUN python -c "\
from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device='cpu')"


FROM python:3.14-slim AS runtime

WORKDIR /app

# Pull the installed packages + console scripts (uvicorn, etc.) and the
# pre-downloaded model cache out of the builder stage. Nothing else from
# that stage (pip's own cache, source wheels) rides along.
COPY --from=builder /usr/local/lib/python3.14/site-packages /usr/local/lib/python3.14/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /opt/hf_cache /opt/hf_cache

# HF_HOME must match the build-time path exactly, or the runtime load will
# find an empty cache and either fail (with HF_HUB_OFFLINE=1, below) or try
# a network fetch anyway (without it) — the whole point of pre-baking would
# be silently lost.
ENV HF_HOME=/opt/hf_cache
ENV HF_HUB_OFFLINE=1

# Explicit, unambiguous: makes "engine" importable as a top-level package
# from anywhere in the process, regardless of how uvicorn itself resolves
# "app.main:app" internally. No editable-install symlink to go stale across
# the stage boundary (see docs/planning/project-restructure.md's "engine as
# an editable pip package" note — same underlying need, simpler fix here
# since this image only ever runs one entrypoint, never the test/script
# files that motivated the pip -e install for local dev).
ENV PYTHONPATH=/app

COPY app/ ./app/
COPY engine/ ./engine/
COPY index/ ./index/

# Run as a non-root user — standard container hardening, costs nothing here.
# Owns /opt/hf_cache too: sentence-transformers/huggingface_hub still touch
# a couple of small metadata/lock files in the cache dir on load even when
# fully offline, so it must be writable by whoever the process runs as.
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app /opt/hf_cache
USER appuser

# Secrets (GROQ_API_KEY, SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, CORS_ORIGIN,
# DAILY_TOKEN_LIMIT) are NEVER baked into the image — they're injected as
# real environment variables by the hosting platform (Cloud Run) at
# runtime, exactly like .env does locally. This Dockerfile has no ARG/ENV
# for any of them on purpose.

# PORT is deliberately an env var, not hardcoded: Cloud Run injects its own
# $PORT at runtime (via the PORT env var) and expects the app to listen on
# it, not on a fixed value the platform doesn't control.
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=4)" || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
