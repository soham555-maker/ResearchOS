# Project Restructure — industry-standard folder layout (plan)

Status: **DONE + verified (2026-07-11/12).** All 13 migration steps completed, full regression + live smoke test passed at each gate. Purely a mechanical reorganization — no logic changes, confirmed by identical test results and identical corpus chunk count (1878) before and after.

> **Implementation notes (things the plan didn't fully anticipate):**
> - **`python tests/test_x.py` direct invocation doesn't add `backend/` to `sys.path`** (only the script's own directory) — the plan's "run from backend/" convention alone wasn't sufficient for cross-package imports (`engine.x`) to resolve. Fixed properly, not worked around: added `backend/pyproject.toml` (`packages = ["engine"]`) and `pip install -e .` — `engine` is now a genuinely editable-installed package, importable from anywhere in the venv regardless of CWD or invocation style. Verified: `import engine.hybrid` resolves identically from `/tmp` and from the repo root. Data-path relative strings (`index/`, `.env`, `corpus_manifest.json`) still need `backend/` as CWD — that part of the plan's convention stands.
> - **The moved `venv/` was broken**, not just moved — `pip`'s shebang (and similar console-script shebangs) hardcode the venv's absolute path at creation time, so `backend/venv/bin/pip` pointed at the now-nonexistent old location. Fixed by deleting and recreating fresh at `backend/venv`, reinstalling from `requirements.txt` — cleaner than trying to patch stale shebangs.
> - **One `.gitignore` pattern silently broke on the move**: `corpus/pdfs/` (a pattern with an internal slash) is anchored to the `.gitignore`'s own directory per gitignore semantics, so it stopped matching once nested under `backend/`. Patterns with only a trailing slash (`venv/`, `index/`) match at any depth and were unaffected. Fixed with `**/corpus/pdfs/`. Caught via `git check-ignore -v`, not assumed.
> - **One file the original inventory missed**: `docs/future-scope-figures.md` (an early design sketch superseded by `upload-visual-pipeline.md`) — filed under `docs/planning/` alongside `PLAN.md` for the same "historical, superseded, kept as reference" reason.
> - Doc run-instructions updated for the new paths in `docs/engineering/{rag,ingest}.md` and `docs/planning/SPRINT.md`'s reference table (Teachings/ left as period-accurate historical record, same treatment as PLAN.md itself). `frontend/package.json`'s `"name": "web"` updated to `"researchos-frontend"`.
> - Both stray debug files (`my_output.txt`, `attention_extracted.txt`) deleted — confirmed with the user first, per this doc's own note.

Locked decisions (from the requirements discussion):

| Question | Decision |
|---|---|
| Docs folder name | **`docs/`** (already exists, industry standard) — not `context/`. |
| Backend restructuring depth | **Minimal**: move files into subpackages, package-ify with `__init__.py`, rewrite imports. `api.py` moves as ONE file into `app/` — no router split this pass. |
| `cosine_search` (dead code since `hybrid_search` replaced it) | **Move to `backend/legacy/`**, along with its dedicated tests. Stale `api.py` docstring reference to it gets fixed. |

This doc describes the TARGET structure — once implemented, this file itself moves to `docs/planning/project-restructure.md` per the new layout.

---

## Why now, and why this shape

The repo is currently ~30 Python files flat at repo root, plus `web/` for the frontend, plus markdown scattered across root/`docs/`/`Teachings/`. That was the right call while building fast (today), but it's not what you'd show in an interview or hand to another engineer. This reorg gets to a standard, self-explanatory layout: `frontend/` + `backend/` at the top, and inside `backend/` a clean split between the served app, the ML/RAG pipeline, tests, one-off scripts, superseded code, and data — the same shape any FastAPI + ML-pipeline project on GitHub would use.

---

## Target tree

```
ResearchOS/
├── README.md                          # stays at root (only .md file outside docs/)
├── .gitignore
├── .claude/                           # harness config, untouched
│
├── frontend/                          # renamed from web/ — otherwise untouched internally
│   ├── src/
│   ├── package.json
│   ├── .env.local
│   └── ...
│
├── backend/
│   ├── app/                           # the FastAPI serving layer
│   │   ├── __init__.py
│   │   └── main.py                    # was api.py — ONE file, unsplit this pass
│   │
│   ├── engine/                        # the ML/RAG pipeline (the folder you asked for)
│   │   ├── __init__.py
│   │   ├── ingest.py                  # IngestionPipeline (v1 + v2)
│   │   ├── visual_ingest.py           # pymupdf4llm layout model, figure/formula crops
│   │   ├── table_extract.py           # pdfplumber table detection (v1 path)
│   │   ├── vector_store.py            # FaissStore
│   │   ├── retrieval.py               # Retriever, RetrievalConfig, KeywordIndex
│   │   ├── hybrid.py                  # tokenize, rrf_fuse
│   │   ├── reranker.py                # Reranker (cross-encoder wrapper)
│   │   ├── rag.py                     # build_prompt, answer(), citation parsing
│   │   └── documents.py               # upload/corpus asset persistence, hybrid_search
│   │
│   ├── tests/                         # every test_*.py, unchanged content
│   │   ├── __init__.py
│   │   ├── test_ingest.py
│   │   ├── test_index.py
│   │   ├── test_retrieval.py
│   │   ├── test_rag.py
│   │   ├── test_documents.py          # keeps only the hybrid_search checks now
│   │   ├── test_visual_ingest.py
│   │   └── test_hybrid.py
│   │
│   ├── scripts/                       # run by hand, not part of the served app
│   │   ├── build_index.py             # corpus rebuild
│   │   ├── fetch_corpus.py            # download corpus PDFs
│   │   ├── smoke_rag.py               # 4 live milestone transcripts
│   │   ├── eval_retrieval.py          # gold-set benchmark (measurement, not pass/fail — docs/rag.md already draws this eval-vs-test line)
│   │   └── rerank_analysis.py         # Step-2a rank-change probe (still referenced from docs/hybrid-search.md's calibration numbers — NOT legacy)
│   │
│   ├── legacy/                        # superseded, kept for reference, not imported by live code
│   │   ├── __init__.py
│   │   ├── cosine_search.py           # extracted from documents.py — superseded by hybrid_search
│   │   └── test_cosine_search.py      # extracted from test_documents.py
│   │
│   ├── index/                         # FAISS build artifact (gitignored)
│   ├── corpus/                        # downloaded corpus PDFs (gitignored)
│   ├── test_pdfs/                     # manual-testing fixture PDFs (gitignored)
│   ├── corpus_manifest.json
│   ├── eval_questions.json
│   │
│   ├── requirements.txt
│   ├── .env
│   ├── .env.example
│   └── venv/
│
└── docs/
    ├── planning/
    │   ├── PLAN.md                    # was root PLAN.md
    │   ├── SPRINT.md                  # was root SPRINT.md
    │   └── project-restructure.md     # this file
    ├── engineering/
    │   ├── rag.md
    │   ├── ingest.md
    │   ├── upload-visual-pipeline.md
    │   └── hybrid-search.md
    └── teachings/
        ├── day3-teachings.md
        ├── day4-5-plan.md
        └── day4-5-teachings.md
```

**Not moved / cleaned up separately (not "legacy," just stray files):** `my_output.txt` and `attention_extracted.txt` at repo root are old debug dumps from Day 1–2 ingestion testing, not code. Recommend deleting both outright rather than filing them anywhere — confirm before deleting, since they're not something I should assume are disposable.

---

## Why `engine/`, not `rag/`

The pipeline folder can't be named `rag/` — it would contain `rag.py`, creating `backend/engine/rag.py` → `backend.rag.rag`, a needless and confusing self-shadowing package/module name collision. `engine/` avoids the collision, requires zero renames of `rag.py` itself (so no ripple into every `from rag import ...` call site or `test_rag.py`'s name), and matches the project's own established vocabulary — `SPRINT.md` and memory already call this "the RAG engine" throughout.

## Why `scripts/` vs `tests/` for `eval_retrieval.py`

`test_retrieval.py`'s own docstring already draws this line: *"Benchmark (eval) split from assertions (test) — Invariants must hold forever; quality numbers move with config — different lifecycles."* `eval_retrieval.py` prints a report for human review and has no pass/fail assertions; it belongs with `build_index.py`/`smoke_rag.py`/`rerank_analysis.py` in `scripts/`, not `tests/`.

---

## Exact file → destination mapping

| From (repo root today) | To |
|---|---|
| `api.py` | `backend/app/main.py` |
| `ingest.py`, `visual_ingest.py`, `table_extract.py`, `vector_store.py`, `retrieval.py`, `hybrid.py`, `reranker.py`, `rag.py` | `backend/engine/<same name>` |
| `documents.py` | `backend/engine/documents.py` (minus `cosine_search`, see legacy row) |
| `test_ingest.py` … `test_hybrid.py` (7 files) | `backend/tests/<same name>` |
| `build_index.py`, `fetch_corpus.py`, `smoke_rag.py`, `eval_retrieval.py`, `rerank_analysis.py` | `backend/scripts/<same name>` |
| `cosine_search` (function, currently in `documents.py`) | `backend/legacy/cosine_search.py` |
| 4 `cosine_search`-only test functions (currently in `test_documents.py`) | `backend/legacy/test_cosine_search.py` |
| `index/`, `corpus/`, `test_pdfs/`, `corpus_manifest.json`, `eval_questions.json` | `backend/<same name>` (unmoved relative to backend root — see "data stays flat" below) |
| `requirements.txt`, `.env`, `.env.example`, `venv/` | `backend/<same name>` |
| `web/` (entire tree) | `frontend/` |
| `PLAN.md`, `SPRINT.md` | `docs/planning/` |
| `docs/rag.md`, `docs/ingest.md`, `docs/upload-visual-pipeline.md`, `docs/hybrid-search.md` | `docs/engineering/` |
| `Teachings/*.md` (3 files) | `docs/teachings/` |
| `README.md` | unchanged, stays at repo root |

**Data stays flat at `backend/` root, not under a `data/` subfolder.** Moving `index/`/`corpus/`/`test_pdfs/` would touch more relative-path code for no structural benefit, and you explicitly chose the minimal-risk option for backend depth — consistent with that, data directories are left where existing code already expects them (just one level down, under `backend/`).

---

## What actually has to change (not just move)

This is a real risk list, not just a file-mover script. Three categories:

### 1. Every cross-module import (flat → package-qualified)

The investigation found the real import graph — every one of these needs rewriting:

```
api.py         → from documents import ...       → from backend.engine.documents import ...
               → from ingest import ...           → from backend.engine.ingest import ...
               → from rag import ...               → from backend.engine.rag import ...
               → from reranker import ...          → from backend.engine.reranker import ...
               → from retrieval import ...         → from backend.engine.retrieval import ...
build_index.py → from documents/ingest/vector_store import ... → same pattern
documents.py   → import hybrid                     → from backend.engine import hybrid  (or relative: from . import hybrid)
retrieval.py   → import hybrid; from vector_store import FaissStore → relative imports within engine/
ingest.py      → import table_extract              → relative import within engine/
eval_retrieval.py, smoke_rag.py, rerank_analysis.py → all their `from ingest/retrieval/rag/vector_store/hybrid import ...` → package-qualified
tests/*.py     → all their `from ingest/retrieval/rag/vector_store/documents/hybrid/visual_ingest import ...` → package-qualified
```

**Decision needed at implementation time**: relative imports (`from . import hybrid`, `from ..engine import documents`) within `engine/`, vs. absolute (`from backend.engine import hybrid`) everywhere. Recommend **absolute imports everywhere** (simpler mental model, works identically regardless of which file does the importing, standard for a `src`-style layout) — this means every module needs `backend` importable as a package, which means running things from the repo root with `backend/__init__.py` present, OR (simpler) treating `backend/` itself as the root added to `PYTHONPATH`/`sys.path` and using `from engine.documents import ...` style (no `backend.` prefix, since `backend/` IS the working root once you `cd` into it). **This second option matches "run everything with `backend/` as CWD," which is also what fixes category 2 below for free — recommend this.**

### 2. Relative filesystem paths (must keep resolving after the move)

Several modules use bare relative-path strings that only work if the process's working directory is right:
- `retrieval.py`'s `load_default_retriever(index_dir="index", ...)`
- `vector_store.py`'s save/load paths
- `build_index.py`'s `MANIFEST_PATH = "corpus_manifest.json"`, `PDF_DIR = "corpus/pdfs"`, `INDEX_DIR = "index"`
- `.env` loading via `load_dotenv()` (searches CWD and parents by default)
- `test_pdfs/`-referencing test/script code

**Resolution: standardize on "every backend command is run with `backend/` as the working directory."** `uvicorn app.main:app` run from inside `backend/`, `python scripts/build_index.py` run from inside `backend/`, `python tests/test_x.py` (or `pytest`) run from inside `backend/`. Since `index/`, `corpus/`, `corpus_manifest.json`, `.env` all stay directly under `backend/` (per "data stays flat" above), every existing relative-path string keeps working completely unchanged — this is what makes the "minimal" choice actually minimal. No `pathlib.Path(__file__)`-anchoring rewrite needed anywhere.

### 3. External references to the old paths

- **`.claude/launch.json`** (lives in the OTHER project directory, `/home/soham/Projects/Claude/.claude/launch.json`, not this repo) — the `researchos` preview entry currently runs `cd .../ResearchOS/web && npm run dev -- --port 3002`. Needs updating to `.../ResearchOS/frontend`.
- **Doc cross-references**: `SPRINT.md`, `docs/upload-visual-pipeline.md`, `docs/hybrid-search.md`, and memory all reference file paths like `web/`, `ingest.py`, `retrieval.py` etc. by their current flat/pre-rename paths. These need a pass to update paths (not content) after the move — cosmetic but real, or they'll actively mislead a future reader.
- **This project's memory** (`~/.claude/projects/.../memory/researchos-project.md`) references dozens of flat file paths across the session history. Same cosmetic-but-real update needed, likely as a dedicated "refresh memory paths" pass after the move lands and is verified working — not blocking, but shouldn't be forgotten indefinitely.

---

## Migration sequence (verify after every step, not just at the end)

Matches how every other risky change this session was done — small steps, test after each, never a big-bang move with a single verification at the end.

1. **Frontend rename first** (`web/` → `frontend/`), update `.claude/launch.json`. Verify: `npm run build` in the new location, preview tool reload.
2. **Create the backend skeleton** (`backend/app/`, `backend/engine/`, `backend/tests/`, `backend/scripts/`, `backend/legacy/`, all with `__init__.py`) — empty folders first, nothing moved yet.
3. **Move `engine/` files one at a time**, fixing that file's own internal imports (e.g. `ingest.py`'s `import table_extract` → `import table_extract` still works once both are siblings in `engine/` with relative-friendly imports) — but DON'T fix every caller yet. After all 8 engine files are moved: nothing else in the repo will import correctly yet; that's expected mid-migration.
4. **Move `documents.py`, extracting `cosine_search` into `backend/legacy/cosine_search.py`** as part of the same step (moving it AS the split, not as two separate operations).
5. **Move `tests/`, `scripts/`**, updating each file's imports to the new `engine.` package paths as they're moved (do this in the same pass per file, not as a separate sweep — less chance of a file being left half-updated).
6. **Move `app/main.py`** (was `api.py`), fix its imports, fix the stale `cosine_search` docstring comment while touching this file anyway.
7. **Move data files + `requirements.txt`/`.env`/`venv`** into `backend/`.
8. **Run the FULL test suite from `backend/` as CWD.** This is the first point everything should actually work end-to-end. Fix whatever breaks.
9. **Boot `uvicorn app.main:app` from `backend/`**, hit `/health`, confirm chunk counts match (1878) — proves data paths resolved correctly post-move.
10. **Boot the frontend, run the full manual smoke test** (login, chat, citation, figure, upload) via the preview tool — same bar as every other feature shipped this session.
11. **Move markdown** (`PLAN.md`, `SPRINT.md`, `docs/*.md`, `Teachings/*.md`) into the new `docs/` subfolders. Lower risk (no code depends on doc paths) — done last so it doesn't block anything above.
12. **Sweep doc + memory path references** (cosmetic pass, per category 3 above).
13. Delete `my_output.txt` / `attention_extracted.txt` (confirm with the user first — see the note above).

---

## Out of scope for this pass

- **Splitting `app/main.py` into routers** (`routes/chat.py`, `routes/documents.py`, `schemas.py`, `deps.py`) — you chose minimal; this is the natural next step if the file keeps growing, but it's a separate, riskier change (re-wiring `Depends()`/`app.state` access patterns across multiple files) that deserves its own pass, not bundled into a pure move.
- **`backend/data/` consolidation** (moving `index/`/`corpus/`/`test_pdfs/` under one data root) — explicitly deferred per the minimal-risk choice; noted as a future option, not part of this plan.
- **A real `README.md`** — currently 13 bytes. Out of scope here (you didn't ask for it); worth doing separately before this becomes public/interview-facing.
- **Dockerfile / deploy config** — not written yet (deploy hasn't happened). Whoever writes it next should target `backend/` as the image's working directory per the CWD convention this plan establishes — worth remembering when that day comes.
