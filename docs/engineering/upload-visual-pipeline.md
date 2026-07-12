# Upload Visual Pipeline v2 — figures & formulas (design + build plan)

Status: **Phase A + Phase B DONE (2026-07-10). Corpus "full parity" DONE + verified (2026-07-11)** — the "uploads only, corpus later" line below is now historical; the shared corpus has the full visual pipeline too.

> **Corpus full-parity result (2026-07-11):** the 28-paper corpus was cleaned and rebuilt end-to-end with `process_pdf_v2`, including figure/formula extraction persisted to a SHARED Storage path (`corpus/{paper_id}/{asset_id}.png`, same `document-assets` bucket as uploads — no second bucket needed, since the literal `corpus/` prefix can never collide with a `user_id` UUID). Result: **1,878 chunks (1,358 text, 331 figures, 189 formulas, 0 table** — see the architectural note below), **average 10.7s/paper, 298.5s total** (full numbers in `docs/ingest.md` §6). `documents.persist_visual_assets`/`clean_storage_prefix` were generalized from upload-only helpers (a `path_prefix` param) so uploads and the corpus share ONE implementation — genuine parity, not a parallel one.
>
> **Two real bugs found and fixed during the rebuild** (both now fixed in the shared code, not corpus-specific patches):
> 1. **Storage 409 "Duplicate" misread as failure.** A transient read timeout after Supabase had already accepted an upload caused the retry to resend the same request, correctly getting rejected as a duplicate — which the code then wrongly treated as "upload failed" and discarded a real, successfully-stored image. Fixed: a 409 on our own freshly-minted UUID path is now treated as proof of a prior success, not an error (`documents.persist_visual_assets`). Verified: re-ran the rebuild, 520/520 visual chunks correctly linked, zero orphaned images.
> 2. **Corpus figures never reached the vision model.** `rag.answer()` only resolved `image_url` (Storage path → signed URL) for upload-side `extra_chunks`, never for the corpus retrieval result — because that result was computed *inside* `answer()`, after `api.py` already lost its chance to touch it. Fixed: `answer()` gained an optional `retrieval_result` param so `api.py` can call `retriever.retrieve()` itself, resolve image URLs on those hits too, then hand the already-resolved result in — `rag.py` still never touches Storage. Verified live (API + real browser): a corpus figure question now routes to `meta-llama/llama-4-scout-17b-16e-instruct` and the frontend renders the actual crop via `/documents/asset-url` (which now accepts a `corpus/` prefix for any authenticated caller, not just a path's owner — the corpus has no owner to check, being logged in already gates all corpus access).
>
> **Consequence worth knowing:** the vision model now fires much more often than before — any retrieved figure/formula (corpus OR upload) in the top-12 triggers it, even for an otherwise-plain-text question, and the corpus alone now has 520 visual chunks it can surface. Real cost/rate-limit implication on the Groq free tier if usage grows; not tuned down as of this writing.

> **Phase B result:** at query time, a retrieved figure/formula now switches that request to the vision model and attaches the image. Verified live: a figure question routed to `meta-llama/llama-4-scout-17b-16e-instruct` and the answer described details only visible IN the image ("Feed Forward" above attention, "Softmax/Linear" output); a formula question transcribed to LaTeX (`$\text{Attention}(Q,K,V)=\text{softmax}...$`); the citation carried `image_path` and the frontend rendered the actual crop (612×898 PNG loaded from a signed URL). Text-only requests still use the text model. `GET /documents/asset-url` signs a user's own path and 404s cross-user paths. Reload-from-history works: persisted `image_path` → fresh signed URL → image loads (confirmed via network trace). New multimodal `build_prompt` test in `test_rag.py` §3d; all 6 suites green.

> **Phase A result:** uploads now run through the layout model. A figure-heavy paper (Transformer, 15pp) produces 31 text + 6 figure + 2 formula chunks (tables kept inline in text — see timing optimization below); the 8 crops land in the private `document-assets` Storage bucket (namespaced `user_id/document_id/asset_id.png`); an architecture-diagram question retrieves the **figure chunk at rank #1** (matched via its caption embedding) and cites it; delete cleans both DB rows and Storage objects (0/0). All 6 test suites green, incl. new `test_visual_ingest.py`.
>
> **Timing optimization APPLIED (2026-07-10):** dropped the separate pdfplumber table pass for uploads; tables stay inline in the layout model's markdown (verified: BLEU 27.3/28.4 survive in text chunks). End-to-end upload of the figure-heavy 15pp paper went **18.4s → 12.6s**. Remaining cost is layout parse ~6.3s (the feature itself) + crops 1.3s + embed 1s + Storage uploads ~4s. `process_pdf_v2` no longer takes `include_tables`; the v1 fallback path still runs pdfplumber if the layout model ever fails on a PDF.

## Goal

Extend the upload pipeline so an uploaded PDF's **figures** and **formulas** become first-class, retrievable, citable content:

- Ingest with `pymupdf4llm`'s layout model: prose→markdown, plus crop every figure and formula region to a PNG.
- **Figures/formulas are embedded by their CAPTION + surrounding prefix/postfix text — NOT by a vision-LLM description.** This is the decision that keeps ingestion fast: no LLM calls at ingestion time.
- Store the crop in Supabase Storage; store its path in the chunk's metadata.
- At query time, if a figure/formula chunk is retrieved: switch that one request to a vision model (`meta-llama/llama-4-scout-17b-16e-instruct`), attach the image, and the model reasons over the actual picture (and can transcribe a formula to LaTeX then).
- The response citation for a figure/formula shows the image in the UI.

### Locked decisions (from the requirements discussion)

| Question | Decision |
|---|---|
| Formula → text/LaTeX | **Treat like figures.** Crop at ingestion; transcribe to LaTeX at *query* time via the vision model (no LaTeX generated at ingestion). |
| Where crops live | **Supabase Storage** (private bucket) — survives cloud redeploys, unlike local disk. |
| Vision at query time | **Switch model per-request** to `meta-llama/llama-4-scout-17b-16e-instruct`; default text model (`llama-3.3-70b-versatile`) stays for text-only requests. |
| Corpus vs uploads | ~~Uploads only, revisit corpus later~~ **SUPERSEDED 2026-07-11: full parity.** The corpus was rebuilt with the same pipeline (see the status note at the top) — this was a deliberate scope change, not scope creep: the user explicitly chose "full parity" when asked, understanding it meant new shared-Storage infrastructure, not a quick add-on. |

## Verified technical facts (don't re-derive these when implementing)

- `parse_document(doc, force_text=True, use_ocr=OCRMode.NEVER)` from `pymupdf4llm.helpers.document_layout` — **`use_ocr=NEVER` is mandatory**, else it demands a system Tesseract install and crashes. One pass ≈ **4.2s** for a 15-page paper.
- Box classes returned: `text, list-item, section-header, page-footer, caption, picture, formula, table, page-header, title, footnote`. Each box has `.x0/.y0/.x1/.y1`, `.boxclass`, `.textlines`, `.image`, `.table`.
- Caption text for a box: `doc[page_index].get_textbox(fitz.Rect(b.x0, b.y0, b.x1, b.y1))` → clean string (verified: `"Figure 1: The Transformer - model architecture."`).
- Crop a region: `doc[page_index].get_pixmap(clip=rect, dpi=200).save(path)` → sharp PNG (verified on the Transformer architecture diagram).
- `ParsedDocument.to_markdown(...)` exists; per-page markdown is available. `page.words` is NOT reliably populated — use `get_textbox` on bboxes instead.
- Groq multimodal = OpenAI-compatible: message `content` is a list of `{"type":"text",...}` and `{"type":"image_url","image_url":{"url": <https url or data: URI>}}`. A Supabase **signed URL** (https, public-until-expiry) is fetchable by Groq.
- Vision model confirmed present on the account: `meta-llama/llama-4-scout-17b-16e-instruct`.

## The consistency contract (invariants every change — now and future — must preserve)

These are why the system stays coherent as features are added. New code MUST keep all of these true:

1. **Chunk dict shape** stays `{'text', 'embedding', 'metadata'}` out of the ingestion pipeline.
2. **Hit dict shape** stays `{'score', 'text', 'metadata'}` everywhere retrieval/generation touches it (`FaissStore.search`, `documents.cosine_search`, `rag` all speak this).
3. **`content_type`** is the modality tag. It grows from `{text, table}` to `{text, table, figure, formula}` — a strict superset, so anything that already ignores unknown types keeps working.
4. **Metadata always carries the 6 core fields** (`source_file, source_type, content_type, chunk_index, page_start, page_end`) plus the paper tags (`paper_id, title`). Visual chunks ADD optional `image_path` (+ `asset_id`); they never remove or rename a core field.
5. **`rag.py` does no I/O except the Groq call.** It reads whatever is already in the hit dict. Image URLs are resolved by `api.py` and injected into the hit's metadata BEFORE `answer()` sees it — `rag.py` never talks to Storage. Its pure functions stay pure and assertion-tested.
6. **`documents.cosine_search` is content-type-agnostic** — it already ranks every one of a user's chunks by score. Figure/formula chunks flow through it with zero changes.
7. **Backend is the single enforcement point for REQUESTS.** Storage access, signed-URL minting, and ownership checks all happen in `api.py`, scoped by the JWT `user_id` (with a `corpus/` prefix carved out as the one owner-less, universally-readable exception — see rule 8). The frontend never touches Storage directly. The ONE exception is `build_index.py`, an offline admin script that talks to Storage directly with the service-role key — same trust level as `api.py`, but it runs by hand, not per-request, so it's not a second request-serving path.
8. **Per-owner isolation + cascade cleanup, generalized.** A visual chunk's image is namespaced by prefix — `user_id/document_id/` for an upload (private, ownership-checked), `corpus/paper_id/` for the shared corpus (public-to-any-authenticated-caller, no owner to check). Deleting an upload removes both its DB rows (Postgres cascade) AND its Storage objects (`documents.clean_storage_prefix`); the corpus rebuild wipes each paper's prefix before re-ingesting it (idempotent re-runs never accumulate orphans) via the SAME function.

If a future feature (e.g. audio) is added, it slots in by obeying 1–8: new `content_type`, optional metadata, resolve-URL-in-api, flow through the same search + generation path.

---

## Data & storage model

**Supabase Storage:** one private bucket `document-assets`. Objects keyed `"{user_id}/{document_id}/{asset_id}.png"`. Private → backend (service-role key) reads/writes/mints signed URLs; browser never reads it directly.

**No new table.** A figure/formula is one `document_chunks` row like any other:
- `content` = caption + prefix/postfix context (the embedded, searchable text).
- `embedding` = embedding of that text (same `bge-small`, unit-normalized — same contract).
- `metadata` (jsonb) = the usual fields, `content_type` ∈ `{figure, formula}`, plus `image_path` = the Storage object key and `asset_id`.

`documents.chunk_count` already exists; visual chunks count toward it. `delete_document` gains a Storage-prefix cleanup.

**The embedding text (the "caption + prefix + postfix" rule):**
- **Figure:** `caption` (from the nearest `caption` box below the picture) + up to ~40 words of body text immediately ABOVE the figure bbox (prefix) + up to ~40 words immediately BELOW (postfix), all via `get_textbox` on regions/adjacent text boxes on that page.
- **Formula:** formulas usually have no caption → use the surrounding sentence(s): the text box immediately before (prefix) and after (postfix) the formula bbox. Same mechanism.
- Rationale: this is literally "the caption plus a prefix and postfix of the figure," and it means a natural-language query ("what does the architecture diagram show", "how is attention scaled") matches the human-written description around the visual, which embeds far better than the visual's raw pixels or garbled glyph text.

---

## Phase A — ingestion, storage, retrieval-as-text (one session; independently shippable)

After Phase A the system is fully consistent: figures/formulas are ingested, stored, and **retrievable by caption**. If one is retrieved, the current text model sees the caption+context text (no image yet) and can already answer from it. Nothing is half-built.

**A0 — Supabase Storage setup (~10 min).** Create private bucket `document-assets` (via Supabase MCP `execute_sql` inserting into `storage.buckets`, or the dashboard). Backend uses the service-role key, so no per-object RLS policy is required for server access; keep the bucket private so nothing is world-readable.

**A1 — `visual_ingest.py` (new module, the core work).** One function `extract_assets(pdf_path, doc_name) -> list[asset]` that:
- opens the PDF, runs `parse_document(..., use_ocr=OCRMode.NEVER)` ONCE.
- for each `picture`/`formula` box: crop to PNG bytes (`get_pixmap(clip=rect, dpi=200)`), build the caption+prefix+postfix text, return `{content_type, page, image_bytes, text}`.
- returns crops as **bytes**, not files — the pipeline stays I/O-free; `api.py` owns the Storage upload (contract #5/#7).
- Also exposes `prose_markdown_by_page(parsed) -> [(page_no, markdown)]` with table blocks and display-formula blocks stripped (tables stay on the existing pdfplumber path; formulas become asset chunks) — reuse the markdown-table-block parser already prototyped.

**A2 — extend `IngestionPipeline` (in `ingest.py`).** Add `process_pdf_v2(pdf_path, source_type, extra_metadata)` that:
- builds **text chunks** from `visual_ingest.prose_markdown_by_page(...)` fed through the EXISTING `chunk_pages` (keeps page provenance + the same 250/50 windowing) → `content_type='text'`.
- keeps **table chunks** via the existing `build_table_chunks` (pdfplumber) unchanged → `content_type='table'` (uploads stay consistent with corpus table behavior).
- appends **figure/formula chunks**: `text` = caption+context, `content_type` ∈ {figure,formula}, and a transient `image_bytes` key.
- embeds ALL chunk texts in ONE batched `model.encode(...)` call (figure/formula caption texts included) — same normalization contract, still fast.
- returns the usual chunk list; figure/formula chunks additionally carry `image_bytes`.
- `process_pdf` (v1) stays for the corpus/back-compat; `test_ingest.py` unaffected.

**A3 — `documents.ingest_upload` switches to `process_pdf_v2`.** Same signature/return contract.

**A4 — `api.py POST /documents` persists assets.** For each chunk with `image_bytes`: mint `asset_id`, upload bytes to `document-assets` at `{user_id}/{document_id}/{asset_id}.png` (concurrently via a small thread pool to keep latency down), set `metadata['image_path']`/`['asset_id']`, drop `image_bytes` before the DB insert. Everything else (row shape, chunk_count) as today.

**A5 — `api.py DELETE /documents/{id}` cleans Storage.** After the DB cascade, list + remove all `document-assets` objects under the `{user_id}/{document_id}/` prefix.

**A6 — verify Phase A.** Upload a figure-heavy paper (e.g. `corpus/pdfs/1706.03762.pdf` copied in as an "upload"): assert figure/formula chunks exist with `image_path`, PNGs are in Storage, a figure question retrieves the caption chunk, delete removes both rows and Storage objects. Keep upload time measured (**target < ~15s**; the layout parse ~4.2s is the dominant add). All existing suites (`test_ingest/index/retrieval/rag/documents`) still green.

**Time budget (why it stays fast):** current upload ~5–8s + layout parse ~4.2s + crop/context ~0.5s + concurrent Storage uploads ~1s ≈ **11–14s**. No vision LLM at ingestion is the whole reason this holds.

---

## Phase B — multimodal generation + UI images (same session if time, else second)

After Phase B, a retrieved figure/formula actually sends the image to the vision model and the citation renders the picture.

**B1 — `GenerationConfig` gains `vision_model = "meta-llama/llama-4-scout-17b-16e-instruct"`.**

**B2 — `api.py` resolves image URLs before generation (contract #5).** When it fetches the user's document chunks for `extra_chunks`, for any figure/formula hit it mints a short-lived Supabase **signed URL** from `image_path` and injects it as `metadata['image_url']`. `rag.py` stays Storage-blind.

**B3 — `rag.build_prompt` goes multimodal, additively.** If any `used_chunk` has `metadata['image_url']`, the final user message `content` becomes a list: the text block (context + question) followed by one `{"type":"image_url",...}` block per image chunk (cap at ~2–3 images/request to bound tokens + rate). No image → identical string content as today (back-compat, existing `test_rag.py` untouched). Add a small pure-function test for the multimodal branch.

**B4 — `rag.answer` picks the model.** If any used chunk is an image asset → `config.vision_model`, else `config.model`. Pass through to `call_llm`. Real `usage.*` still returned → token quota unchanged (note: image tokens count, consistent with "you pay for what you trigger").

**B5 — citations carry the image.** `resolve_citations` already returns `content_type`; add `image_path` (persisted) to figure/formula sources. `/chat` response sources include it.

**B6 — `GET /documents/asset-url` (auth'd).** Given an `image_path`, verify it starts with the caller's `user_id/`, return a fresh signed URL. Needed because persisted message history holds `image_path` (durable), not an expiring URL — the frontend fetches a fresh URL on render. Keeps isolation in the backend.

**B7 — frontend renders figure citations.** In `frontend/` (`web/` at the time this was built — see `docs/planning/project-restructure.md`): `Source` type gains `content_type` + `image_path`. In the chat message, a figure/formula source badge additionally shows the image (fetch a signed URL via `/documents/asset-url`, render a thumbnail; click to enlarge). Citation pills + scroll-to-source behavior unchanged. Empty/text sources render exactly as now.

**B8 — verify Phase B.** Ask a question that hits a figure: confirm the request used the vision model (log/usage), the answer references the picture, and the citation shows the image; ask a formula question, confirm LaTeX-style transcription; reload history and confirm images still render (fresh signed URL path). Text-only questions still use the text model and look identical to today.

---

## Risks & mitigations

- **Ingestion creep** → one parse pass, concurrent uploads, no ingest-time LLM, cap crops; measure against the <15s target.
- **Vision model rate limits / cost (Groq free tier)** → only switch when an image chunk is actually retrieved; cap images per request (~2–3); the daily token quota already backstops abuse.
- **Signed-URL expiry in stored history** → persist `image_path`, mint URLs on demand via `/documents/asset-url`.
- **Caption mis-association** → nearest-`caption`-below heuristic + prefix/postfix body text as fallback; imperfect matches degrade to "searchable by nearby text," not failure.
- **Markdown table double-count** → strip table blocks from the prose markdown; tables stay on the proven pdfplumber path.
- **`pymupdf4llm` OCR default** → always `use_ocr=OCRMode.NEVER`; add `pymupdf4llm` to `requirements.txt`.
- **A retrieved figure with a useless caption** → still no worse than today (it just won't rank); Phase B's image attach is what recovers value there.

## Timing decision (DECIDED + applied 2026-07-10)

Chose to **drop the pdfplumber table pass for uploads** — tables stay inline in the layout model's markdown text chunks. Saved ~4.7s of ingestion time (18.4s → 12.6s end-to-end on the figure-heavy 15pp paper). Rationale: upload retrieval is flat (not per-modality), so a distinct `content_type='table'` gave uploads no functional benefit; the table's numbers stay next to their caption in the text chunk (good for retrieval); and today's broader testing showed pymupdf4llm's markdown tables are often *better* than pdfplumber's (which missed all of the PLF paper's tables). The v1 fallback path (used only if the layout model errors on a PDF) still runs pdfplumber, so nothing is lost there.

## Out of scope (stays future work)

Corpus-side figures/formulas (FAISS is untouched); ingest-time vision descriptions (deliberately avoided for speed); table-quality overhaul (separate, evidence-backed backlog item); async job queue + progress UI (only needed if ingestion ever crosses ~20–30s, which this plan avoids).
