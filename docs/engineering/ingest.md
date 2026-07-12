# Ingestion Pipeline — ResearchOS

Status: **Days 1–2 complete.** Any PDF in → a list of `(chunk text, embedding, metadata)` out, with tables rendered into sentences and folded into their source page before chunking.

This document covers what the pipeline does, the design decisions behind it, the tradeoffs each decision makes, and concrete interview defences for each.

---

## 1. What the pipeline produces

`IngestionPipeline.process_pdf(pdf_path)` returns a list of dicts:

```python
{
  "text": "<~250 words of page text (+ any table sentences)>",
  "embedding": <384-dim float vector>,
  "metadata": {
    "source_file": "sample.pdf",
    "source_type": "corpus",     # corpus | upload | chat
    "chunk_index": 18,
    "page_start": 8,
    "page_end": 8,
  },
}
```

This is the single shape everything downstream consumes: the FAISS index (Day 3), RAG retrieval (Days 4–5), unified chat memory (Days 6–7), and plagiarism comparison (Days 9–10) all operate on these chunk dicts.

---

## 2. Components

### 2.1 Embedding model — `BAAI/bge-small-en-v1.5`

A pretrained sentence-transformer that maps text → a 384-dimensional vector where similar meaning lands close together. Runs locally, no API cost, no network latency.

**Why BGE-small over `all-MiniLM-L6-v2`:** RAG is an *asymmetric* retrieval task — a short query ("what BLEU did the Transformer get?") looks nothing like the document chunk that answers it. BGE-small was fine-tuned on query–document pairs for exactly this mismatch; MiniLM was tuned for symmetric sentence-to-sentence similarity. Both output 384 dims, so the choice is a one-line swap with no downstream change.

**Tradeoff:** local embedding means we own the compute (model load + encode time) instead of offloading to an API. For a 30–50 paper corpus this is trivial and buys us zero cost + zero latency + full reproducibility.

### 2.2 PDF text extraction — PyMuPDF (`fitz`)

`extract_pages_from_pdf` returns a list of `(page_number, text)` tuples, 1-indexed, page by page.

**Why page-by-page, not one flat string:** keeping the page boundary lets every chunk record which page(s) it came from. That page provenance is needed for citations in RAG answers and for pointing a plagiarism hit back to "page 8 of paper X".

**Why PyMuPDF for prose:** it's a fast C++ library with good reading-order handling out of the box. (pdfplumber is used *only* for tables — see §2.4 — because that's the one thing it's structurally better at.)

**Error handling:** if the file can't be opened at all (corrupt, password-protected, missing) it raises `RuntimeError`. A file that opens fine but has no extractable text (e.g. a scanned image with no OCR layer) returns `[]` — a genuinely different, non-error case. This distinction is what a future pdfplumber-primary/PyMuPDF-fallback split would branch on.

### 2.3 Chunking — overlapping word windows with page tracking

`chunk_pages(pages, chunk_size=250, overlap=50)` flattens all pages into one word stream where **every word is tagged with its page number**, then slides a 250-word window with 50-word overlap. Each chunk records `page_start` / `page_end` (a range, because a 250-word window can straddle a page boundary).

**Why chunk at all:** whole-document embeddings are too coarse for retrieval; paragraph-scale chunks let similarity find the *specific* passage that answers a query.

**Why overlap:** prevents a relevant sentence from being cut in half at a chunk boundary and lost to retrieval.

**Guard:** raises `ValueError` if `overlap >= chunk_size` (otherwise the window never advances → infinite loop).

**Tradeoff:** word-count chunking is simple and predictable but not semantically aware — it can cut mid-sentence. Overlap mitigates the retrieval cost of that. A sentence-boundary-aware splitter would be tidier but adds complexity we don't need at this scale.

### 2.4 Table extraction — `table_extract.py`

Tables are the hard part of PDF ingestion. Naive text extraction turns a results table into garbled, non-linear text that embeds meaninglessly, so queries like "which model had the best BLEU" never match. `table_extract.py` detects real tables, reconstructs them, and renders each row as a **natural-language sentence** (embedding models are trained on prose, not grids):

```
["Mean bid–ask spread [$]", "0.0117", "0.0118"]
  ->  "In this row: row_name is Mean bid–ask spread [$], MSFT is 0.0117, INTC is 0.0118."
```

The full sub-pipeline, in order:

1. **Two detection methods.**
   - *Caption-guided:* find where the paper literally prints "Table N", crop the region below it, extract just that crop. Because we only look where a table is declared, we sidestep prose and bibliography, and can recover borderless tables.
   - *Page-level ruled:* for tables with no findable caption, scan the whole page with line-based detection.

   **Crop search around the caption** (`_caption_crop_boxes`) avoids assuming a fixed layout — two independent axes, tried in priority order:
   - *Vertical — below the caption first, then above.* Academic **table** captions are conventionally placed above their table (so the table is below the caption), but that's a convention, not a guarantee. Trying below-then-above handles a caption placed on either side without hardcoding one direction.
   - *Horizontal — full width first, then the caption's own column.* Full width is correct for single-column papers and goes first so a single-column table is never sliced in half; the column crop (left half if the caption's x is left of the page midline, else right half) is a fallback that rescues two-column journals, where a table sits beside body prose in the other column at the same height (a full-width crop there mixes both and gets rejected).

   The first candidate that yields a valid table wins, so the common case (table below caption, full width) is tried first and the rarer layouts are only reached when it fails. The above-caption path is verified positively (a synthetic caption placed below a known table is still recovered), not just for non-regression.

2. **Separator priority, not blind mixing** (`STRATEGY_PRIORITY`). For each region we try strategies in order and take the first that yields a valid table:
   1. `lines / lines` — fully ruled grid
   2. `lines / text` — vertical rules for columns, text alignment for rows (booktabs with column rules; also stops prose being chopped into columns)
   3. `text / text` — borderless: infer everything from text alignment
   Ruling lines are ground truth when present; text alignment is an inference we only trust as a fallback.

3. **Content-aware filter** (`looks_like_real_table`) rejects figures, prose, and bibliographies that get mis-detected as tables. Four signals: shape sanity (2–20 columns, ≥2 substantially-filled rows), numeric density ≥ 0.30 (data is numeric, prose ~0.15), longest cell ≤ 80 chars (a 179-char cell means prose leaked in), and wordy-fraction ≤ 0.15 (chopped-up prose words like "abulatedmeasurements").

4. **Header repair.** `merge_multiline_header` and `merge_sparse_header` rejoin headers split across two rows (e.g. `Model | EN-DE | EN-FR`, or Transformer Table 3's `N | d_model | … | train steps | PPL`). `strip_caption_rows` drops leading caption-prose rows by anchoring on the first genuine data row and treating the row above it as the header. `blank_caption_header` is the last resort: when a table has no real header row and a wrapped caption fragment ends up as the header (its longest letter-run exceeds 18 chars = prose, not a label), it's blanked so `row_to_sentence` falls back to generic `row_name`/`more info` labels instead of embedding caption garbage as column names.

5. **Subscript folding** (`fold_subscripts`). Subscripts render as a smaller font on a second line inside a cell (`"d d\nmodel ff"`). When the two lines pair token-for-token and the lower tokens are short, they're joined with `_`: `d_model d_ff`, `d_v P_drop ϵ_ls`.

6. **De-duplication** by content signature, so a table found by both methods isn't emitted twice.

### 2.5 Integration into ingestion

`process_pdf(..., include_tables=True)`:

1. `extract_pages_from_pdf` → page text
2. `append_table_sentences` → each page's table sentences are rendered and appended to *that page's* text
3. `chunk_pages` → the combined text chunks normally
4. embed

So table content flows through the **same** chunking and embedding as prose and stays attributed to the correct page — it's a second *use* of the one pipeline, not a parallel path.

**Best-effort:** if pdfplumber fails on a file, table extraction is skipped with a log line and ingestion proceeds on text alone. Tables are an enhancement, not a hard dependency.

**Tradeoff — merged into page text vs. self-contained chunks:** table sentences are appended to the page, so a long table can span a chunk boundary or share a chunk with trailing prose. That's fine for retrieval. If we later want a whole results table to always retrieve as one unit, we'd emit each table as its own chunk tagged `content_type: "table"` — a small, clean change.

### 2.6 CLI

Run from `backend/`:

```bash
# Full pipeline (loads model, embeds): quick smoke test
python engine/ingest.py test_pdfs/sample.pdf

# Dump exactly what gets fed to chunking/embedding, to a file (no model load)
python engine/ingest.py dump test_pdfs/sample.pdf dump_output.txt
```

`dump` uses `IngestionPipeline.__new__` to skip loading the embedding model, since viewing extracted text needs no embeddings — so it's instant.

---

## 3. Verification (current results)

Run across four real papers:

| PDF | Reality | Result |
|---|---|---|
| LatencyAndLiquidity… | one ruled results table (p6) | 1 table ✓ |
| sample.pdf (Transformers) | 3 borderless tables (2, 3, 4) | 3 tables, clean headers + subscripts ✓ |
| CoinTossX | two-column journal: 1 numeric table, 1 image table, 2 text tables | 1 table (the numeric one, via column-aware crop); the rest correctly skipped — see §5 limits |
| Low_Latency_Orderbook | 2-page abstract, no tables | 0 — correct, not a bug |

`test_ingest.py` asserts chunk shape, 384-dim embeddings, metadata fields, and contiguous `chunk_index`.

---

## 4. Tradeoffs summary

| Decision | We gain | We give up |
|---|---|---|
| Local BGE-small embeddings | zero cost, zero latency, reproducible | we own the compute (trivial at this scale) |
| BGE-small over MiniLM | retrieval-optimized for query↔document | slightly less general-purpose community tooling |
| PyMuPDF for prose, pdfplumber for tables | each library used for its strength | two libraries / two PDF opens |
| Word-count chunking + overlap | simple, predictable, boundary-safe | not semantically aware (can cut mid-sentence) |
| Table rows → sentences | tables become embeddable & retrievable | template phrasing is a bit robotic |
| Lines-priority, text-fallback detection | ruled tables read exactly; borderless still work | text fallback can mis-split ultra-dense tables |
| Full-width-first, then column-crop fallback | single-column tables never sliced; two-column tables recovered | adds a second extraction attempt per caption |
| Content filter tuned to reject prose/figures | no garbage in the index | text-heavy tables in space-stripped PDFs get rejected rather than half-extracted |
| Tables merged into page text | one unified chunk/embed path | a table can span a chunk boundary |
| Table extraction best-effort | one bad PDF never breaks a corpus load | a silently-skipped table if pdfplumber chokes |

---

## 5. Concrete interview defences

**On the architecture**
- *"I built one pipeline, used twice.* PDF → chunk → local embedding → one FAISS index powers both RAG retrieval and plagiarism detection. Plagiarism isn't a second system — it's the same similarity search with a different query pattern, so there's no duplicated infrastructure."

**On the embedding model**
- *"I chose BGE-small over MiniLM because RAG is asymmetric retrieval* — the query and the answering passage don't look alike. BGE-small was fine-tuned on query–document pairs for exactly that; MiniLM was tuned for symmetric similarity. Both are 384-dim and local, so it's a one-line swap with no downstream change and no API cost."

**On chunking**
- *"250-word chunks with 50-word overlap.* Whole-document vectors are too coarse to retrieve a specific claim; the overlap stops a relevant sentence being cut in half at a boundary. I tag every word with its page number before windowing, so each chunk carries a page range — that's what lets a RAG answer cite a page and a plagiarism hit point back to a source location."

**On not using LangChain**
- *"I used LangChain in an earlier version, then rebuilt the core myself.* LangChain calls the same sentence-transformers and FAISS functions I'd call directly — zero accuracy or latency difference — but it hides every design decision. Rebuilding it means I can explain every step under questioning."

**On table handling (the differentiator)**
- *"Naive extraction turns a results table into garbled text that embeds as noise,* so 'which model had the best BLEU' never matches. I detect real tables and render each row as a sentence before embedding, because the model is trained on prose, not grids."
- *"PDF table extraction is layout inference, not parsing.* There's no universally correct setting: line-based detection collapses borderless tables, text-based detection hallucinates tables out of prose, and figures masquerade as tables. So I try ruled strategies first and only fall back to text alignment, and I filter false positives with content signals — numeric density, cell length, and a 'wordy-fragment' ratio that catches chopped-up prose."
- *"I don't assume a fixed table layout.* The caption is just an anchor — I search below it first (tables conventionally caption above) but fall back to searching above, so a table captioned below still gets found. Crossed with that, I try full width first and fall back to the caption's own column for two-column journals, so I never slice a single-column table in half. The common layout is tried first; the rarer ones are only reached when it fails."
- *"When it still can't extract a table cleanly it returns nothing rather than emitting garbage into the index.* Refusing bad data is a feature: a corpus of clean chunks beats a corpus polluted with mangled tables."
- *"I even handle subscripts:* pdfplumber renders `d_model` as a base line plus a smaller second line, and I fold those back together, so the Transformer's hyperparameter header reads `d_model d_ff d_k d_v P_drop`."

**On honesty about limits**
- *"Some tables genuinely can't be read from text.* In one two-column paper: one table is an *image* (needs OCR), and two are *text-heavy* schedules/specs in a PDF that strips spaces, so 'Start of trading' becomes 'Startoftrading' and my prose filter can't tell those category labels from prose. I extract the numeric table cleanly and skip the rest rather than force garbage. A paper with no tables correctly yields zero."
- *"When a two-column table has a long wrapped caption and no real header row, I detect that the header is caption prose and blank it, so the data still gets ingested with generic column labels instead of caption fragments as column names."*

---

## 6. Ingestion timing — reference numbers

Two pipeline versions exist: `process_pdf` (v1, this doc — pdfplumber tables, no figures/formulas) and `process_pdf_v2` (the pymupdf4llm layout-model pipeline: markdown prose with inline tables, plus figure/formula extraction; see `docs/upload-visual-pipeline.md`). v2 is what both user uploads and the shared corpus run on now.

**Full 28-paper corpus rebuild with `process_pdf_v2` (2026-07-11, this machine, GPU embedding + concurrent Storage uploads for figure/formula crops):**

| | Value |
|---|---|
| Papers processed | 28/28 (0 failed, 0 skipped) |
| **Average per paper** | **10.7s** |
| Min | 1.8s (a short paper, 0 figures/formulas) |
| Max | 45.0s (a 60-figure paper — CLIP, 233 chunks) |
| Total wall time | 298.5s (~5 min) for all 28 |
| Chunks produced | 1,878 (1,358 text, 331 figures, 189 formulas — 0 table; tables are inline in text, see below) |

The average scales mostly with how many figures/formulas a paper has (each is a Storage upload) and its page count (the layout-model parse); a typical 10–15 page paper with a handful of figures lands close to the 10.7s average. A figure-heavy paper (dense visual content, 25+ crops) is the realistic worst case, not the average.

For comparison, `docs/upload-visual-pipeline.md`'s single-paper upload benchmarks (same pipeline, no batch overhead) measured 9.8–12.6s per paper depending on figure count — consistent with this corpus-wide average.

**Architectural note:** `process_pdf_v2` keeps tables INLINE in text chunks rather than extracting them separately (a deliberate speed optimization — see `docs/upload-visual-pipeline.md`'s timing decision, made for uploads and now inherited by the corpus since both use the same function). So `content_type='table'` no longer occurs in a v2-built index; table content (e.g. a BLEU score table) is still fully retrievable, just as part of a `'text'` chunk's markdown. `process_pdf` (v1) is unchanged and still produces real `'table'` chunks — it remains the fallback path if the layout model fails on a given PDF.
