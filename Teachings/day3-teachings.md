# Day 3 Teachings — Static Corpus + FAISS Index

**Purpose of this document:** teach you the concepts underneath the Day 3 plan, not just hand you code. Every section answers "why does this work this way," grounded in your actual codebase (`ingest.py`, `table_extract.py`) where possible. Read this *before* implementation — the goal is that you could explain every decision under questioning, which is the standard your own `PLAN.md` sets for yourself.

**How to use this doc:** it's ordered so each section unlocks the next. Sections 1–2 are load-bearing (get these wrong and the rest silently breaks). Sections 3–4 are mechanical but easy to get wrong in small ways. Section 5 is reinforcement of what you already built. Section 6 looks one step ahead.

---

## 1. Vector Similarity Fundamentals

This is the single most important section in this document. Everything else — FAISS, cosine similarity as your plagiarism score, RAG retrieval — sits on top of this.

### 1.1 What is a vector, here?

Your embedding model (`BAAI/bge-small-en-v1.5`, wired up in `ingest.py:18`) takes a chunk of text and returns a list of 384 numbers — a point in 384-dimensional space. Two chunks with similar *meaning* land at points that are close together in that space. That's the entire premise of semantic search: **distance in vector space ≈ difference in meaning.**

"Close together" needs a precise definition, though — and there are three common ones, and they are **not interchangeable**.

### 1.2 Three ways to measure "closeness"

Given two vectors `a` and `b` (each a list of 384 numbers):

**Euclidean / L2 distance** — literal straight-line distance, like Pythagoras in 384 dimensions:
```
L2(a, b) = sqrt( sum( (a_i - b_i)^2 for i in range(384) ) )
```
Smaller = closer. This is sensitive to *magnitude* — if `b` is just `a` scaled up by 10x (same direction, same "meaning," different length), L2 distance says they're far apart even though they point the same way.

**Dot product / inner product** — multiply corresponding components and sum:
```
dot(a, b) = sum( a_i * b_i for i in range(384) )
```
Larger = more similar (unlike L2, higher is better here). But dot product is *also* sensitive to magnitude — a longer vector `a` will produce a bigger dot product with everything, regardless of direction, simply because it's "louder." Two vectors pointing in identical directions but with different lengths give different dot products depending on which one is longer.

**Cosine similarity** — the angle between the two vectors, ignoring their length entirely:
```
cosine(a, b) = dot(a, b) / (||a|| * ||b||)
```
where `||a||` is the length (magnitude) of `a` — its L2 norm, `sqrt(sum(a_i^2))`. Cosine similarity ranges from -1 (opposite direction) to 1 (identical direction), with 0 meaning perpendicular/unrelated. **This is the metric your `PLAN.md` specifies** (`Core Concepts`, cosine similarity = 0 unrelated, 1 identical meaning) — and it's the right choice for text embeddings because *magnitude of an embedding vector doesn't reliably mean anything semantically*; a long chunk of text and a short chunk of text about the exact same topic should score as similar, not different, just because one produced a "longer" vector.

### 1.3 The trick: cosine similarity IS dot product, if vectors are unit-length

Look again at the cosine formula:
```
cosine(a, b) = dot(a, b) / (||a|| * ||b||)
```

If both `a` and `b` already have length 1 (i.e., `||a|| = 1` and `||b|| = 1`), the denominator is `1 * 1 = 1`, and the formula collapses to:
```
cosine(a, b) = dot(a, b)
```

**This is the entire justification for D5 in the Day 3 plan** ("normalize embeddings once, at the source"). If you normalize every vector to length 1 the moment it comes out of the embedding model, then a plain dot product *is* the cosine similarity — no division needed at search time, ever. FAISS's `IndexFlatIP` (inner product) computes plain dot products; on normalized vectors, that's exact cosine similarity for free.

**Get this wrong and here's what silently breaks:** if you build the FAISS index with *unnormalized* embeddings (which is what `ingest.py` currently produces — check `model.encode(texts, convert_to_tensor=False)` at line 141, no `normalize_embeddings=True` flag), then `IndexFlatIP` returns raw dot products, not cosine similarity. Those numbers will *look* like similarity scores (they're floats, they're bigger when things are "more similar"), but they won't be bounded to `[-1, 1]`, they won't be comparable across chunks of different lengths, and your Day 11 threshold ("flag anything above 0.85 cosine similarity") will be tuned against a metric that isn't actually cosine similarity. This is a bug that produces plausible-looking wrong numbers — the worst kind, because nothing crashes.

### 1.4 How to normalize a vector, concretely

To normalize vector `a` to unit length, divide every component by its length:
```
a_normalized = a / ||a||   =   a / sqrt(sum(a_i^2 for a_i in a))
```
`sentence-transformers` does this for you — `model.encode(texts, normalize_embeddings=True)` is the one-line fix. Internally, the library computes each vector's L2 norm and divides.

**How to verify it worked, without trusting the flag blindly:** for any output vector `v`, compute `sqrt(sum(x**2 for x in v))` — it should equal `1.0` (up to floating point error, so check it's within something like `1e-5` of `1.0`). This is a cheap, mechanical sanity check worth putting directly into your `test_index.py` — not just "trust the library," but "prove the invariant holds."

### 1.5 Why asymmetric retrieval matters (BGE-small vs. MiniLM)

Your own `docs/ingest.md` (§2.1) already states the reason BGE-small was chosen over MiniLM: RAG is an **asymmetric** retrieval task. Worth actually understanding *what that means*, since it's a genuinely subtle ML concept, not just a name-drop:

- **Symmetric similarity**: comparing two things of the *same kind* — two sentences, two paragraphs of similar structure and length. "Is this sentence a paraphrase of that sentence?" MiniLM was fine-tuned for this.
- **Asymmetric similarity**: comparing two things of *different kinds* that happen to be related — a short question ("what BLEU score did the Transformer get?") vs. a long, jargon-dense paragraph that *answers* it but doesn't share much surface vocabulary or structure with the question. BGE-small was fine-tuned specifically on (query, document) pairs so that a short query embeds *close to* the long passage that answers it, even though a naive/general embedding model would see them as structurally dissimilar (different length, different phrasing, one's a question and one's a statement).

Both models output 384-dim vectors, so swapping between them is a one-line change — but the fine-tuning objective underneath is what actually determines whether your retrieval works well. This is why the plan calls it a "deliberate call, not unfamiliarity" — you're choosing based on the *task shape* (query→document, not document→document).

---

## 2. FAISS Itself

### 2.1 What FAISS actually is

FAISS (Facebook AI Similarity Search) is **not a database**. It doesn't store your text, your paper titles, or any metadata. It is purely a data structure that holds a bunch of vectors and answers one question fast: *"give me the k vectors closest to this query vector."*

That's it. Everything else — mapping a returned vector back to "this is chunk 47 of paper X, page 8" — is something *you* build around it (this is exactly D7, the "parallel sidecar," covered in §3 below).

### 2.2 `IndexFlatIP` vs `IndexFlatL2`

FAISS's simplest index type is "Flat" — meaning **no approximation, no training step, brute-force comparison against every stored vector**. There are two flat variants that matter here:

- **`IndexFlatL2`** — ranks results by Euclidean distance (§1.2). Lower = better/closer.
- **`IndexFlatIP`** — ranks results by inner product / dot product (§1.2). Higher = better/closer.

Given §1.3, `IndexFlatIP` on **normalized** vectors gives you exact cosine similarity, ranked highest-first. This is why D6 in the plan specifies `IndexFlatIP`, not `IndexFlatL2` — it's the index type whose native ranking matches the metric (cosine) your whole project is built around.

**"Flat" means no training.** Some other FAISS index types (see §2.3) require calling `index.train(vectors)` before you can add anything, because they build internal approximation structures (like clusters) from a sample of your data first. Flat indexes skip this entirely — you just `add()` vectors and they're immediately searchable. This matters practically: it means `build_index.py` can be a simple "load pipeline output → add to index → save" script with no separate training phase.

### 2.3 Why Flat (exact) instead of IVF/HNSW (approximate) — and when that would change

FAISS also offers approximate nearest-neighbor indexes — **IVF** (Inverted File Index, clusters the vector space and only searches the nearest clusters) and **HNSW** (Hierarchical Navigable Small World, a graph-based structure). Both trade *some* recall (they might miss the true nearest neighbor occasionally) for *speed* — searching becomes sub-linear instead of comparing against every single vector.

That trade only pays off when brute-force comparison actually becomes a bottleneck — which happens at **hundreds of thousands to millions of vectors**. Do the arithmetic for your corpus: 30–50 papers, each maybe 30–80 chunks (a typical paper is a few thousand words per page × 10-ish pages, chunked at 250 words with 50 overlap), gives you roughly **1,000–4,000 vectors total**. At 384 dimensions × 4 bytes (float32) each, that's on the order of a few megabytes, and a brute-force scan over a few thousand vectors is comfortably sub-millisecond-to-low-millisecond on any modern CPU. There is no speed problem to solve here.

This is the exact same reasoning your `PLAN.md` already uses to reject MinHash/LSH for plagiarism detection ("that's for corpus sizes in the millions; a 30-50 paper corpus doesn't need it"). Same logic, same shape of argument, applied to the index type instead of the similarity algorithm: **don't introduce approximation to solve a scale problem you don't have.** If this project later grew to ingest tens of thousands of papers, revisiting this decision (probably toward IVF) would be the right call — but that's a future decision, made when the data justifies it, not preemptively.

### 2.4 The actual API surface (small, worth reading directly)

You will realistically only touch four FAISS functions for Day 3:

```python
import faiss

index = faiss.IndexFlatIP(384)      # create: dim must match your embedding size
index.add(vectors)                   # vectors: numpy array, shape (n, 384)
scores, indices = index.search(query_vectors, k)  # returns top-k for each query
faiss.write_index(index, "corpus.index")   # persist to disk
index2 = faiss.read_index("corpus.index")  # reload later
```

A few mechanical details worth internalizing (these are the kind of thing that cause a confusing hour of debugging if unknown in advance):

- **`add()` takes a 2D numpy array**, `shape (n, dim)`, dtype `float32`. If your embeddings come back as Python lists or float64, you'll need `np.array(..., dtype='float32')` before adding — FAISS is a C++ library under a thin Python wrapper and is picky about dtype.
- **`search()` also takes a 2D array**, even for a single query — shape `(1, dim)`, not `(dim,)`. It returns two arrays: `scores` (the similarity/distance values) and `indices` (the *positions* in the index of the matching vectors) — both shaped `(num_queries, k)`.
- **The `indices` returned by `search()` are positions, 0 to `ntotal - 1`, in the order vectors were `add()`-ed.** FAISS gives you back "vector #47 matched," not "chunk from BERT.pdf, page 8 matched." Turning position 47 into something meaningful is exactly the sidecar problem in §3.

### 2.5 Why FAISS only stores vectors (motivating the sidecar)

This is worth sitting with for a moment, because it explains *why* D7 in the plan exists at all, rather than it looking like arbitrary extra complexity.

FAISS is deliberately minimal — it's a vector math library, optimized ruthlessly for "store vectors, find nearest ones, fast." It has no concept of "this vector came from this PDF" or "here's the original text this vector represents." That's a feature, not a limitation: it means FAISS stays fast and simple, and *you* control how metadata is attached, in whatever shape your application actually needs.

FAISS does offer `IndexIDMap` / `IndexIDMap2` — wrappers that let you assign your *own* integer IDs to vectors (instead of relying on insertion-order position) and support removal by ID. You don't need this for Day 3 because your corpus is **append-only** (nothing gets deleted — chat memory in Days 6–7 and uploads in Days 9–10 only ever add vectors, never remove them), so plain position-based alignment is sufficient. Worth knowing `IndexIDMap2` exists as the upgrade path *if* deletion ever becomes a requirement (e.g., "remove a paper from the corpus") — but building it now would be solving a problem you don't have yet.

---

## 3. Persistence & Data Modeling

### 3.1 The parallel-sidecar pattern

Since FAISS only stores vectors and returns positions (§2.5), you need two ordinary Python lists that live *alongside* the index, indexed by that same position:

```
index (FAISS)     texts[i]                         metadata[i]
  position 0   →   "BERT (Bidirectional Encoder..." → {source_file: "1810.04805.pdf", paper_id: ..., ...}
  position 1   →   "...representations from Trans..." → {...}
  ...
```

When `index.search(query, k=5)` returns `indices = [47, 12, 203, ...]`, you look up `texts[47]`, `metadata[47]` to get back the actual chunk text and its provenance. This is the entire mechanism — no magic, just "keep two lists in the same order you added vectors to the index, and index into them with the position FAISS gives you back."

**The invariant to protect:** `index.ntotal == len(texts) == len(metadata)`, always. If these three ever drift out of sync (e.g., you add vectors to FAISS but the corresponding metadata write fails, or crashes partway), every subsequent search returns wrong provenance — plausible-looking chunk text paired with the *wrong* paper's metadata. This is exactly the kind of silent, non-crashing bug worth writing an explicit assertion for (this is why `test_index.py`'s first check in the plan is exactly this integrity check).

### 3.2 Why JSON for the sidecar, and the numpy gotcha

Plain JSON (`texts` as a list of strings, `metadata` as a list of dicts) is enough here — no database needed, since lookups are purely positional and the whole sidecar comfortably fits in memory for a few thousand chunks.

**The gotcha you will hit immediately:** if any metadata dict contains a numpy type (e.g., a numpy int64 instead of a plain Python int, which can happen if a value was derived from an array operation), `json.dump()` raises `TypeError: Object of type int64 is not JSON serializable`. Python's `json` module only knows about native Python types (`int`, `float`, `str`, `list`, `dict`, `bool`, `None`) — it doesn't know how to serialize numpy's own numeric types even though they *look* like ints and floats. The fix is to make sure metadata values are cast to plain Python types before serialization (e.g., `int(chunk_index)` rather than whatever numpy type arithmetic might have produced). Worth checking for explicitly rather than discovering it via a crash mid-build.

### 3.3 Atomic saves (why "just write the file" is riskier than it looks)

If `build_index.py` crashes or is killed partway through writing `corpus.index` and `corpus_meta.json` (say, the index writes fully but the JSON write is interrupted), you're left with a corrupted, inconsistent pair — an index with `ntotal = 4000` but a metadata file with only 3500 entries, silently, until something calls `metadata[3999]` and gets an `IndexError` or, worse, doesn't and just misattributes results.

The standard defense is an **atomic write**: write to a temporary file first (e.g., `corpus_meta.json.tmp`), and only `os.rename()` it to the final name (`corpus_meta.json`) once the write is fully complete and flushed. `os.rename` on the same filesystem is atomic at the OS level — it either fully happens or doesn't happen at all, there's no half-renamed state. This is a small, mechanical technique but worth knowing *why* it's the standard pattern rather than just "write to the file directly," especially since you're about to build something (`FaissStore.save()`) that other days' work will trust blindly.

---

## 4. arXiv Mechanics

### 4.1 arXiv ID formats

You'll encounter two ID formats when curating your manifest:

- **New-style** (papers from April 2007 onward): `YYMM.NNNNN`, e.g. `1706.03762` (the "Attention Is All You Need" paper — year 17, month 06, sequence 03762). This is what you'll be using almost exclusively, since it's simple and unambiguous.
- **Old-style** (pre-2007): `category/YYMMNNN`, e.g. `cs.CL/0503050`. These carry an explicit subject category in the ID itself. You likely won't need any papers this old for a corpus about modern topics (transformers, order books, etc.), but worth recognizing the format if a manifest entry ever looks different from the rest.

### 4.2 The direct PDF URL convention

arXiv serves PDFs directly at a predictable URL pattern:
```
https://arxiv.org/pdf/<arxiv_id>.pdf
```
e.g. `https://arxiv.org/pdf/1706.03762.pdf`. No API key, no auth — this is exactly why a manifest-driven downloader (`fetch_corpus.py`) can be simple stdlib code (`urllib.request.urlretrieve` or equivalent), with no need for arXiv's more complex Atom/XML metadata API, since you're hand-curating titles and topic groups yourself rather than querying for them.

### 4.3 Politeness and rate limiting

arXiv publishes expectations for automated access (in their API documentation and `robots.txt`) — the general norm across academic/public data sources like this is: **don't hammer the server with rapid concurrent requests**. A deliberate small delay between requests (on the order of a few seconds, as noted in the Day 3 plan's `fetch_corpus.py` description) is the standard, low-effort way to be a good citizen of a free public resource that has no obligation to serve you. This isn't a hard technical constraint you'll hit an error from immediately — it's closer to an etiquette norm that avoids getting rate-limited or blocked if you (or anyone else building on the same IP) run the downloader repeatedly.

### 4.4 Resumability

Since `corpus/pdfs/` is gitignored (a fresh clone has none of these files) and downloading 30–50 papers takes real wall-clock time, `fetch_corpus.py` should check `if not os.path.exists(target_path)` before downloading each one, and skip it if already present. This means re-running the script after a partial failure (network blip, one bad ID) only fetches what's missing, rather than re-downloading everything from scratch.

---

## 5. Reinforcing What You Already Built (Days 1–2)

You already wrote thorough documentation of these in `docs/ingest.md` — this section is a prompt to re-read that doc with a "why," not "what" lens, since these two decisions are the ones most likely to come up as interview questions precisely because they're *design choices*, not defaults.

### 5.1 Why word-count chunking + overlap, and what it deliberately gives up

`chunk_pages` (`ingest.py:87`) slides a 250-word window with 50-word overlap across the flattened page text. This is a **simplicity tradeoff**, explicitly acknowledged in your own docs: it's predictable and cheap, but it isn't *semantically* aware — a chunk boundary can land in the middle of a sentence, splitting a claim from its qualifier. The overlap (the last 50 words of one chunk reappear as the first 50 of the next) is the mitigation: a sentence cut at a boundary in chunk N still appears whole in chunk N+1, so it's not *lost* to retrieval, just duplicated across two chunks. A fancier sentence-boundary-aware chunker would avoid the cut entirely, but adds real complexity (sentence segmentation, handling abbreviations/citations that look like sentence ends) for a benefit that mostly matters at a much larger scale than 30-50 papers.

### 5.2 Why page tracking exists at all

Every word gets tagged with its source page *before* windowing (`tagged_words` in `chunk_pages`), so each chunk carries a `page_start`/`page_end` range even when a 250-word window straddles a page boundary. This single design choice is what lets two *different* future features work: a RAG answer citing "see page 8," and a plagiarism hit pointing back to "matched page 8 of paper X" (Day 12's report). It's a good example of a Day 1-2 decision paying for two unrelated later features — worth noticing that pattern, since it recurs (the "one pipeline, used twice" idea from `PLAN.md` is really "attach provenance early, since you never know which later feature needs it").

---

## 6. Looking One Step Ahead

Not needed for Day 3 itself, but worth starting to internalize now since they show up soon.

### 6.1 Precision and recall

You'll need these fluently by Day 11 (threshold tuning). In brief, for a binary "is this plagiarism" decision at some similarity threshold:
- **Precision** = *of the things I flagged as plagiarism, what fraction actually were?* (high precision = few false alarms)
- **Recall** = *of the things that actually were plagiarism, what fraction did I catch?* (high recall = few misses)

These trade off against each other as you move the threshold — a lower threshold (e.g. 0.75 instead of 0.90) catches more true plagiarism (higher recall) but also flags more innocent same-topic overlap as false positives (lower precision). Day 11's whole point is picking a threshold and being able to state concrete numbers for this tradeoff, not just "it seemed to work."

### 6.2 Token budgeting for LLM prompts

Once Days 4–5 assemble retrieved chunks + the question into a prompt for Groq/Llama, you'll be deciding how many tokens to spend on retrieved context vs. the question itself vs. (from Days 6–7) a recency window of past chat turns. `PLAN.md` already flags this ratio as "a deliberate design decision — likely interview question," so it's worth having `tiktoken` basics (how to count tokens for a given string) in your back pocket before Day 8 formally introduces it.

---

## Summary Table — What to Actually Remember

| Concept | One-line takeaway |
|---|---|
| Cosine vs. dot product vs. L2 | Cosine = angle only, ignores magnitude — the right metric for text meaning |
| Normalization | Unit-length vectors make dot product *equal* cosine similarity — no division needed at search time |
| `IndexFlatIP` | Exact (brute-force) inner-product search — cosine similarity, if inputs are normalized |
| Flat vs. IVF/HNSW | Flat = exact, no training; approximate indexes only pay off at scales you don't have (thousands, not millions, of vectors) |
| FAISS stores vectors only | Metadata/text lookup is *your* responsibility — the parallel sidecar pattern |
| Sidecar invariant | `ntotal == len(texts) == len(metadata)`, always — protect it with an explicit test |
| JSON + numpy | Cast numpy types to plain Python types before `json.dump`, or it throws |
| Atomic save | Write to temp file, then rename — avoids a half-written, corrupted index |
| arXiv PDF URL | `arxiv.org/pdf/<id>.pdf` — no auth needed, but rate-limit yourself politely |
| BGE-small vs MiniLM | Asymmetric (query↔document) vs. symmetric (sentence↔sentence) retrieval — different fine-tuning objective, same output shape |
