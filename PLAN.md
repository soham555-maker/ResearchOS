# ResearchOS — 2-Week Build Plan
**RAG Chatbot with Unified Memory + Plagiarism Detection**

---

## Project Summary

A research-paper chatbot built on a single shared pipeline: PDF ingestion → chunking → local embeddings → one FAISS index. That same infrastructure powers two features:

1. **RAG chat** with unified memory — paper chunks and past chat turns live in the same vector index, retrieved together by relevance, plus a raw recency window for conversational continuity.
2. **Plagiarism detection** — newly uploaded papers are chunked and embedded with the *same* function, then compared against the corpus already sitting in the index using cosine similarity.

No new infrastructure for feature 2 — it's a second *use* of the first pipeline, not a parallel build. No MinHash/LSH (that's for corpus sizes in the millions; a 30-50 paper corpus doesn't need it). No external paper-search API — the corpus is a static fixture you build once.

**Stack:** PyMuPDF (PDF text extraction) · sentence-transformers with `bge-small` or `all-MiniLM` (local, free embeddings) · FAISS (vector index) · Groq + Llama (free LLM calls) · tiktoken (token counting)

---

## Core Concepts (plain-language reference)

- **Embedding** — a pretrained function that turns a chunk of text into a list of numbers (a vector) such that texts with similar meaning land close together. You don't build this function, you download one.
- **Chunking** — splitting a paper into paragraph-sized pieces (~200-300 words, with overlap) before embedding, since whole-document embeddings are too coarse for retrieval.
- **FAISS** — a library that stores vectors and answers "give me the k closest vectors to this one" fast, even as the index grows. A search index for vectors.
- **Cosine similarity** — the math measuring how close two vectors are (0 = unrelated, 1 = identical meaning). Used for both RAG retrieval *and* the plagiarism score — same calculation, two purposes.

---

## Week 1 — Foundation + RAG

### Days 1-2: Ingestion Pipeline
- PDF text extraction (PyMuPDF)
- Chunking with overlap (~200-300 words/chunk)
- Wire up local embedding model (`bge-small` or `all-MiniLM` via `sentence-transformers`)
- Test on a handful of PDFs
- **End state:** any PDF in → list of `(chunk text, embedding vector)` pairs out
- *Everything else depends on this — don't rush it.*

### Day 3: Static Corpus + FAISS Index
- Download 30-50 papers from arXiv
- Deliberately include a couple of pairs that share a topic (needed later for plagiarism false-positive testing)
- Run all papers through the Day 1-2 pipeline
- Load all chunks into a FAISS index, tagged with metadata (`source: corpus`, paper ID)

### Days 4-5: Core RAG Loop
- Embed incoming question → retrieve top-k nearest chunks → assemble prompt (chunks + question) → call Groq/Llama → return answer
- **Milestone:** ask a real question about a corpus paper, get a grounded answer back
- Get here early in the week — everything after this layers on top of working infrastructure

### Days 6-7: Unified Memory
- After each exchange, embed the (question + answer) pair, insert into the *same* index tagged `source: chat`
- On each new query: retrieve top-k from the whole index (chat + corpus mixed) by semantic similarity, **plus** a raw recency window of the last few turns regardless of similarity
- Decide and write down your prompt-token budget split: retrieved-context vs. recency-window vs. the question itself
- *This ratio is a deliberate design decision — likely interview question.*

---

## Week 2 — Plagiarism Feature + Polish

### Day 8: Token Counting
- Wire in `tiktoken`, display tokens-used per query + running session total
- Half-day task — don't let it expand

### Days 9-10: Plagiarism Detection
- User uploads a paper → chunk + embed with the **exact same function** from Day 1-2 (zero new code)
- For each chunk, run similarity search against corpus-only chunks in the index
- Flag anything above a threshold (start at ~0.85 cosine similarity — to be tuned)
- Aggregate into a per-paper overall score, with each flagged chunk paired to its matched source

### Day 11: Build Test Set + Tune Threshold

| Test case | How to create it | Expected result |
|---|---|---|
| Exact copy | Paste a real paragraph from a corpus paper | Near-100% similarity, flagged |
| Light paraphrase | Claude: same meaning/structure, light wording changes | Still flagged, slightly lower score |
| Heavy rewrite | Claude: same core claim, different structure throughout | Near/below threshold |
| Unrelated paper | Claude: completely different topic | Low score (false-positive baseline) |
| Same-topic, different paper | **Two real corpus papers** on overlapping topics — run one against the rest | Strongest false-positive test (genuine independent writing) |

- Run all ~10-15 test docs at a few threshold values (0.75 / 0.85 / 0.90)
- Pick one deliberately, keep the precision/recall numbers (even rough: "8/10 true cases caught, 1 false positive on the same-topic pair")
- *Concrete numbers >> "it seemed to work" in an interview.*

### Day 12: Plagiarism Report UI
- Overall score + side-by-side highlighted view of uploaded text against matched source passages
- This is the visual payoff for the demo

### Day 13: Frontend Polish
- Tie chat interface, upload flow, plagiarism report, and token display into one coherent app

### Day 14: Buffer + Write-Up
Write your own design-decision notes, in plain language:
- Why one combined index instead of two memory stores
- Why cosine-similarity-on-embeddings instead of TF-IDF or MinHash/LSH (deliberate call based on corpus size, not unfamiliarity)
- What your chosen threshold means and trades off, backed by Day 11 numbers
- Honest limitation: catches verbatim and lightly-paraphrased copying well; heavily reworded plagiarism is a genuinely harder, open problem

*This day matters as much as any build day — it's where "defensible under questioning" actually gets locked in.*

---

## Interview-Defense Checklist

Be ready to explain, unprompted if needed:

- [ ] Why one combined FAISS index instead of separate chat/paper memory stores
- [ ] How the prompt-token budget is split (retrieved context vs. recency window vs. question) and why
- [ ] Why cosine similarity on embeddings was chosen over TF-IDF or MinHash/LSH for plagiarism — and why MinHash/LSH wasn't needed at this corpus size
- [ ] How the similarity threshold was tuned, with actual test numbers
- [ ] What causes false positives in plagiarism detection (shared terminology, citations, boilerplate methodology) and why the same-topic test matters
- [ ] The honest limits of the approach — what it catches well, what it doesn't