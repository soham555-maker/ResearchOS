# Future Scope — Figure / Diagram / Plot Handling in ResearchOS

> Status: **planned enhancement, not built.** Slots in after the core pipeline works (Day 13 addition). It reuses the existing FAISS index and chunk shape — the text RAG path is unchanged.

## Core Idea

Extract figures from PDFs, use the paper's own caption as the embedding text (no vision model at ingestion), store the image on disk, and only call a vision model at query time when a figure chunk is actually retrieved.

---

## Architecture

```
FAISS Index
  └── chunk: "Figure 3: Accuracy comparison of BERT vs RoBERTa..."  ← caption text, embedded with BGE-small
  └── metadata: { source: "figure", image_path: "figures/paper1_fig3.png" }
Disk
  └── figures/
        └── paper1_fig3.png  ← actual image, stored as normal PNG
```

**FAISS never stores the image. Only the caption embedding + a file path string.**

---

## Two Phases

### Ingestion Time (loading papers into corpus)

1. Extract images from PDF using PyMuPDF
2. Grab surrounding text — figure caption (below image) + one paragraph before and after
3. Resize image to max 1024px (keeps visual token cost predictable)
4. Save image to `figures/` folder on disk
5. Embed the caption text with BGE-small → store in FAISS with `source: figure` tag + image path in metadata

**No vision model needed at ingestion. Zero extra compute cost.**

### Query Time (user asks a question)

- If retrieved chunk has `source: figure` → load image from disk, call Groq vision model (Llama 4 Scout) with image + caption + question
- If retrieved chunk is normal text → call regular text Llama as usual

**Vision model only fires when a figure is actually relevant to the query.**

---

## Why Caption Text as the Embedding (not the image itself)

- BGE-small is a text-only model — it cannot embed images
- Research paper captions are already highly descriptive ("Figure 3: X-axis shows model name, Y-axis shows accuracy...")
- More accurate than auto-generating a caption with a vision model
- Completely free — extracted from the PDF, no model call needed

---

## Development vs Production

| Environment | Image sent to Groq as |
|---|---|
| Development (localhost) | Base64 encoded inline in request |
| Production (deployed) | Public URL served from your backend |

```python
def prepare_image_for_groq(image_path):
    env = os.getenv("ENVIRONMENT", "development")
    if env == "production":
        base_url = os.getenv("BASE_URL")
        filename = os.path.basename(image_path)
        return {"type": "image_url", "image_url": {"url": f"{base_url}/figures/{filename}"}}
    else:
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")
        return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}}
```

---

## Base64 — Clearing Up the Confusion

- Base64 is a **transport format**, not storage. It's never stored in the database.
- Groq decodes base64 back to raw bytes server-side — it is never tokenized as text.
- Images are tokenized based on **pixel dimensions**, not base64 string length.
- A typical research figure (~800×600px) costs ~1,000–2,000 visual tokens — roughly 2x a normal text query, not catastrophic.
- Capping image size at 1024px keeps this cost predictable.

---

## Token Cost Comparison

| Query type | Approximate tokens |
|---|---|
| Normal RAG query | ~1,000–1,500 |
| Vision query (figure retrieved) | ~1,500–2,800 |

---

## Groq Vision Model

- **Model:** `meta-llama/llama-4-scout-17b-16e-instruct`
- **Speed:** ~607 tokens/second on Groq — fast, not a bottleneck
- **Cost:** free tier, same Groq account as your text model
- **Same API call, just a different model string + image content block added**

---

## Interview Defence Points

- "I use the paper's own figure caption as the embedding — more accurate than auto-captioning and costs zero compute at ingestion"
- "Vision model only fires when a figure chunk is retrieved — normal text RAG path is completely unchanged"
- "I resize figures to 1024px max before storing to keep visual token cost predictable"
- "Base64 is only used during development as a transport format — it's never stored, never tokenized as text"
- This is an optional enhancement added after the core pipeline is working — Day 13 addition, not part of the base plan
