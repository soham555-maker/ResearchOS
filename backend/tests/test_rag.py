"""
Deterministic tests for rag.py — everything BELOW the Groq call.

No API key, no network, no embedding model, no index: build_prompt,
trim_to_budget, parse_citations, and resolve_citations are pure functions, so
they're tested against hand-made fake chunks and run in well under a second.
The LLM edge itself is exercised by smoke_rag.py (live, needs a key) — the
split IS the design: push logic below the non-deterministic line so it can be
asserted for free.

Run:  python test_rag.py
"""

from engine.rag import (GenerationConfig, SYSTEM_PROMPT, LOW_CONFIDENCE_ADDENDUM,
                 build_prompt, trim_to_budget, estimate_tokens,
                 parse_citations, resolve_citations, format_block,
                 merge_extra_chunks, rewrite_query)


def fake_hit(score, paper_id, text, content_type="text", page=4):
    """A chunk dict shaped exactly like FaissStore.search output."""
    return {
        "score": score,
        "text": text,
        "metadata": {
            "paper_id": paper_id,
            "title": f"Title of {paper_id}",
            "source_file": f"{paper_id}.pdf",
            "source_type": "corpus",
            "content_type": content_type,
            "chunk_index": 0,
            "page_start": page,
            "page_end": page + (1 if content_type == "text" else 0),
        },
    }


FAKE_CHUNKS = [  # sorted by score desc, like a real retrieval result
    fake_hit(0.85, "1706.03762", "the transformer achieves 28.4 BLEU " * 10,
             content_type="table"),
    fake_hit(0.80, "1810.04805", "bert masks fifteen percent of tokens " * 10),
    fake_hit(0.72, "1512.03385", "residual connections add shortcuts " * 10),
]
FAKE_RESULT = {"chunks": FAKE_CHUNKS, "low_confidence": False}
FAKE_RESULT_LOW = {"chunks": FAKE_CHUNKS[:1], "low_confidence": True}


def check_block_formatting():
    print("\n[1] BLOCK FORMATTING & NUMBERING")
    print("=" * 72)
    block = format_block(2, FAKE_CHUNKS[0])
    assert block.startswith("[2] (Title of 1706.03762 — 1706.03762, page 4, table)")
    assert FAKE_CHUNKS[0]["text"] in block
    print("  [PASS] block = numbered provenance header (title, id, pages, "
          "modality) + full chunk text")

    messages, used, dropped = build_prompt("what is BLEU?", FAKE_RESULT)
    assert [m["role"] for m in messages] == ["system", "user"]
    user = messages[1]["content"]
    assert user.index("[1]") < user.index("[2]") < user.index("[3]")
    assert used == FAKE_CHUNKS and dropped == 0
    assert user.rstrip().endswith("Question: what is BLEU?")
    print("  [PASS] messages = [system, user]; blocks numbered 1..n in score "
          "order; question last; used_chunks aligned to block numbers")


def check_budget_trim():
    print("\n[2] TOKEN-BUDGET TRIM")
    print("=" * 72)
    one_chunk_cost = estimate_tokens(FAKE_CHUNKS[0]["text"])

    kept, dropped = trim_to_budget(FAKE_CHUNKS, budget=one_chunk_cost)
    assert len(kept) == 1 and dropped == 2
    assert kept[0] is FAKE_CHUNKS[0], "trim must keep the HIGHEST-scoring chunk"
    print(f"  [PASS] tight budget ({one_chunk_cost} est. tokens) keeps only "
          f"the top-scoring chunk, drops {dropped}")

    kept, dropped = trim_to_budget(FAKE_CHUNKS, budget=10)
    assert len(kept) == 1, "must never trim below one block"
    print("  [PASS] budget smaller than any chunk still sends one block "
          "(empty prompt is worse than a long one)")

    kept, dropped = trim_to_budget(FAKE_CHUNKS, budget=10**6)
    assert len(kept) == 3 and dropped == 0
    print("  [PASS] generous budget keeps everything")

    cfg = GenerationConfig(context_token_budget=one_chunk_cost)
    _, used, dropped = build_prompt("q", FAKE_RESULT, cfg)
    assert len(used) == 1 and dropped == 2
    print("  [PASS] build_prompt reports what it dropped (surfaced in the CLI)")


def check_history_window():
    print("\n[3b] RECENCY-WINDOW HISTORY")
    print("=" * 72)
    long_history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"}
        for i in range(10)  # 10 turns, only the last 6 (default window) matter
    ]

    messages, used, dropped = build_prompt("q", FAKE_RESULT, history=long_history)
    assert [m["role"] for m in messages] == (
        ["system"] + ["user", "assistant", "user", "assistant", "user", "assistant"] + ["user"]
    )
    assert [m["content"] for m in messages[1:-1]] == [f"turn {i}" for i in range(4, 10)]
    print("  [PASS] only the last 6 history turns are sent, oldest of those "
          "first, as real alternating roles — not folded into the user text")

    messages, used, dropped = build_prompt("q", FAKE_RESULT, history=None)
    assert [m["role"] for m in messages] == ["system", "user"]
    print("  [PASS] no history -> unchanged [system, user] shape (backward "
          "compatible with every existing caller)")

    big_history = [{"role": "user", "content": "word " * 2000}]  # ~2660 est. tokens
    cfg = GenerationConfig(context_token_budget=250)  # >= all 3 fake chunks (~198)
    _, used_plain, _ = build_prompt("q", FAKE_RESULT, cfg)
    _, used_with_history, _ = build_prompt("q", FAKE_RESULT, cfg, big_history)
    assert len(used_plain) == 3, "sanity: budget alone must fit every fake chunk"
    assert len(used_with_history) < len(used_plain)
    print("  [PASS] history's estimated token cost is deducted from the "
          "context budget BEFORE chunks are trimmed — a long recency window "
          "genuinely competes for the same budget, it isn't free")


def check_merge_extra_chunks():
    print("\n[3c] MERGE EXTRA CHUNKS (uploaded-document hits)")
    print("=" * 72)
    upload_hit = fake_hit(0.95, "upload-doc-1", "the user's own paper says X",
                           content_type="text")

    merged = merge_extra_chunks(FAKE_RESULT, [upload_hit])
    assert merged["chunks"][0] is upload_hit, "highest score must sort first"
    assert len(merged["chunks"]) == len(FAKE_CHUNKS) + 1
    assert merged["low_confidence"] is False
    print("  [PASS] upload hit merges in score order and is not just appended")

    merged_low = merge_extra_chunks(FAKE_RESULT_LOW, [upload_hit])
    assert merged_low["low_confidence"] is False, (
        "a confident upload hit must clear low_confidence even when the "
        "corpus alone was weak — the corpus not knowing something doesn't "
        "mean the user's own paper doesn't"
    )
    print("  [PASS] a non-empty extra_chunks always clears low_confidence, "
          "even over a low-confidence corpus result")

    unchanged = merge_extra_chunks(FAKE_RESULT, [])
    assert unchanged is FAKE_RESULT, "empty extra_chunks must be a true no-op"
    print("  [PASS] no upload hits -> untouched passthrough (the common "
          "case: a user with nothing uploaded)")


def check_multimodal_prompt():
    print("\n[3d] MULTIMODAL PROMPT (figure/formula images)")
    print("=" * 72)
    fig = fake_hit(0.90, "upload-doc", "Figure 1: the architecture diagram",
                   content_type="figure")
    fig["metadata"]["image_url"] = "https://example.test/fig1.png"
    result = {"chunks": [fig] + FAKE_CHUNKS, "low_confidence": False}

    messages, used, _ = build_prompt("what does the diagram show?", result)
    content = messages[-1]["content"]
    assert isinstance(content, list), "content must become a list when an image is present"
    assert content[0]["type"] == "text"
    image_parts = [c for c in content if c["type"] == "image_url"]
    assert len(image_parts) == 1
    assert image_parts[0]["image_url"]["url"] == "https://example.test/fig1.png"
    assert "[1]" in content[0]["text"], "text must name the block the image maps to"
    print("  [PASS] a used chunk with image_url -> [text, image_url] content, "
          "image attached, text references its block number")

    # cap: 5 image chunks, max_images=2 -> only 2 attached
    figs = []
    for i in range(5):
        f = fake_hit(0.9 - i * 0.01, "d", f"fig {i}", content_type="figure")
        f["metadata"]["image_url"] = f"https://example.test/{i}.png"
        figs.append(f)
    capped_cfg = GenerationConfig(max_images=2)
    messages, _, _ = build_prompt("q", {"chunks": figs, "low_confidence": False}, capped_cfg)
    imgs = [c for c in messages[-1]["content"] if c["type"] == "image_url"]
    assert len(imgs) == 2, "max_images must cap attached images"
    assert imgs[0]["image_url"]["url"] == "https://example.test/0.png", "highest-scored kept"
    print("  [PASS] images capped at config.max_images, highest-scored first")

    # no images -> plain string content, byte-identical to text-only path
    messages, _, _ = build_prompt("q", FAKE_RESULT)
    assert isinstance(messages[-1]["content"], str)
    print("  [PASS] no image chunks -> plain string content (text-only path "
          "unchanged, existing behavior preserved)")


def check_low_confidence_variant():
    print("\n[3] LOW-CONFIDENCE PROMPT VARIANT")
    print("=" * 72)
    normal, _, _ = build_prompt("q", FAKE_RESULT)
    low, _, _ = build_prompt("q", FAKE_RESULT_LOW)
    assert LOW_CONFIDENCE_ADDENDUM.strip() not in normal[0]["content"]
    assert normal[0]["content"] == SYSTEM_PROMPT
    assert low[0]["content"] == SYSTEM_PROMPT + LOW_CONFIDENCE_ADDENDUM
    print("  [PASS] retrieval's low_confidence flag switches the system prompt "
          "to the weak-context / explicit-refusal variant — and only then")


def check_citation_parsing():
    print("\n[4] CITATION PARSING & PHANTOM DETECTION")
    print("=" * 72)
    valid, phantom = parse_citations(
        "The score was 28.4 [1] and BERT masks 15% [2][1]. See also [4].",
        n_blocks=3)
    assert valid == [1, 2]
    assert phantom == [4]
    print("  [PASS] [n] extracted, de-duplicated, sorted; [4]-of-3 detected "
          "as phantom, not silently dropped")

    valid, phantom = parse_citations("No citations here at all.", n_blocks=3)
    assert valid == [] and phantom == []
    print("  [PASS] citation-free answer parses to empty lists (uncited "
          "answers are visible: sources section will be empty)")

    valid, phantom = parse_citations("Impossible [0] and [12]", n_blocks=3)
    assert valid == [] and phantom == [0, 12]
    print("  [PASS] [0] and out-of-range both counted phantom")


def check_citation_resolution():
    print("\n[5] CITATION -> SOURCE RESOLUTION")
    print("=" * 72)
    sources = resolve_citations([1, 3], FAKE_CHUNKS)
    assert [s["n"] for s in sources] == [1, 3]
    assert sources[0]["paper_id"] == "1706.03762"
    assert sources[0]["pages"] == "p4"          # table: single page
    assert sources[0]["content_type"] == "table"
    assert sources[1]["paper_id"] == "1512.03385"
    assert sources[1]["pages"] == "p4-5"        # text chunk spanning pages
    print("  [PASS] [n] resolves to (paper_id, title, page range, modality) "
          "via block order — Day 1-2 page provenance paying off")


class FakeGroqClient:
    """Deterministic stand-in for the groq.Groq client's one method
    rewrite_query touches: chat.completions.create(...). Either returns a
    fixed rewritten string or raises, depending on what the test needs —
    no network, no real Groq import required for the raising case either
    (a plain Exception subclass stands in for groq.GroqError, since
    rewrite_query only needs `except GroqError` to catch it, not the real
    class identity)."""

    def __init__(self, rewritten=None, raises=None):
        self.rewritten = rewritten
        self.raises = raises
        self.calls = []
        self.chat = self
        self.completions = self

    def create(self, model, messages, temperature, max_tokens):
        self.calls.append({"model": model, "messages": messages,
                           "temperature": temperature, "max_tokens": max_tokens})
        if self.raises:
            raise self.raises
        message = type("M", (), {"content": self.rewritten})()
        choice = type("C", (), {"message": message})()
        return type("R", (), {"choices": [choice]})()


def check_rewrite_query_skips_without_history():
    print("\n[7] REWRITE_QUERY — NO HISTORY")
    print("=" * 72)
    # client=None on purpose: if rewrite_query touched it with no history,
    # this would crash instead of silently passing — that's the point.
    result = rewrite_query("What is a transformer?", history=None, client=None)
    assert result == "What is a transformer?"
    result = rewrite_query("What is a transformer?", history=[], client=None)
    assert result == "What is a transformer?"
    print("  [PASS] empty/missing history returns the question unchanged, "
          "client never touched")


def check_rewrite_query_resolves_with_history():
    print("\n[8] REWRITE_QUERY — RESOLVES A FOLLOW-UP")
    print("=" * 72)
    history = [
        {"role": "user", "content": "What BLEU score did the Transformer get?"},
        {"role": "assistant", "content": "28.4 on EN-DE [1]"},
    ]
    client = FakeGroqClient(rewritten="Explain the importance of Attention Is All You Need")
    result = rewrite_query("explain the importance of this paper", history, client)
    assert result == "Explain the importance of Attention Is All You Need"
    assert len(client.calls) == 1
    assert client.calls[0]["model"] == GenerationConfig().scratch_model
    assert client.calls[0]["temperature"] == 0.0
    print(f"  [PASS] rewrote using scratch_model at temperature=0.0: "
          f"'{result}'")


def check_rewrite_query_falls_back_on_api_error():
    print("\n[9] REWRITE_QUERY — FALLS BACK ON API FAILURE")
    print("=" * 72)
    # pyrefly: ignore [missing-import]
    from groq import GroqError

    history = [{"role": "user", "content": "hi"},
               {"role": "assistant", "content": "hello"}]
    client = FakeGroqClient(raises=GroqError("rate limited"))
    result = rewrite_query("this paper's importance?", history, client)
    assert result == "this paper's importance?"
    print("  [PASS] a Groq API failure falls back to the original question "
          "instead of raising")


def check_token_estimator():
    print("\n[6] TOKEN ESTIMATOR SANITY")
    print("=" * 72)
    assert estimate_tokens("") == 0
    assert estimate_tokens("one two three four") == int(4 * 1.33)
    est = estimate_tokens("word " * 1000)
    assert 1200 <= est <= 1400  # 1000 words ~ 1330 tokens
    print(f"  [PASS] words x 1.33 heuristic behaves (1000 words -> {est} "
          f"est. tokens); real counts arrive in usage.* for comparison")


def main():
    check_block_formatting()
    check_budget_trim()
    check_history_window()
    check_merge_extra_chunks()
    check_multimodal_prompt()
    check_low_confidence_variant()
    check_citation_parsing()
    check_citation_resolution()
    check_rewrite_query_skips_without_history()
    check_rewrite_query_resolves_with_history()
    check_rewrite_query_falls_back_on_api_error()
    check_token_estimator()
    print("\n" + "=" * 72)
    print("All rag-layer checks passed (no API call was made).")


if __name__ == "__main__":
    main()
