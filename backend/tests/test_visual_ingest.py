"""
Deterministic tests for visual_ingest's pure helper. The heavy paths
(parse_pdf, visual_assets) need the layout model + a real PDF and are covered
by the live upload integration check; _strip_table_blocks is pure text
munging, so it's asserted here with no model, no PDF, no network.

Run:  python test_visual_ingest.py
"""

from engine.visual_ingest import _strip_table_blocks


def check_strips_a_table_block():
    print("\n[1] STRIPS A MARKDOWN TABLE BLOCK")
    print("=" * 72)
    md = (
        "Intro paragraph.\n"
        "\n"
        "| Model | Score |\n"
        "|---|---|\n"
        "| A | 1.0 |\n"
        "| B | 2.0 |\n"
        "\n"
        "Closing paragraph."
    )
    out = _strip_table_blocks(md)
    assert "| Model | Score |" not in out
    assert "| A | 1.0 |" not in out
    assert "Intro paragraph." in out
    assert "Closing paragraph." in out
    print("  [PASS] the pipe rows + separator are removed, prose around them kept "
          "(so pdfplumber's 'table' chunks aren't double-counted by the markdown)")


def check_leaves_prose_pipes_alone():
    print("\n[2] LEAVES NON-TABLE PIPES ALONE")
    print("=" * 72)
    # a lone pipe with no separator row underneath is NOT a table
    md = "The pipe operator a | b is used in shell commands.\nNext line."
    out = _strip_table_blocks(md)
    assert out == md
    print("  [PASS] a pipe not followed by a --- separator row is untouched")


def check_no_tables_is_identity():
    print("\n[3] NO TABLES -> CONTENT UNCHANGED")
    print("=" * 72)
    md = "# Heading\n\nA normal paragraph with no tables at all."
    assert _strip_table_blocks(md) == md
    print("  [PASS] table-free markdown passes through unchanged (line content "
          "preserved; trailing whitespace is normalized, irrelevant to chunking)")


def main():
    check_strips_a_table_block()
    check_leaves_prose_pipes_alone()
    check_no_tables_is_identity()
    print("\n" + "=" * 72)
    print("All visual_ingest helper checks passed (no model, no PDF, no network).")


if __name__ == "__main__":
    main()
