import os
import re
from collections import defaultdict

# pyrefly: ignore [missing-import]
import fitz  # PyMuPDF
# pyrefly: ignore [missing-import]
from sentence_transformers import SentenceTransformer

import table_extract


class IngestionPipeline:
    def __init__(self, model_name='BAAI/bge-small-en-v1.5'):
        """
        Initializes the ingestion pipeline with the specified embedding model.
        """
        self.model = SentenceTransformer(model_name)

    def extract_pages_from_pdf(self, pdf_path):
        """
        Extracts text page by page.
        Returns a list of (page_number, text) tuples, 1-indexed.
        Raises RuntimeError if the file can't be opened at all.
        """
        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            raise RuntimeError(f"Could not open {pdf_path}: {e}") from e

        pages = [(page_num, page.get_text("text")) for page_num, page in enumerate(doc, start=1)]
        doc.close()
        return pages

    def table_sentences_by_page(self, pdf_path):
        """
        Extract every table in the PDF (see table_extract) and turn it into
        natural-language sentences, grouped by the page it appears on.

        Returns {page_number: [block, ...]} where each block is one table's
        rows rendered as sentences and joined together. Embedding models are
        trained on prose, not grids, so a row like ["BERT", "94.5"] embeds
        badly; row_to_sentence turns it into "... BERT is 94.5 ..." first.

        Table extraction is best-effort: if pdfplumber fails on a file we return
        nothing and let ingestion proceed on the text alone.
        """
        by_page = defaultdict(list)
        try:
            tables = table_extract.extract_tables(pdf_path)
        except Exception as e:
            print(f"Table extraction skipped for {pdf_path}: {e}")
            return by_page

        for page_number, label, rows in tables:
            if not rows:
                continue
            header = rows[0]
            sentences = [
                s for s in (table_extract.row_to_sentence(header, row) for row in rows[1:]) if s
            ]
            if not sentences:
                continue
            prefix = f"{label} " if label else ""
            by_page[page_number].append((prefix + "\n".join(sentences)).strip())

        return by_page

    def append_table_sentences(self, pages, pdf_path):
        """
        Append each page's table sentences to that page's text, so table content
        rides through the same chunking and embedding as the surrounding prose
        and stays attributed to the correct page.
        """
        by_page = self.table_sentences_by_page(pdf_path)
        if not by_page:
            return pages

        merged = []
        for page_number, text in pages:
            blocks = by_page.get(page_number)
            if blocks:
                text = (text.rstrip() + "\n" + " ".join(blocks)).strip()
            merged.append((page_number, text))
        return merged

    def chunk_pages(self, pages, chunk_size=250, overlap=50):
        """
        Splits (page_number, text) pairs into overlapping word chunks.
        Each chunk records the page range it was drawn from, since a chunk
        can straddle a page boundary once pages are flattened into one word stream.
        Returns a list of dicts: {'text', 'page_start', 'page_end'}.
        """
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")

        tagged_words = []
        for page_num, text in pages:
            for word in re.split(r'\s+', text.strip()):
                if word:
                    tagged_words.append((word, page_num))

        chunks = []
        i = 0
        while i < len(tagged_words):
            window = tagged_words[i:i + chunk_size]
            chunks.append({
                'text': " ".join(word for word, _ in window),
                'page_start': window[0][1],
                'page_end': window[-1][1],
            })
            i += chunk_size - overlap

        return chunks

    def process_pdf(self, pdf_path, chunk_size=250, overlap=50, source_type='corpus',
                    include_tables=True):
        """
        Extracts text, chunks it, and embeds each chunk.
        Returns a list of dicts: [{'text', 'embedding', 'metadata'}, ...]
        metadata carries source_file, source_type, chunk_index, page_start, page_end —
        everything Day 3 (FAISS tagging) and Day 12 (plagiarism source citation) need.

        When include_tables is True, tables are extracted, rendered as sentences,
        and appended to their source page's text before chunking, so table data
        is embedded and retrievable alongside the prose.
        """
        pages = self.extract_pages_from_pdf(pdf_path)

        if not any(text.strip() for _, text in pages):
            return []

        if include_tables:
            pages = self.append_table_sentences(pages, pdf_path)

        chunks = self.chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            return []

        texts = [c['text'] for c in chunks]
        embeddings = self.model.encode(texts, convert_to_tensor=False)

        source_file = os.path.basename(pdf_path)
        results = []
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            results.append({
                'text': chunk['text'],
                'embedding': embedding,
                'metadata': {
                    'source_file': source_file,
                    'source_type': source_type,
                    'chunk_index': idx,
                    'page_start': chunk['page_start'],
                    'page_end': chunk['page_end'],
                },
            })

        return results

    def dump_pages(self, pdf_path, out_path=None, include_tables=True):
        """
        Write the full extracted text for every page -- with that page's table
        sentences appended -- to a file. This is exactly what gets fed to
        chunking/embedding. Does not embed, so it runs without the model loaded.

        Returns the path written. If out_path is None, writes to the current
        directory as "<pdf-stem>_extracted.txt".
        """
        pages = self.extract_pages_from_pdf(pdf_path)
        if include_tables:
            pages = self.append_table_sentences(pages, pdf_path)

        if out_path is None:
            stem = os.path.splitext(os.path.basename(pdf_path))[0]
            out_path = f"{stem}_extracted.txt"

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"Extraction of: {pdf_path}\n")
            f.write(f"Total pages: {len(pages)}\n\n")
            for page_number, text in pages:
                f.write("=" * 70 + "\n")
                f.write(f"PAGE {page_number}\n")
                f.write("=" * 70 + "\n")
                f.write((text.strip() if text.strip() else "(no extractable text)") + "\n\n")

        return out_path


if __name__ == "__main__":
    import sys

    # `python ingest.py dump <pdf> [out.txt]` -- write page-wise text + table
    # sentences to a file. Skips model loading (via __new__): no embeddings needed.
    if len(sys.argv) > 2 and sys.argv[1] == "dump":
        viewer = IngestionPipeline.__new__(IngestionPipeline)
        out = sys.argv[3] if len(sys.argv) > 3 else None
        try:
            written = viewer.dump_pages(sys.argv[2], out_path=out)
        except RuntimeError as e:
            print(f"Failed to read {sys.argv[2]}: {e}")
            sys.exit(1)
        print(f"Wrote extraction to {written}")

    elif len(sys.argv) > 1:
        pdf_path = sys.argv[1]
        pipeline = IngestionPipeline()
        try:
            results = pipeline.process_pdf(pdf_path)
        except RuntimeError as e:
            print(f"Failed to process {pdf_path}: {e}")
            sys.exit(1)

        print(f"Extracted {len(results)} chunks.")
        if results:
            print(f"Embedding dimension: {len(results[0]['embedding'])}")
            print("\nSample chunk 0:")
            print(results[0]['text'][:200] + "...")
            print("\nSample metadata:")
            print(results[0]['metadata'])
