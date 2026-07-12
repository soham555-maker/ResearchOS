import os
from engine.ingest import IngestionPipeline


def main():
    test_pdf_dir = "test_pdfs"
    pdf_files = [f for f in os.listdir(test_pdf_dir) if f.endswith('.pdf')]

    if not pdf_files:
        print(f"No PDFs found in {test_pdf_dir}/. Please add a test PDF to run this test.")
        return

    test_pdf = os.path.join(test_pdf_dir, pdf_files[0])
    print(f"Testing pipeline on: {test_pdf}")

    print("\nInitializing Pipeline (loading model)...")
    pipeline = IngestionPipeline()

    print("\nProcessing PDF...")
    results = pipeline.process_pdf(test_pdf)

    print(f"\n--- Results ---")
    print(f"Total chunks extracted: {len(results)}")

    assert len(results) > 0, "Expected at least one chunk from a non-empty PDF"

    first = results[0]
    assert set(first.keys()) == {'text', 'embedding', 'metadata'}, \
        f"Unexpected chunk keys: {first.keys()}"
    assert len(first['embedding']) == 384, \
        f"Expected 384-dim embedding (bge-small/MiniLM), got {len(first['embedding'])}"

    meta = first['metadata']
    for key in ('source_file', 'source_type', 'chunk_index', 'page_start', 'page_end'):
        assert key in meta, f"Missing metadata field: {key}"
    assert meta['source_file'] == os.path.basename(test_pdf)
    assert meta['chunk_index'] == 0
    assert meta['page_start'] <= meta['page_end']

    # chunk_index should be strictly increasing and contiguous
    indices = [r['metadata']['chunk_index'] for r in results]
    assert indices == list(range(len(results))), "chunk_index should be 0..N-1 in order"

    print("All assertions passed.")

    print(f"Embedding dimension: {len(first['embedding'])}")
    print("\n--- Sample Chunk 0 ---")
    print("Text:")
    print(first['text'])
    print("\nMetadata:")
    print(meta)
    print("\nEmbedding preview (first 5 elements):")
    print(first['embedding'][:5])


if __name__ == "__main__":
    main()
