
import time

from app.config import settings

from app.ingestion.document_loader import (
    load_documents
)

from app.ingestion.text_splitter import (
    split_documents
)

def main():

    print("=" * 60)
    print("SECONDBRAIN AI - TEXT CHUNKING TEST")
    print("=" * 60)

    documents = load_documents()

    if not documents:
        print("No readable documents found.")
        return

    print(f"\nOriginal documents: {len(documents)}")

    print(f"Configured chunk size: {settings.CHUNK_SIZE}")

    print(f"Configured overlap: {settings.CHUNK_OVERLAP}")

    start_time = time.perf_counter()

    chunks = split_documents(documents)

    elapsed_time = time.perf_counter() - start_time

    if not chunks:
        print("No chunks generated.")
        return

    chunk_lengths = [
        len(chunk.page_content)
        for chunk in chunks
    ]

    print(f"\nTotal chunks: {len(chunks)}")

    print(
        f"Average chunk size: "
        f"{sum(chunk_lengths) / len(chunks):.2f}"
    )

    print(f"Minimum chunk size: {min(chunk_lengths)}")

    print(f"Maximum chunk size: {max(chunk_lengths)}")

    print(f"Processing time: {elapsed_time:.4f} seconds")

    for chunk in chunks:

        print("\n" + "-" * 60)

        print(f"Chunk ID: {chunk.metadata['chunk_id']}")

        print(f"Source: {chunk.metadata['source']}")

        print(
            f"Page: {chunk.metadata.get('page', 'N/A')}"
        )

        print(
            f"Start index: "
            f"{chunk.metadata.get('start_index', 'N/A')}"
        )

        print(f"Characters: {len(chunk.page_content)}")

        print("\nContent:")

        print(chunk.page_content)

    print("\n" + "=" * 60)
    print("TEXT CHUNKING TEST COMPLETED")
    print("=" * 60)

if __name__ == "__main__":
    main()