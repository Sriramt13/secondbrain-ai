
import time

from app.config import settings
from app.ingestion.document_loader import load_documents


def main():

    print("=" * 60)
    print("SECONDBRAIN AI - DOCUMENT LOADER TEST")
    print("=" * 60)

    print(f"\nDocument directory: {settings.DOCUMENTS_DIR}")

    start_time = time.perf_counter()

    documents = load_documents()

    elapsed_time = time.perf_counter() - start_time

    if not documents:
        print("\nNo readable documents found.")
        return

    total_characters = sum(
        len(doc.page_content) for doc in documents
    )

    unique_sources = {
        doc.metadata["source"] for doc in documents
    }

    print(f"\nFiles loaded: {len(unique_sources)}")
    print(f"Document objects: {len(documents)}")
    print(f"Total characters: {total_characters}")
    print(f"Processing time: {elapsed_time:.4f} seconds")

    for index, document in enumerate(documents, start=1):

        print("\n" + "-" * 60)

        print(f"Document: {index}")

        print(
            f"Source: {document.metadata['source']}"
        )

        print(
            f"Page: {document.metadata.get('page', 'N/A')}"
        )

        print(
            f"Characters: {len(document.page_content)}"
        )

        print("\nContent preview:")

        print(document.page_content[:500])

    print("\n" + "=" * 60)
    print("DOCUMENT LOADER TEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
