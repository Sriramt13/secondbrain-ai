
import time

from app.config import settings

from app.ingestion.document_loader import (
    load_documents
)

from app.ingestion.text_splitter import (
    split_documents
)

from app.rag.vector_store import (
    get_vector_store
)


def main():

    print("=" * 60)
    print("SECONDBRAIN AI - VECTOR DATABASE TEST")
    print("=" * 60)

    print(
        f"\nDatabase path: {settings.VECTOR_DB_DIR}"
    )

    print(
        f"Collection: {settings.VECTOR_COLLECTION_NAME}"
    )

    documents = load_documents()

    chunks = split_documents(documents)

    print(f"\nOriginal documents: {len(documents)}")

    print(f"Generated chunks: {len(chunks)}")

    print("\nInitializing ChromaDB...")

    store = get_vector_store()

    print(f"Existing records: {store.count()}")

    # Index document chunks

    start_time = time.perf_counter()

    added = store.add_documents(chunks)

    indexing_time = (
        time.perf_counter() - start_time
    )

    print("\nINDEXING RESULTS")

    print(f"New records added: {added}")

    print(f"Total stored records: {store.count()}")

    print(
        f"Indexing time: {indexing_time:.4f} seconds"
    )

    # Verify duplicate prevention

    print("\nDUPLICATE PREVENTION TEST")

    duplicate_added = store.add_documents(chunks)

    print(
        f"Records added during re-indexing: "
        f"{duplicate_added}"
    )

    print(
        f"Total records after re-indexing: "
        f"{store.count()}"
    )

    # Semantic search

    query = "What is Retrieval-Augmented Generation?"

    print(f"\nSearch query: {query}")

    start_time = time.perf_counter()

    results = store.search(
        query,
        top_k=settings.RETRIEVAL_TOP_K
    )

    search_time = (
        time.perf_counter() - start_time
    )

    print(
        f"Search time: {search_time:.4f} seconds"
    )

    print("\nVECTOR SEARCH RESULTS")

    for rank, result in enumerate(
        results,
        start=1
    ):

        metadata = result["metadata"]

        distance = result["distance"]

        print("\n" + "-" * 60)

        print(f"Rank: {rank}")

        print(f"Distance: {distance:.4f}")

        if settings.VECTOR_DISTANCE_METRIC == "cosine":

            print(
                f"Cosine similarity: "
                f"{1 - distance:.4f}"
            )

        print(
            f"Source: {metadata.get('source', 'Unknown')}"
        )

        print(
            f"Page: {metadata.get('page', 'N/A')}"
        )

        print(
            f"Chunk ID: {metadata.get('chunk_id', 'N/A')}"
        )

        print(
            f"Vector ID: {result['id'][:16]}..."
        )

        print("\nContent:")

        print(result["content"])

    print("\n" + "=" * 60)
    print("VECTOR DATABASE TEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
