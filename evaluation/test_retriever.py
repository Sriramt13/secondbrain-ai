
import time

from app.config import settings

from app.core.embeddings import (
    get_embedding_model
)

from app.rag.retriever import (
    get_retriever
)


def run_test(
    retriever,
    title,
    query,
    threshold=settings.RETRIEVAL_SIMILARITY_THRESHOLD,
    where=None
):

    print("\n" + "=" * 60)

    print(f"TEST: {title}")

    print("=" * 60)

    print(f"Query: {query}")

    print(f"Similarity threshold: {threshold}")

    print(f"Metadata filter: {where}")

    start_time = time.perf_counter()

    result = retriever.retrieve_context(
        query=query,
        similarity_threshold=threshold,
        where=where
    )

    duration = (
        time.perf_counter() - start_time
    )

    print(
        f"\nRetrieval time: {duration:.4f} seconds"
    )

    print(
        f"Relevant chunks: "
        f"{result['retrieved_count']}"
    )

    print(
        f"Included context chunks: "
        f"{result['included_chunks']}"
    )

    print(
        f"Context length: "
        f"{result['context_length']} characters"
    )

    print(
        f"Relevant context available: "
        f"{result['has_relevant_context']}"
    )

    print("\nRETRIEVED CHUNKS")

    for rank, chunk in enumerate(
        result["retrieved_chunks"],
        start=1
    ):

        metadata = chunk["metadata"]

        print("\n" + "-" * 50)

        print(f"Rank: {rank}")

        print(
            f"Similarity: "
            f"{chunk['similarity']:.4f}"
        )

        print(
            f"Source: "
            f"{metadata.get('source', 'Unknown')}"
        )

        print(
            f"Page: "
            f"{metadata.get('page', 'N/A')}"
        )

        print(
            f"Chunk ID: "
            f"{metadata.get('chunk_id', 'N/A')}"
        )

    print("\nFORMATTED CONTEXT")

    print(
        result["context"]
        or "No relevant context found."
    )

    print("\nCITATIONS")

    for citation in result["citations"]:

        page = citation["page"]

        page_label = (
            page if page is not None else "N/A"
        )

        print(
            f"[{citation['citation_id']}] "
            f"{citation['source']} | "
            f"Page: {page_label} | "
            f"Similarity: "
            f"{citation['similarity']:.4f}"
        )

    return result


def main():

    print("=" * 60)

    print("SECONDBRAIN AI - SEMANTIC RETRIEVAL TEST")

    print("=" * 60)

    retriever = get_retriever()

    print(
        f"\nStored records: "
        f"{retriever.vector_store.count()}"
    )

    if retriever.vector_store.count() == 0:

        print(
            "Database is empty. Run "
            "evaluation.test_vector_store first."
        )

        return

    print("\nPreloading embedding model...")

    start_time = time.perf_counter()

    get_embedding_model()

    loading_time = (
        time.perf_counter() - start_time
    )

    print(
        f"Model loading time: "
        f"{loading_time:.4f} seconds"
    )

    # Test 1: Relevant question

    run_test(
        retriever,
        title="Relevant RAG question",
        query=(
            "What is Retrieval-Augmented Generation?"
        )
    )

    # Test 2: Machine learning question

    run_test(
        retriever,
        title="Machine learning question",
        query="How do computers learn from data?"
    )

    # Test 3: Irrelevant question

    run_test(
        retriever,
        title="Irrelevant question",
        query="How do I cook Italian pizza?"
    )

    # Test 4: Metadata filtering

    run_test(
        retriever,
        title="PDF source filtering",
        query=(
            "What is Retrieval-Augmented Generation?"
        ),
        where={
            "source": "ai_knowledge.pdf"
        }
    )

    # Test 5: Strict similarity threshold

    run_test(
        retriever,
        title="Strict similarity filtering",
        query=(
            "What is Retrieval-Augmented Generation?"
        ),
        threshold=0.90
    )

    # Test 6: Nonexistent source

    run_test(
        retriever,
        title="Nonexistent source filtering",
        query="What is artificial intelligence?",
        where={
            "source": "unknown_document.pdf"
        }
    )

    print("\n" + "=" * 60)

    print("SEMANTIC RETRIEVAL TEST COMPLETED")

    print("=" * 60)


if __name__ == "__main__":
    main()
