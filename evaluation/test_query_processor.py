
import time

from app.core.embeddings import get_embedding_model

from app.rag.retriever import get_retriever


def main():

    print("=" * 65)
    print("SECONDBRAIN AI - QUERY OPTIMIZATION TEST")
    print("=" * 65)

    retriever = get_retriever()

    print("\nPreloading embedding model...")

    get_embedding_model()

    queries = [
        "What is AIML?",
        "what is aiml?",
        "What is AI?",
        "What is ML?",
        "Explain RAG.",
        "What is Artificial Intelligence and Machine Learning?",
        "What is DBMS?",
        "What is NLP?",
        "How do I cook Italian pizza?",
        "What is the capital of Japan?"
    ]

    for query in queries:

        print("\n" + "=" * 65)
        print(f"QUESTION: {query}")
        print("=" * 65)

        for enabled in [False, True]:

            label = (
                "OPTIMIZED"
                if enabled
                else "BASELINE"
            )

            start = time.perf_counter()

            result = retriever.retrieve_context(
                query=query,
                enable_expansion=enabled
            )

            duration = (
                time.perf_counter() - start
            )

            print(f"\n{label}")

            print(
                f"Search queries: "
                f"{result['search_queries']}"
            )

            print(
                f"Query count: "
                f"{result['query_count']}"
            )

            print(
                f"Relevant chunks: "
                f"{result['retrieved_count']}"
            )

            print(
                f"Context available: "
                f"{result['has_relevant_context']}"
            )

            print(
                f"Retrieval time: "
                f"{duration:.4f} seconds"
            )

            for chunk in result["retrieved_chunks"]:

                print(
                    f"Chunk: "
                    f"{chunk['metadata'].get('chunk_id')} | "
                    f"Similarity: "
                    f"{chunk['similarity']:.4f}"
                )

                print(
                    f"Matched query: "
                    f"{chunk['matched_query']}"
                )

    print("\n" + "=" * 65)
    print("QUERY OPTIMIZATION TEST COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
