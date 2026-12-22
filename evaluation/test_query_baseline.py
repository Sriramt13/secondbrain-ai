
from app.config import settings
from app.rag.vector_store import get_vector_store


def main():

    store = get_vector_store()

    queries = [
        "What is AIML?",
        "What is AI?",
        "What is ML?",
        "What is AI and ML?",
        "What is Artificial Intelligence and Machine Learning?",
        "What is RAG?",
        "What is Retrieval-Augmented Generation?",
        "How do I cook Italian pizza?"
    ]

    print("=" * 65)
    print("QUERY RETRIEVAL BASELINE")
    print("=" * 65)

    for query in queries:

        print(f"\nQuery: {query}")

        results = store.search(
            query=query,
            top_k=3
        )

        for rank, result in enumerate(
            results,
            start=1
        ):

            similarity = 1 - result["distance"]

            accepted = (
                similarity >=
                settings.RETRIEVAL_SIMILARITY_THRESHOLD
            )

            print(
                f"Rank: {rank} | "
                f"Chunk: {result['metadata'].get('chunk_id')} | "
                f"Similarity: {similarity:.4f} | "
                f"Accepted: {accepted}"
            )


if __name__ == "__main__":
    main()
