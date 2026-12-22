
import time

from app.ingestion.document_loader import load_documents
from app.ingestion.text_splitter import split_documents

from app.core.embeddings import (
    get_embedding_model,
    get_embeddings,
    cosine_similarity
)


def main():

    print("=" * 60)
    print("SECONDBRAIN AI - EMBEDDING TEST")
    print("=" * 60)

    print("\nLoading embedding model...")

    start_time = time.perf_counter()

    model = get_embedding_model()

    load_time = time.perf_counter() - start_time

    embeddings = get_embeddings()

    print(f"Model loaded in: {load_time:.2f} seconds")

    print(
        "Embedding dimensions:",
        model.get_sentence_embedding_dimension()
    )

    documents = load_documents()

    chunks = split_documents(documents)

    print(f"\nOriginal documents: {len(documents)}")

    print(f"Total chunks: {len(chunks)}")

    if not chunks:
        print("No chunks available.")
        return

    texts = [
        chunk.page_content for chunk in chunks
    ]

    start_time = time.perf_counter()

    vectors = embeddings.embed_documents(texts)

    elapsed_time = time.perf_counter() - start_time

    print(f"Generated embeddings: {len(vectors)}")

    print(f"Vector dimensions: {len(vectors[0])}")

    print(f"Embedding time: {elapsed_time:.4f} seconds")

    print("\nFirst embedding preview:")

    print(vectors[0][:10])

    query = "What is Retrieval-Augmented Generation?"

    print(f"\nSearch query: {query}")

    query_vector = embeddings.embed_query(query)

    results = []

    for chunk, vector in zip(chunks, vectors):

        score = cosine_similarity(
            query_vector,
            vector
        )

        results.append((score, chunk))

    results.sort(
        key=lambda item: item[0],
        reverse=True
    )

    print("\nSEMANTIC SIMILARITY RESULTS")

    for rank, (score, chunk) in enumerate(
        results[:3],
        start=1
    ):

        print("\n" + "-" * 60)

        print(f"Rank: {rank}")

        print(f"Similarity: {score:.4f}")

        print(f"Source: {chunk.metadata['source']}")

        print(
            f"Page: {chunk.metadata.get('page', 'N/A')}"
        )

        print(
            f"Chunk ID: {chunk.metadata['chunk_id']}"
        )

        print("\nContent:")

        print(chunk.page_content)

    print("\n" + "=" * 60)
    print("EMBEDDING TEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
