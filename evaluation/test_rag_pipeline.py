
import time

from app.core.embeddings import get_embedding_model

from app.rag.pipeline import get_rag_pipeline


def run_test(
    pipeline,
    title,
    question,
    where=None
):

    print("\n" + "=" * 65)

    print(f"TEST: {title}")

    print("=" * 65)

    print(f"Question: {question}")

    result = pipeline.answer(
        question=question,
        where=where
    )

    print(f"\nStatus: {result['status']}")

    print(
        f"Relevant context: "
        f"{result['has_relevant_context']}"
    )

    print(
        f"Retrieved chunks: "
        f"{result['retrieved_count']}"
    )

    print(
        f"Context length: "
        f"{result['context_length']} characters"
    )

    print(
        f"LLM called: "
        f"{result['llm_called']}"
    )

    print("\nGENERATED ANSWER")

    print("-" * 65)

    print(result["answer"])

    print("\nRETRIEVED SOURCES")

    if not result["citations"]:

        print("No sources available.")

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

    print("\nCITATION VALIDATION")

    print(
        f"Used citation IDs: "
        f"{result['used_citation_ids']}"
    )

    print(
        f"Invalid citation IDs: "
        f"{result['invalid_citation_ids']}"
    )

    print(
        f"Citations valid: "
        f"{result['citations_valid']}"
    )

    print("\nPERFORMANCE")

    print(
        f"Retrieval time: "
        f"{result['retrieval_time']:.4f} seconds"
    )

    print(
        f"Generation time: "
        f"{result['generation_time']:.4f} seconds"
    )

    print(
        f"Total time: "
        f"{result['total_time']:.4f} seconds"
    )

    return result


def main():

    print("=" * 65)

    print("SECONDBRAIN AI - END-TO-END RAG TEST")

    print("=" * 65)

    pipeline = get_rag_pipeline()

    count = pipeline.retriever.vector_store.count()

    print(f"\nStored vector records: {count}")

    if count == 0:

        print(
            "Knowledge database is empty. "
            "Run evaluation.test_vector_store first."
        )

        return

    print("\nPreloading embedding model...")

    start = time.perf_counter()

    get_embedding_model()

    print(
        f"Embedding model loading time: "
        f"{time.perf_counter() - start:.4f} seconds"
    )

    # Test 1: RAG question

    run_test(
        pipeline,
        title="Grounded RAG answer",
        question=(
            "What is Retrieval-Augmented Generation?"
        )
    )

    # Test 2: Machine learning question

    run_test(
        pipeline,
        title="Machine learning knowledge",
        question="What is machine learning?"
    )

    # Test 3: Irrelevant question

    run_test(
        pipeline,
        title="Out-of-knowledge question",
        question="How do I cook Italian pizza?"
    )

    # Test 4: Document-specific question

    run_test(
        pipeline,
        title="PDF-specific answer",
        question=(
            "What is Retrieval-Augmented Generation?"
        ),
        where={
            "source": "ai_knowledge.pdf"
        }
    )

    # Test 5: Missing document

    run_test(
        pipeline,
        title="Missing source handling",
        question="What is artificial intelligence?",
        where={
            "source": "unknown_document.pdf"
        }
    )

    print("\n" + "=" * 65)

    print("RAG PIPELINE TEST COMPLETED")

    print("=" * 65)


if __name__ == "__main__":
    main()
