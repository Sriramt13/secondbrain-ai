
from app.config import settings

from app.core.embeddings import get_embedding_model

from app.rag.pipeline import get_rag_pipeline


def main():

    print("=" * 65)

    print(f"{settings.APP_NAME} - Knowledge Assistant")

    print("=" * 65)

    pipeline = get_rag_pipeline()

    count = pipeline.retriever.vector_store.count()

    print(f"\nKnowledge records: {count}")

    if count == 0:

        print("Please index your documents first.")

        return

    print("Loading embedding model...")

    get_embedding_model()

    print("\nKnowledge assistant is ready.")

    print("Type 'exit' or 'quit' to stop.\n")

    while True:

        try:

            question = input(
                "You: "
            ).strip()

            if question.lower() in {
                "exit",
                "quit"
            }:

                print("\nGoodbye!")

                break

            if not question:

                print("Please enter a question.\n")

                continue

            result = pipeline.answer(question)

            print(
                f"\nSecondBrain AI:\n"
                f"{result['answer']}"
            )

            if result["used_citations"]:

                print("\nCited sources:")

                for citation in result["used_citations"]:

                    page = citation["page"]

                    page_label = (
                        f" - Page {page}"
                        if page is not None
                        else ""
                    )

                    print(
                        f"[{citation['citation_id']}] "
                        f"{citation['source']}"
                        f"{page_label}"
                    )

            if result["status"] == "citation_warning":

                print(
                    "\nWarning: The generated answer "
                    "contains missing or invalid "
                    "citation identifiers."
                )

            print(
                f"\nResponse time: "
                f"{result['total_time']:.2f} seconds"
            )

            print("-" * 65)

        except KeyboardInterrupt:

            print("\nGoodbye!")

            break

        except Exception as error:

            print(f"\nError: {error}\n")


if __name__ == "__main__":

    main()
