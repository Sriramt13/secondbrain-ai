
import time

from app.config import settings
from app.core.llm import generate_response


def main():

    print("=" * 55)
    print(f"Welcome to {settings.APP_NAME}")
    print("Personal AI Knowledge & Memory Assistant")
    print("=" * 55)

    print(f"Model: {settings.OLLAMA_MODEL}")
    print("Mode: Local AI")
    print("Type 'exit' to close the application.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("\nGoodbye!")
            break

        if not question:
            print("Please enter a valid question.\n")
            continue

        try:
            print("\nSecondBrain AI is thinking...\n")

            start_time = time.perf_counter()

            response = generate_response(question)

            elapsed_time = time.perf_counter() - start_time

            print(f"SecondBrain AI: {response}")

            print(
                f"\nResponse time: {elapsed_time:.2f} seconds\n"
            )

        except Exception as error:
            print(f"\nError: {error}\n")


if __name__ == "__main__":
    main()
