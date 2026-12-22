
import pymupdf

from app.config import settings


def create_sample_pdf():

    settings.DOCUMENTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = (
        settings.DOCUMENTS_DIR / "ai_knowledge.pdf"
    )

    if file_path.exists():
        print(f"PDF already exists: {file_path}")
        return

    pages = [
        (
            "Artificial Intelligence",
            "Artificial Intelligence enables machines to perform "
            "tasks that normally require human intelligence.\n\n"
            "Machine Learning allows systems to learn patterns "
            "from data."
        ),
        (
            "Retrieval-Augmented Generation",
            "RAG retrieves relevant information from external "
            "knowledge sources before generating an answer.\n\n"
            "It helps improve answer grounding and reduce "
            "hallucinations."
        ),
        (
            "SecondBrain AI",
            "SecondBrain AI is a personal knowledge and memory "
            "assistant.\n\n"
            "It uses Qwen2.5, Ollama, LangChain, embeddings "
            "and vector databases to support local document "
            "question answering."
        )
    ]

    with pymupdf.open() as pdf:

        for title, content in pages:

            page = pdf.new_page()

            page.insert_text(
                (72, 72),
                title,
                fontsize=20
            )

            page.insert_textbox(
                pymupdf.Rect(72, 110, 520, 700),
                content,
                fontsize=12
            )

        pdf.save(str(file_path))

    print("Sample PDF created successfully!")
    print(f"Location: {file_path}")
    print(f"Total pages: {len(pages)}")


if __name__ == "__main__":
    create_sample_pdf()
