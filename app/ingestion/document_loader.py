
from pathlib import Path

import pymupdf
from langchain_core.documents import Document

from app.config import settings


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def load_pdf(file_path: str | Path) -> list[Document]:
    """
    Extract text from a PDF document page by page.
    """

    path = Path(file_path)

    documents = []

    with pymupdf.open(str(path)) as pdf:

        if pdf.needs_pass:
            raise ValueError(
                f"Password-protected PDF: {path.name}"
            )

        total_pages = len(pdf)

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text", sort=True).strip()

            if not text:
                continue

            document = Document(
                page_content=text,
                metadata={
                    "source": path.name,
                    "file_path": str(path.resolve()),
                    "page": page_number,
                    "total_pages": total_pages,
                    "file_type": "pdf"
                }
            )

            documents.append(document)

    return documents


def load_text(file_path: str | Path) -> list[Document]:
    """
    Read content from a plain text document.
    """

    path = Path(file_path)

    text = path.read_text(encoding="utf-8-sig").strip()

    if not text:
        return []

    return [
        Document(
            page_content=text,
            metadata={
                "source": path.name,
                "file_path": str(path.resolve()),
                "file_type": "txt"
            }
        )
    ]


def load_document(file_path: str | Path) -> list[Document]:
    """
    Detect the document type and call the correct loader.
    """

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Document not found: {path}"
        )

    extension = path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(path)

    if extension == ".txt":
        return load_text(path)

    raise ValueError(
        f"Unsupported file type: {extension}"
    )


def load_documents(
    directory: str | Path = settings.DOCUMENTS_DIR
) -> list[Document]:
    """
    Load all supported documents from a directory.
    """

    directory = Path(directory)

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    all_documents = []

    for file_path in sorted(directory.iterdir()):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        documents = load_document(file_path)

        all_documents.extend(documents)

    return all_documents
