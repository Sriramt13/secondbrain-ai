
from langchain_core.documents import Document

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from app.config import settings

def get_text_splitter(
    chunk_size: int = settings.CHUNK_SIZE,
    chunk_overlap: int = settings.CHUNK_OVERLAP
) -> RecursiveCharacterTextSplitter:
    """
    Create a recursive character text splitter.
    """

    if chunk_size <= 0:
        raise ValueError(
            "Chunk size must be greater than zero."
        )

    if chunk_overlap < 0:
        raise ValueError(
            "Chunk overlap cannot be negative."
        )

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be smaller than chunk size."
        )

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ],
        add_start_index=True
    )

def split_documents(
    documents: list[Document],
    chunk_size: int = settings.CHUNK_SIZE,
    chunk_overlap: int = settings.CHUNK_OVERLAP
) -> list[Document]:
    """
    Split documents into smaller chunks
    while preserving source metadata.
    """

    splitter = get_text_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    if not documents:
        return []

    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks, start=1):

        chunk.metadata["chunk_id"] = index

        chunk.metadata["chunk_size"] = len(
            chunk.page_content
        )

    return chunks