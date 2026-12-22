
import pytest

from langchain_core.documents import Document

from app.ingestion.text_splitter import (
    get_text_splitter,
    split_documents
)

def test_split_documents():

    documents = [
        Document(
            page_content="Artificial Intelligence. " * 100
        )
    ]

    chunks = split_documents(
        documents,
        chunk_size=100,
        chunk_overlap=20
    )

    assert len(chunks) > 1

def test_chunk_size_limit():

    documents = [
        Document(
            page_content="Machine Learning. " * 100
        )
    ]

    chunks = split_documents(
        documents,
        chunk_size=100,
        chunk_overlap=20
    )

    assert all(
        len(chunk.page_content) <= 100
        for chunk in chunks
    )

def test_metadata_preservation():

    documents = [
        Document(
            page_content="SecondBrain AI. " * 50,
            metadata={
                "source": "sample.pdf",
                "page": 2
            }
        )
    ]

    chunks = split_documents(
        documents,
        chunk_size=100,
        chunk_overlap=20
    )

    for chunk in chunks:

        assert chunk.metadata["source"] == "sample.pdf"

        assert chunk.metadata["page"] == 2

def test_chunk_metadata():

    documents = [
        Document(
            page_content="Vector database. " * 50
        )
    ]

    chunks = split_documents(
        documents,
        chunk_size=100,
        chunk_overlap=20
    )

    for index, chunk in enumerate(chunks, start=1):

        assert chunk.metadata["chunk_id"] == index

        assert chunk.metadata["chunk_size"] == len(
            chunk.page_content
        )

        assert chunk.metadata["start_index"] >= 0

def test_empty_documents():

    assert split_documents([]) == []

@pytest.mark.parametrize(
    "chunk_size, chunk_overlap",
    [
        (0, 0),
        (-100, 20),
        (100, -10),
        (100, 100),
        (100, 150)
    ]
)
def test_invalid_chunk_configuration(
    chunk_size,
    chunk_overlap
):

    with pytest.raises(ValueError):

        get_text_splitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

def test_chunk_overlap():

    text = "abcdefghijklmnopqrstuvwxyz" * 10

    documents = [
        Document(page_content=text)
    ]

    chunks = split_documents(
        documents,
        chunk_size=50,
        chunk_overlap=10
    )

    assert len(chunks) > 1

    assert (
        chunks[0].page_content[-10:]
        == chunks[1].page_content[:10]
    )