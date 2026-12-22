
import pytest

from langchain_core.documents import Document

from app.rag.vector_store import (
    VectorStore,
    generate_chunk_id
)


@pytest.fixture
def sample_chunks():

    return [
        Document(
            page_content=(
                "Retrieval-Augmented Generation "
                "retrieves relevant information "
                "before generating an answer."
            ),
            metadata={
                "source": "rag.pdf",
                "page": 1,
                "start_index": 0,
                "chunk_id": 1
            }
        ),
        Document(
            page_content=(
                "Machine learning enables computers "
                "to learn patterns from data."
            ),
            metadata={
                "source": "ml.pdf",
                "page": 1,
                "start_index": 0,
                "chunk_id": 2
            }
        ),
        Document(
            page_content=(
                "Pizza is a popular Italian food "
                "made with dough and cheese."
            ),
            metadata={
                "source": "food.txt",
                "start_index": 0,
                "chunk_id": 3
            }
        )
    ]


@pytest.fixture
def vector_store(tmp_path):

    return VectorStore(
        persist_directory=tmp_path / "vector_db",
        collection_name="test_knowledge"
    )


def test_deterministic_chunk_id(sample_chunks):

    chunk = sample_chunks[0]

    first_id = generate_chunk_id(chunk)

    second_id = generate_chunk_id(chunk)

    assert first_id == second_id

    assert len(first_id) == 64


def test_unique_chunk_ids(sample_chunks):

    ids = [
        generate_chunk_id(chunk)
        for chunk in sample_chunks
    ]

    assert len(set(ids)) == len(ids)


def test_empty_collection(vector_store):

    assert vector_store.count() == 0


def test_add_documents(
    vector_store,
    sample_chunks
):

    added = vector_store.add_documents(
        sample_chunks
    )

    assert added == 3

    assert vector_store.count() == 3


def test_duplicate_prevention(
    vector_store,
    sample_chunks
):

    first_added = vector_store.add_documents(
        sample_chunks
    )

    second_added = vector_store.add_documents(
        sample_chunks
    )

    assert first_added == 3

    assert second_added == 0

    assert vector_store.count() == 3


def test_duplicates_in_same_batch(
    vector_store,
    sample_chunks
):

    chunks = [
        sample_chunks[0],
        sample_chunks[0]
    ]

    added = vector_store.add_documents(chunks)

    assert added == 1

    assert vector_store.count() == 1


def test_empty_documents(vector_store):

    assert vector_store.add_documents([]) == 0

    assert vector_store.count() == 0


def test_blank_document(vector_store):

    chunks = [
        Document(page_content="   ")
    ]

    assert vector_store.add_documents(chunks) == 0

    assert vector_store.count() == 0


def test_semantic_search(
    vector_store,
    sample_chunks
):

    vector_store.add_documents(sample_chunks)

    results = vector_store.search(
        "What is Retrieval-Augmented Generation?",
        top_k=1
    )

    assert len(results) == 1

    assert results[0]["metadata"]["source"] == "rag.pdf"


def test_metadata_preservation(
    vector_store,
    sample_chunks
):

    vector_store.add_documents(sample_chunks)

    results = vector_store.search(
        "Retrieval-Augmented Generation",
        top_k=1
    )

    metadata = results[0]["metadata"]

    assert metadata["source"] == "rag.pdf"

    assert metadata["page"] == 1

    assert metadata["chunk_id"] == 1

    assert "embedding_model" in metadata


def test_top_k(
    vector_store,
    sample_chunks
):

    vector_store.add_documents(sample_chunks)

    results = vector_store.search(
        "Artificial intelligence",
        top_k=2
    )

    assert len(results) == 2


def test_top_k_larger_than_collection(
    vector_store,
    sample_chunks
):

    vector_store.add_documents(sample_chunks)

    results = vector_store.search(
        "Machine learning",
        top_k=10
    )

    assert len(results) == 3


def test_empty_collection_search(vector_store):

    results = vector_store.search(
        "Artificial intelligence"
    )

    assert results == []


@pytest.mark.parametrize("query", ["", "   "])
def test_invalid_query(vector_store, query):

    with pytest.raises(ValueError):

        vector_store.search(query)


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k(vector_store, top_k):

    with pytest.raises(ValueError):

        vector_store.search(
            "Artificial intelligence",
            top_k=top_k
        )


def test_distance_order(
    vector_store,
    sample_chunks
):

    vector_store.add_documents(sample_chunks)

    results = vector_store.search(
        "Retrieval-Augmented Generation",
        top_k=3
    )

    distances = [
        result["distance"]
        for result in results
    ]

    assert distances == sorted(distances)


def test_database_persistence(
    tmp_path,
    sample_chunks
):

    database_path = tmp_path / "persistent_db"

    first_store = VectorStore(
        persist_directory=database_path,
        collection_name="persistence_test"
    )

    first_store.add_documents(sample_chunks)

    second_store = VectorStore(
        persist_directory=database_path,
        collection_name="persistence_test"
    )

    assert second_store.count() == 3

    assert second_store.add_documents(
        sample_chunks
    ) == 0

    results = second_store.search(
        "Retrieval-Augmented Generation",
        top_k=1
    )

    assert results[0]["metadata"]["source"] == "rag.pdf"
