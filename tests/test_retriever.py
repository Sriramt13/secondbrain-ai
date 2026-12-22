
from unittest.mock import Mock

import pytest

from app.rag.retriever import SemanticRetriever


def make_candidate(
    chunk_id,
    similarity
):

    return {
        "id": chunk_id,
        "content": "Sample document content.",
        "metadata": {
            "source": "sample.txt"
        },
        "distance": 1 - similarity
    }


@pytest.fixture
def mock_store():

    store = Mock()

    store.search.side_effect = [
        [
            make_candidate("chunk_1", 0.30),
            make_candidate("chunk_2", 0.50)
        ],
        [
            make_candidate("chunk_1", 0.80),
            make_candidate("chunk_3", 0.70)
        ]
    ]

    return store


@pytest.fixture
def retriever(mock_store):

    return SemanticRetriever(
        vector_store=mock_store
    )


def test_multi_query_search(
    retriever,
    mock_store
):

    retriever.retrieve(
        "What is AIML?",
        enable_expansion=True
    )

    assert mock_store.search.call_count == 2


def test_duplicate_result_merging(retriever):

    results = retriever.retrieve(
        "What is AIML?",
        enable_expansion=True
    )

    ids = [
        result["id"]
        for result in results
    ]

    assert len(ids) == len(set(ids))

    assert len(ids) == 3


def test_highest_similarity_preserved(retriever):

    results = retriever.retrieve(
        "What is AIML?",
        enable_expansion=True
    )

    assert results[0]["id"] == "chunk_1"

    assert results[0]["similarity"] == (
        pytest.approx(0.80)
    )


def test_relevance_filtering(retriever):

    results = retriever.retrieve(
        "What is AIML?",
        similarity_threshold=0.75,
        enable_expansion=True
    )

    assert len(results) == 1

    assert results[0]["id"] == "chunk_1"


def test_final_top_k(retriever):

    results = retriever.retrieve(
        "What is AIML?",
        top_k=2,
        enable_expansion=True
    )

    assert len(results) == 2


def test_metadata_filter_forwarding(
    retriever,
    mock_store
):

    metadata_filter = {
        "source": "sample.txt"
    }

    retriever.retrieve(
        "What is AIML?",
        where=metadata_filter,
        enable_expansion=True
    )

    for call in mock_store.search.call_args_list:

        assert call.kwargs["where"] == (
            metadata_filter
        )


def test_single_query_when_disabled(
    retriever,
    mock_store
):

    retriever.retrieve(
        "What is AIML?",
        enable_expansion=False
    )

    assert mock_store.search.call_count == 1


def test_matched_query_tracking(retriever):

    results = retriever.retrieve(
        "What is AIML?",
        enable_expansion=True
    )

    assert results[0]["matched_query"] == (
        "What is Artificial Intelligence and Machine Learning?"
    )


def test_context_query_information(retriever):

    result = retriever.retrieve_context(
        "What is AIML?",
        enable_expansion=True
    )

    assert result["query_count"] == 2

    assert result["has_relevant_context"] is True

    assert len(result["citations"]) == 3


def test_no_relevant_context(retriever):

    result = retriever.retrieve_context(
        "What is AIML?",
        similarity_threshold=0.95,
        enable_expansion=True
    )

    assert result["retrieved_count"] == 0

    assert result["context"] == ""

    assert result["has_relevant_context"] is False
