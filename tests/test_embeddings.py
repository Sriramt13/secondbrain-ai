import pytest

from app.config import settings

from app.core.embeddings import (
    get_embedding_model,
    get_embeddings,
    cosine_similarity
)


def test_embedding_client_cache():

    assert get_embeddings() is get_embeddings()


def test_embedding_dimension():

    vector = get_embeddings().embed_query(
        "Artificial Intelligence"
    )

    assert len(vector) == settings.EMBEDDING_DIMENSION


def test_multiple_embeddings():

    texts = [
        "Artificial Intelligence",
        "Machine Learning",
        "Vector Database"
    ]

    vectors = get_embeddings().embed_documents(texts)

    assert len(vectors) == len(texts)

    assert all(
        len(vector) == settings.EMBEDDING_DIMENSION
        for vector in vectors
    )


def test_normalized_embedding():

    vector = get_embeddings().embed_query(
        "SecondBrain AI"
    )

    magnitude = sum(
        value ** 2 for value in vector
    ) ** 0.5

    assert magnitude == pytest.approx(
        1.0,
        abs=1e-5
    )


def test_identical_vector_similarity():

    vector = [1.0, 2.0, 3.0]

    score = cosine_similarity(vector, vector)

    assert score == pytest.approx(1.0)


def test_orthogonal_vector_similarity():

    score = cosine_similarity(
        [1.0, 0.0],
        [0.0, 1.0]
    )

    assert score == pytest.approx(0.0)


def test_opposite_vector_similarity():

    score = cosine_similarity(
        [1.0, 0.0],
        [-1.0, 0.0]
    )

    assert score == pytest.approx(-1.0)


def test_semantic_similarity():

    embeddings = get_embeddings()

    query = embeddings.embed_query(
        "How do computers learn from data?"
    )

    related = embeddings.embed_query(
        "Machine learning enables computers "
        "to learn patterns from data."
    )

    unrelated = embeddings.embed_query(
        "I ordered a pizza for dinner."
    )

    related_score = cosine_similarity(
        query,
        related
    )

    unrelated_score = cosine_similarity(
        query,
        unrelated
    )

    assert related_score > unrelated_score


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_query(text):

    with pytest.raises(ValueError):

        get_embeddings().embed_query(text)


def test_empty_documents():

    assert get_embeddings().embed_documents([]) == []


def test_invalid_dimensions():

    with pytest.raises(ValueError):

        cosine_similarity(
            [1.0, 2.0],
            [1.0, 2.0, 3.0]
        )


def test_zero_vector():

    with pytest.raises(ValueError):

        cosine_similarity(
            [0.0, 0.0],
            [1.0, 2.0]
        )