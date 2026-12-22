
import pytest

from app.rag.query_processor import QueryProcessor


@pytest.fixture
def processor():

    return QueryProcessor()


def test_whitespace_normalization(processor):

    result = processor.normalize(
        "   What    is    AIML?   "
    )

    assert result == "What is AIML?"


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query(processor, query):

    with pytest.raises(ValueError):

        processor.normalize(query)


@pytest.mark.parametrize(
    "original, expected",
    [
        (
            "What is AIML?",
            "What is Artificial Intelligence and Machine Learning?"
        ),
        (
            "what is aiml?",
            "what is Artificial Intelligence and Machine Learning?"
        ),
        (
            "Explain AI",
            "Explain Artificial Intelligence"
        ),
        (
            "Explain ML",
            "Explain Machine Learning"
        ),
        (
            "Explain RAG",
            "Explain Retrieval-Augmented Generation"
        ),
        (
            "Explain DBMS",
            "Explain Database Management System"
        ),
        (
            "Explain NLP",
            "Explain Natural Language Processing"
        )
    ]
)
def test_acronym_expansion(
    processor,
    original,
    expected
):

    assert (
        processor.expand_acronyms(original)
        == expected
    )


def test_unknown_acronym(processor):

    assert (
        processor.expand_acronyms("Explain XYZ")
        == "Explain XYZ"
    )


def test_word_boundary(processor):

    assert (
        processor.expand_acronyms("Send an email")
        == "Send an email"
    )


def test_lowercase_word_preserved(processor):

    assert (
        processor.expand_acronyms("A ram is an animal")
        == "A ram is an animal"
    )


def test_multiple_acronyms(processor):

    assert (
        processor.expand_acronyms("AI and ML")
        == "Artificial Intelligence and Machine Learning"
    )


def test_original_query_preserved(processor):

    queries = processor.generate_queries(
        "What is AIML?",
        enable_expansion=True
    )

    assert queries[0] == "What is AIML?"

    assert len(queries) == 2


def test_no_duplicate_queries(processor):

    queries = processor.generate_queries(
        "How do I cook pizza?",
        enable_expansion=True
    )

    assert len(queries) == 1


def test_disabled_expansion(processor):

    queries = processor.generate_queries(
        "What is AIML?",
        enable_expansion=False
    )

    assert queries == ["What is AIML?"]


def test_query_expansion_preserves_punctuation(
    processor
):

    assert (
        processor.expand_acronyms("AI, ML?")
        == "Artificial Intelligence, Machine Learning?"
    )
