
import pytest

from app.config import settings
from app.core.llm import get_llm, generate_response


def test_model_configuration():
    """Verify that the correct model is configured."""

    assert settings.OLLAMA_MODEL == "qwen2.5:3b"


def test_llm_initialization():
    """Verify that the LLM client is initialized."""

    llm = get_llm()

    assert llm is not None
    assert llm.model == settings.OLLAMA_MODEL


def test_llm_cache():
    """Verify that the same LLM client is reused."""

    first_llm = get_llm()
    second_llm = get_llm()

    assert first_llm is second_llm


@pytest.mark.parametrize("prompt", ["", "   ", "\n"])
def test_empty_prompt(prompt):
    """Verify that invalid prompts are rejected."""

    with pytest.raises(ValueError):
        generate_response(prompt)


def test_generate_response():
    """Verify real response generation through Ollama."""

    response = generate_response(
        "Say hello in one short sentence."
    )

    assert isinstance(response, str)
    assert len(response.strip()) > 0
