from functools import lru_cache

from langchain_ollama import ChatOllama

from app.config import settings


@lru_cache(maxsize=1)
def get_llm() -> ChatOllama:
    """Create a reusable local LLM client."""

    return ChatOllama(
        model=settings.OLLAMA_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=settings.LLM_TEMPERATURE,
        num_ctx=settings.LLM_CONTEXT_WINDOW,
        num_predict=settings.LLM_MAX_TOKENS,
        keep_alive="10m"
    )


def generate_response(prompt: str) -> str:
    """Generate a response using the local LLM."""

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    llm = get_llm()

    messages = [
        (
            "system",
            "You are SecondBrain AI, a helpful personal "
            "knowledge assistant. Provide direct, accurate "
            "and concise answers. If you are unsure, say so."
        ),
        ("human", prompt)
    ]

    response = llm.invoke(messages)

    content = response.content

    if not isinstance(content, str) or not content.strip():
        print("Response metadata:", response.response_metadata)

        raise RuntimeError(
            "The model returned an empty response."
        )

    return content.strip()