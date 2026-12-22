
import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


class Settings:

    # Application configuration
    APP_NAME = os.getenv(
        "APP_NAME", "SecondBrain AI"
    )

    # Ollama configuration
    OLLAMA_BASE_URL = os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434"
    )

    OLLAMA_MODEL = os.getenv(
        "OLLAMA_MODEL", "qwen2.5:3b"
    )

    # LLM configuration
    LLM_TEMPERATURE = float(
        os.getenv("LLM_TEMPERATURE", "0.2")
    )

    LLM_CONTEXT_WINDOW = int(
        os.getenv("LLM_CONTEXT_WINDOW", "4096")
    )

    LLM_MAX_TOKENS = int(
        os.getenv("LLM_MAX_TOKENS", "512")
    )

    # Text chunking configuration
    CHUNK_SIZE = int(
        os.getenv("CHUNK_SIZE", "300")
    )

    CHUNK_OVERLAP = int(
        os.getenv("CHUNK_OVERLAP", "50")
    )

    # Embedding configuration
    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    EMBEDDING_DEVICE = os.getenv(
        "EMBEDDING_DEVICE", "cpu"
    )

    EMBEDDING_DIMENSION = int(
        os.getenv("EMBEDDING_DIMENSION", "384")
    )

    EMBEDDING_BATCH_SIZE = int(
        os.getenv("EMBEDDING_BATCH_SIZE", "16")
    )

    # Vector database configuration
    VECTOR_COLLECTION_NAME = os.getenv(
        "VECTOR_COLLECTION_NAME",
        "secondbrain_knowledge"
    )

    VECTOR_DISTANCE_METRIC = os.getenv(
        "VECTOR_DISTANCE_METRIC", "cosine"
    )

    # Semantic retrieval configuration
    RETRIEVAL_TOP_K = int(
        os.getenv("RETRIEVAL_TOP_K", "3")
    )

    RETRIEVAL_SIMILARITY_THRESHOLD = float(
        os.getenv(
            "RETRIEVAL_SIMILARITY_THRESHOLD",
            "0.45"
        )
    )

    RETRIEVAL_MAX_CONTEXT_CHARS = int(
        os.getenv(
            "RETRIEVAL_MAX_CONTEXT_CHARS",
            "4000"
        )
    )

    # Storage configuration
    DATA_DIR = BASE_DIR / "data"

    DOCUMENTS_DIR = DATA_DIR / "documents"

    VECTOR_DB_DIR = DATA_DIR / "vector_db"

    MODEL_CACHE_DIR = DATA_DIR / "models"

        # RAG pipeline configuration
    RAG_REQUIRE_CITATIONS = (
        os.getenv(
            "RAG_REQUIRE_CITATIONS",
            "true"
        ).lower() == "true"
    )

    RAG_FALLBACK_MESSAGE = os.getenv(
        "RAG_FALLBACK_MESSAGE",
        "I could not find enough relevant "
        "information in your knowledge base "
        "to answer this question."
    )

        # Query preprocessing configuration
    QUERY_EXPANSION_ENABLED = (
        os.getenv(
            "QUERY_EXPANSION_ENABLED",
            "true"
        ).lower() == "true"
    )


settings = Settings()
