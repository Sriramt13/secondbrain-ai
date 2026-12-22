
from functools import lru_cache

import numpy as np

from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

from app.config import settings


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """
    Load and cache the local embedding model.
    """

    settings.MODEL_CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model = SentenceTransformer(
        settings.EMBEDDING_MODEL,
        device=settings.EMBEDDING_DEVICE,
        cache_folder=str(settings.MODEL_CACHE_DIR)
    )

    dimension = model.get_embedding_dimension()

    if dimension != settings.EMBEDDING_DIMENSION:
        raise RuntimeError(
            f"Unexpected embedding dimension: {dimension}"
        )

    return model


class LocalEmbeddings(Embeddings):
    """
    LangChain-compatible local embedding implementation.
    """

    def embed_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError(
                "Embedding text cannot be empty."
            )

        model = get_embedding_model()

        vectors = model.encode(
            texts,
            batch_size=settings.EMBEDDING_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        return vectors.tolist()

    def embed_query(
        self,
        text: str
    ) -> list[float]:

        if not text.strip():
            raise ValueError(
                "Embedding query cannot be empty."
            )

        return self.embed_documents([text])[0]


@lru_cache(maxsize=1)
def get_embeddings() -> LocalEmbeddings:
    """
    Return a reusable embedding client.
    """

    return LocalEmbeddings()


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float]
) -> float:
    """
    Calculate cosine similarity between two vectors.
    """

    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Vectors must be one-dimensional.")

    if a.shape != b.shape:
        raise ValueError(
            "Vectors must have the same dimensions."
        )

    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator == 0:
        raise ValueError(
            "Cannot compare zero-length vectors."
        )

    similarity = np.dot(a, b) / denominator

    return float(np.clip(similarity, -1.0, 1.0))
