
import hashlib
import json

from pathlib import Path
from functools import lru_cache

import chromadb

from langchain_core.documents import Document

from app.config import settings
from app.core.embeddings import get_embeddings


def generate_chunk_id(chunk: Document) -> str:
    """
    Generate a deterministic identifier for a chunk.
    """

    payload = {
        "source": chunk.metadata.get("source", ""),
        "file_path": chunk.metadata.get("file_path", ""),
        "page": chunk.metadata.get("page", 0),
        "start_index": chunk.metadata.get("start_index", 0),
        "content": chunk.page_content
    }

    identity = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()


class VectorStore:
    """
    Persistent ChromaDB vector storage.
    """

    def __init__(
        self,
        persist_directory: str | Path = settings.VECTOR_DB_DIR,
        collection_name: str = settings.VECTOR_COLLECTION_NAME
    ):

        self.persist_directory = Path(
            persist_directory
        )

        self.persist_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        self.collection = (
            self.client.get_or_create_collection(
                name=collection_name,
                embedding_function=None,
                metadata={
                    "embedding_model": settings.EMBEDDING_MODEL
                },
                configuration={
                    "hnsw": {
                        "space": settings.VECTOR_DISTANCE_METRIC
                    }
                }
            )
        )

        self.embeddings = get_embeddings()

    def add_documents(
        self,
        chunks: list[Document]
    ) -> int:
        """
        Store new document chunks without duplicates.
        """

        if not chunks:
            return 0

        unique_chunks = {
            generate_chunk_id(chunk): chunk
            for chunk in chunks
            if chunk.page_content.strip()
        }

        if not unique_chunks:
            return 0

        existing = self.collection.get(
            ids=list(unique_chunks.keys()),
            include=[]
        )

        existing_ids = set(existing["ids"])

        new_chunks = {
            chunk_id: chunk
            for chunk_id, chunk in unique_chunks.items()
            if chunk_id not in existing_ids
        }

        if not new_chunks:
            return 0

        ids = list(new_chunks.keys())

        documents = [
            chunk.page_content
            for chunk in new_chunks.values()
        ]

        metadatas = []

        for chunk in new_chunks.values():

            metadata = {
                key: value
                for key, value in chunk.metadata.items()
                if isinstance(
                    value,
                    (str, int, float, bool)
                )
            }

            metadata["embedding_model"] = (
                settings.EMBEDDING_MODEL
            )

            metadatas.append(metadata)

        vectors = self.embeddings.embed_documents(
            documents
        )

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=vectors,
            metadatas=metadatas
        )

        return len(ids)

    def count(self) -> int:
        """
        Return the number of stored vector records.
        """

        return self.collection.count()

    
    def search(
        self,
        query: str,
        top_k: int = settings.RETRIEVAL_TOP_K,
        where: dict | None = None
    ) -> list[dict]:
        """
        Retrieve nearest document chunks with
        optional metadata filtering.
        """

        if not query.strip():
            raise ValueError(
                "Search query cannot be empty."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        total_documents = self.count()

        if total_documents == 0:
            return []

        if where:

            filtered = self.collection.get(
                where=where,
                include=[]
            )

            total_documents = len(
                filtered["ids"]
            )

            if total_documents == 0:
                return []

        query_vector = (
            self.embeddings.embed_query(query)
        )

        query_parameters = {
            "query_embeddings": [query_vector],
            "n_results": min(
                top_k,
                total_documents
            ),
            "include": [
                "documents",
                "metadatas",
                "distances"
            ]
        }

        if where:
            query_parameters["where"] = where

        results = self.collection.query(
            **query_parameters
        )

        matches = []

        for index, chunk_id in enumerate(
            results["ids"][0]
        ):

            matches.append({
                "id": chunk_id,
                "content": results["documents"][0][index],
                "metadata": results["metadatas"][0][index],
                "distance": float(
                    results["distances"][0][index]
                )
            })

        return matches



@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """
    Return a reusable vector store instance.
    """

    return VectorStore()
