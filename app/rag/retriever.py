
from functools import lru_cache

from app.config import settings

from app.rag.vector_store import (
    VectorStore,
    get_vector_store
)

from app.rag.query_processor import QueryProcessor


class SemanticRetriever:
    """
    Retrieve relevant knowledge using
    query expansion and semantic search.
    """

    def __init__(
        self,
        vector_store: VectorStore | None = None
    ):

        self.vector_store = (
            vector_store
            if vector_store is not None
            else get_vector_store()
        )

        self.query_processor = QueryProcessor()

    def retrieve(
        self,
        query: str,
        top_k: int = settings.RETRIEVAL_TOP_K,
        similarity_threshold: float = (
            settings.RETRIEVAL_SIMILARITY_THRESHOLD
        ),
        where: dict | None = None,
        enable_expansion: bool = (
            settings.QUERY_EXPANSION_ENABLED
        )
    ) -> list[dict]:

        if not query.strip():
            raise ValueError(
                "Retrieval query cannot be empty."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        if not -1.0 <= similarity_threshold <= 1.0:
            raise ValueError(
                "Similarity threshold must be "
                "between -1 and 1."
            )

        if settings.VECTOR_DISTANCE_METRIC != "cosine":
            raise ValueError(
                "SemanticRetriever requires "
                "cosine distance."
            )

        # Phase 1: Generate search queries

        search_queries = (
            self.query_processor.generate_queries(
                query=query,
                enable_expansion=enable_expansion
            )
        )

        # Phase 2: Search and merge candidates

        merged_candidates = {}

        for search_query in search_queries:

            candidates = self.vector_store.search(
                query=search_query,
                top_k=top_k,
                where=where
            )

            for candidate in candidates:

                similarity = (
                    1.0 - candidate["distance"]
                )

                similarity = max(
                    -1.0,
                    min(1.0, similarity)
                )

                chunk_id = candidate["id"]

                existing = merged_candidates.get(
                    chunk_id
                )

                # Keep the strongest matching result

                if (
                    existing is None
                    or similarity > existing["similarity"]
                ):

                    merged_candidates[chunk_id] = {
                        "id": chunk_id,
                        "content": candidate["content"],
                        "metadata": candidate["metadata"],
                        "distance": candidate["distance"],
                        "similarity": similarity,
                        "matched_query": search_query
                    }

        # Phase 3: Relevance filtering

        relevant_chunks = [
            candidate
            for candidate in merged_candidates.values()
            if candidate["similarity"] >= similarity_threshold
        ]

        # Phase 4: Ranking

        relevant_chunks.sort(
            key=lambda item: item["similarity"],
            reverse=True
        )

        # Phase 5: Final Top-K selection

        return relevant_chunks[:top_k]

    def build_context(
        self,
        chunks: list[dict],
        max_chars: int = (
            settings.RETRIEVAL_MAX_CONTEXT_CHARS
        )
    ) -> dict:

        if max_chars <= 0:
            raise ValueError(
                "Maximum context size must be "
                "greater than zero."
            )

        context_parts = []
        citations = []
        current_length = 0

        for chunk in chunks:

            content = chunk["content"].strip()

            if not content:
                continue

            metadata = chunk["metadata"]

            source = metadata.get(
                "source",
                "Unknown source"
            )

            page = metadata.get("page")

            citation_id = len(citations) + 1

            source_label = source

            if page is not None:

                source_label += f" | Page: {page}"

            block = (
                f"[{citation_id}] "
                f"Source: {source_label}\n"
                f"{content}"
            )

            separator_length = (
                2 if context_parts else 0
            )

            required_length = (
                len(block) + separator_length
            )

            if (
                current_length + required_length
                > max_chars
            ):

                continue

            context_parts.append(block)

            citations.append({
                "citation_id": citation_id,
                "source": source,
                "page": page,
                "chunk_id": metadata.get("chunk_id"),
                "vector_id": chunk["id"],
                "similarity": chunk["similarity"]
            })

            current_length += required_length

        context = "\n\n".join(context_parts)

        return {
            "context": context,
            "citations": citations,
            "context_length": len(context),
            "included_chunks": len(citations)
        }

    def retrieve_context(
        self,
        query: str,
        top_k: int = settings.RETRIEVAL_TOP_K,
        similarity_threshold: float = (
            settings.RETRIEVAL_SIMILARITY_THRESHOLD
        ),
        where: dict | None = None,
        max_chars: int = (
            settings.RETRIEVAL_MAX_CONTEXT_CHARS
        ),
        enable_expansion: bool = (
            settings.QUERY_EXPANSION_ENABLED
        )
    ) -> dict:

        search_queries = (
            self.query_processor.generate_queries(
                query=query,
                enable_expansion=enable_expansion
            )
        )

        chunks = self.retrieve(
            query=query,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            where=where,
            enable_expansion=enable_expansion
        )

        context_result = self.build_context(
            chunks=chunks,
            max_chars=max_chars
        )

        return {
            "query": query,
            "search_queries": search_queries,
            "query_count": len(search_queries),
            "retrieved_chunks": chunks,
            "retrieved_count": len(chunks),
            "has_relevant_context": bool(
                context_result["context"]
            ),
            **context_result
        }


@lru_cache(maxsize=1)
def get_retriever() -> SemanticRetriever:

    return SemanticRetriever()
