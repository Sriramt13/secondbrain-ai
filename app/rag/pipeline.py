from functools import lru_cache
import re
import time

from app.config import settings
from app.core.llm import get_llm
from app.rag.prompts import build_rag_messages
from app.rag.retriever import SemanticRetriever, get_retriever


class RAGPipeline:
    """
    End-to-end Retrieval-Augmented Generation pipeline.
    """

    def __init__(
        self,
        retriever: SemanticRetriever | None = None,
        llm=None,
    ):
        self.retriever = (
            retriever if retriever is not None else get_retriever()
        )
        self.llm = llm

    def _get_llm(self):
        if self.llm is None:
            self.llm = get_llm()
        return self.llm

    def _extract_citation_ids(self, answer: str) -> list[int]:
        """
        Extract unique citation identifiers in order of appearance.
        """
        matches = re.findall(r"\[(\d+)\]", answer)
        return list(dict.fromkeys(int(match) for match in matches))

    def _validate_citations(
        self,
        answer: str,
        citations: list[dict],
    ) -> dict:
        """
        Check whether cited identifiers exist in the retrieved context.
        """
        used_ids = self._extract_citation_ids(answer)
        available_ids = {citation["citation_id"] for citation in citations}

        invalid_ids = [
            citation_id
            for citation_id in used_ids
            if citation_id not in available_ids
        ]

        used_citations = [
            citation
            for citation in citations
            if citation["citation_id"] in used_ids
        ]

        citations_valid = len(invalid_ids) == 0 and (
            bool(used_ids) or not settings.RAG_REQUIRE_CITATIONS
        )

        return {
            "used_citation_ids": used_ids,
            "invalid_citation_ids": invalid_ids,
            "used_citations": used_citations,
            "citations_valid": citations_valid,
        }

    def answer(
        self,
        question: str,
        top_k: int = settings.RETRIEVAL_TOP_K,
        similarity_threshold: float = settings.RETRIEVAL_SIMILARITY_THRESHOLD,
        where: dict | None = None,
    ) -> dict:
        """
        Retrieve knowledge and generate an answer.
        """
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        total_start = time.perf_counter()

        # Phase 1: Retrieve knowledge
        retrieval_start = time.perf_counter()
        retrieval = self.retriever.retrieve_context(
            query=question,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            where=where,
        )
        retrieval_time = time.perf_counter() - retrieval_start

        # Phase 2: Handle missing context
        if not retrieval.get("has_relevant_context"):
            return {
                "question": question,
                "answer": settings.RAG_FALLBACK_MESSAGE,
                "status": "no_context",
                "has_relevant_context": False,
                "retrieved_count": retrieval.get("retrieved_count", 0),
                "context_length": 0,
                "context": "",
                "citations": [],
                "used_citations": [],
                "used_citation_ids": [],
                "invalid_citation_ids": [],
                "citations_valid": None,
                "llm_called": False,
                "retrieval_time": retrieval_time,
                "generation_time": 0.0,
                "total_time": time.perf_counter() - total_start,
            }

        # Phase 3: Construct grounded prompt (Indentation fixed here)
        search_queries = retrieval.get("search_queries", [question])
        interpreted_question = (
            search_queries[-1] if search_queries else question
        )

        messages = build_rag_messages(
            question=question,
            context=retrieval["context"],
            interpreted_question=interpreted_question,
        )

        # Phase 4: Generate answer
        generation_start = time.perf_counter()
        llm = self._get_llm()
        response = llm.invoke(messages)
        generation_time = time.perf_counter() - generation_start

        content = getattr(response, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("The LLM returned an empty response.")

        answer = content.strip()

        # Phase 5: Validate citation identifiers
        citation_result = self._validate_citations(
            answer=answer,
            citations=retrieval.get("citations", []),
        )

        status = (
            "success"
            if citation_result["citations_valid"]
            else "citation_warning"
        )

        # Phase 6: Return structured response
        return {
            "question": question,
            "answer": answer,
            "status": status,
            "has_relevant_context": True,
            "retrieved_count": retrieval["retrieved_count"],
            "context_length": retrieval["context_length"],
            "context": retrieval["context"],
            "citations": retrieval["citations"],
            "llm_called": True,
            "retrieval_time": retrieval_time,
            "generation_time": generation_time,
            "total_time": time.perf_counter() - total_start,
            **citation_result,
        }


@lru_cache(maxsize=1)
def get_rag_pipeline() -> RAGPipeline:
    """
    Return a reusable RAG pipeline.
    """
    return RAGPipeline()
