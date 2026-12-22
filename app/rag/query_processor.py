
import re

from app.config import settings


ACRONYM_MAP = {
    # Artificial intelligence
    "AIML": "Artificial Intelligence and Machine Learning",
    "AI": "Artificial Intelligence",
    "ML": "Machine Learning",
    "DL": "Deep Learning",
    "NLP": "Natural Language Processing",
    "LLM": "Large Language Model",
    "LLMS": "Large Language Models",
    "RAG": "Retrieval-Augmented Generation",
    "CNN": "Convolutional Neural Network",
    "RNN": "Recurrent Neural Network",
    "ANN": "Artificial Neural Network",
    "RL": "Reinforcement Learning",

    # Databases
    "DBMS": "Database Management System",
    "RDBMS": "Relational Database Management System",
    "SQL": "Structured Query Language",

    # Software engineering
    "OOP": "Object-Oriented Programming",
    "DSA": "Data Structures and Algorithms",
    "API": "Application Programming Interface",
    "REST": "Representational State Transfer",
    "SDLC": "Software Development Life Cycle",
    "OS": "Operating System",
    "CRUD": "Create Read Update Delete",

    # Computer networks
    "TCP": "Transmission Control Protocol",
    "UDP": "User Datagram Protocol",
    "HTTP": "Hypertext Transfer Protocol",
    "HTTPS": "Hypertext Transfer Protocol Secure",
    "DNS": "Domain Name System",
    "LAN": "Local Area Network",
    "WAN": "Wide Area Network",

    # Hardware
    "CPU": "Central Processing Unit",
    "GPU": "Graphics Processing Unit",
    "RAM": "Random Access Memory",
    "ROM": "Read Only Memory",

    # Cloud computing
    "SAAS": "Software as a Service",
    "PAAS": "Platform as a Service",
    "IAAS": "Infrastructure as a Service"
}


class QueryProcessor:
    """
    Normalize and expand user queries
    before semantic retrieval.
    """

    def normalize(self, query: str) -> str:

        if not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

        # Remove unnecessary whitespace
        normalized = re.sub(
            r"\s+",
            " ",
            query.strip()
        )

        return normalized

    def expand_acronyms(self, query: str) -> str:

        normalized = self.normalize(query)

        # Match complete words only
        pattern = r"\b[A-Za-z]+\b"

        def replace_match(match):

            word = match.group(0)

            # Expand uppercase acronyms and
            # the common lowercase form "aiml".
            if word.isupper() or word.lower() == "aiml":

                return ACRONYM_MAP.get(
                    word.upper(),
                    word
                )

            return word

        expanded = re.sub(
            pattern,
            replace_match,
            normalized
        )

        return expanded

    def generate_queries(
        self,
        query: str,
        enable_expansion: bool = (
            settings.QUERY_EXPANSION_ENABLED
        )
    ) -> list[str]:

        original = self.normalize(query)

        queries = [original]

        if enable_expansion:

            expanded = self.expand_acronyms(
                original
            )

            if expanded != original:

                queries.append(expanded)

        return queries
