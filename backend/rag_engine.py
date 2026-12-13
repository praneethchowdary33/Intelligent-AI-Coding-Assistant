import logging
import math
import re
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set

logger = logging.getLogger(__name__)
_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)
_BM25_K1 = 1.5
_BM25_B = 0.75


class RAGEngine:
    def __init__(self, knowledge_path: Path):
        self.knowledge_path = Path(knowledge_path)
        self._documents: Optional[List[Dict[str, str]]] = None
        self._term_frequencies: List[Counter] = []
        self._document_lengths: List[int] = []
        self._document_frequency: Counter = Counter()
        self._average_document_length = 0.0
        self._initialize_lock = threading.Lock()

    def _initialize(self):
        if self._documents is not None:
            return
        with self._initialize_lock:
            if self._documents is not None:
                return
            started = time.perf_counter()
            try:
                documents = self._load_documents()
                term_frequencies = [
                    Counter(self._tokenize(item["text"])) for item in documents
                ]
                document_frequency = Counter()
                for frequencies in term_frequencies:
                    document_frequency.update(frequencies.keys())
                document_lengths = [
                    sum(frequencies.values()) for frequencies in term_frequencies
                ]
            except Exception as exc:
                logger.exception(
                    "rag.initialize failed duration_ms=%.2f",
                    (time.perf_counter() - started) * 1000,
                )
                raise RuntimeError(
                    f"RAG knowledge base initialization failed: {exc}"
                ) from exc

            self._documents = documents
            self._term_frequencies = term_frequencies
            self._document_lengths = document_lengths
            self._document_frequency = document_frequency
            self._average_document_length = (
                sum(document_lengths) / len(document_lengths)
                if document_lengths
                else 0.0
            )
            logger.info(
                "rag.initialize documents=%d duration_ms=%.2f",
                len(documents),
                (time.perf_counter() - started) * 1000,
            )

    def _load_documents(self) -> List[Dict[str, str]]:
        if not self.knowledge_path.exists():
            raise RuntimeError(f"Knowledge base not found: {self.knowledge_path}")
        text = self.knowledge_path.read_text(encoding="utf-8")
        return [
            {
                "text": block,
                "document_name": self.knowledge_path.name,
            }
            for block in (item.strip() for item in text.split("\n\n"))
            if block
        ]

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return _TOKEN_PATTERN.findall(text.casefold())

    def _score_documents(self, query_terms: Set[str]) -> List[float]:
        document_count = len(self._documents)
        if not document_count:
            return []

        average_length = self._average_document_length or 1.0
        scores = []
        for frequencies, document_length in zip(
            self._term_frequencies, self._document_lengths
        ):
            score = 0.0
            for term in sorted(query_terms):
                term_frequency = frequencies.get(term, 0)
                if not term_frequency:
                    continue
                document_frequency = self._document_frequency[term]
                inverse_document_frequency = math.log(
                    1
                    + (document_count - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                length_normalization = _BM25_K1 * (
                    1
                    - _BM25_B
                    + _BM25_B * document_length / average_length
                )
                score += (
                    inverse_document_frequency
                    * term_frequency
                    * (_BM25_K1 + 1)
                    / (term_frequency + length_normalization)
                )
            scores.append(score)
        return scores

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        if not query or not query.strip():
            return []

        started = time.perf_counter()
        sources = []
        query_terms = set(self._tokenize(query))
        try:
            if not query_terms:
                return []
            self._initialize()
            scores = self._score_documents(query_terms)
            maximum_score = max(scores, default=0.0)
            if maximum_score <= 0:
                return []

            result_limit = min(max(int(top_k), 1), 3)
            ranked_indices = sorted(
                range(len(scores)),
                key=lambda index: (-scores[index], index),
            )[:result_limit]
            for index in ranked_indices:
                score = scores[index]
                if score <= 0:
                    continue
                sources.append(
                    {
                        "document_name": self._documents[index]["document_name"],
                        "retrieved_content": self._documents[index]["text"],
                        "similarity_score": round(score / maximum_score, 4),
                    }
                )
            return sources
        finally:
            logger.info(
                "rag.retrieve query_terms=%d query_chunks=%d duration_ms=%.2f",
                len(query_terms),
                len(sources),
                (time.perf_counter() - started) * 1000,
            )
