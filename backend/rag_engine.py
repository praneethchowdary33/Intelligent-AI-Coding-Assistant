import logging
import threading
import time
from pathlib import Path
from typing import List, Dict

from .embeddings import embed_texts, get_embedding_model

logger = logging.getLogger(__name__)


class RAGEngine:
    def __init__(self, knowledge_path: Path, persist_dir: str, embedding_model: str):
        self.knowledge_path = Path(knowledge_path)
        self.persist_dir = persist_dir
        self.embedding_model = embedding_model
        self._client = None
        self._collection = None
        self._document_count = 0
        self._initialize_lock = threading.Lock()

    def _initialize(self):
        if self._collection is not None:
            return
        with self._initialize_lock:
            if self._collection is not None:
                return
            started = time.perf_counter()
            try:
                import chromadb

                client = chromadb.PersistentClient(path=self.persist_dir)
                collection = client.get_or_create_collection(
                    name="python_debugging_knowledge",
                    metadata={"hnsw:space": "cosine"},
                )
                document_count = collection.count()
                if document_count == 0:
                    documents = self._load_documents()
                    if documents:
                        embeddings = embed_texts(
                            [item["text"] for item in documents], self.embedding_model
                        )
                        collection.add(
                            ids=[item["id"] for item in documents],
                            embeddings=embeddings,
                            documents=[item["text"] for item in documents],
                            metadatas=[
                                {"document_name": item["document_name"]}
                                for item in documents
                            ],
                        )
                        document_count = len(documents)
                self._client = client
                self._collection = collection
                self._document_count = document_count
                logger.info(
                    "rag.initialize documents=%d duration_ms=%.2f",
                    document_count,
                    (time.perf_counter() - started) * 1000,
                )
            except Exception as exc:
                logger.exception(
                    "rag.initialize failed duration_ms=%.2f",
                    (time.perf_counter() - started) * 1000,
                )
                raise RuntimeError(
                    "RAG engine initialization failed. "
                    f"ChromaDB or the embedding model is unavailable: {exc}"
                ) from exc

    def warm_up(self):
        """Load the embedding model and initialize the persistent collection."""
        started = time.perf_counter()
        get_embedding_model(self.embedding_model)
        self._initialize()
        logger.info(
            "rag.warm_up duration_ms=%.2f",
            (time.perf_counter() - started) * 1000,
        )

    def _load_documents(self) -> List[dict]:
        if not self.knowledge_path.exists():
            raise RuntimeError(
                f"Knowledge base not found: {self.knowledge_path}"
            )
        text = self.knowledge_path.read_text(encoding="utf-8")
        entries = []
        for index, block in enumerate(
            [item.strip() for item in text.split("\n\n") if item.strip()], 1
        ):
            entries.append(
                {
                    "id": f"python_errors_{index}",
                    "text": block,
                    "document_name": self.knowledge_path.name,
                }
            )
        return entries

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        if not query or not query.strip():
            return []
        started = time.perf_counter()
        sources = []
        try:
            self._initialize()
            top_k = min(max(1, top_k), 3)
            query_embedding = embed_texts([query], self.embedding_model)[0]
            result = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, self._document_count),
            )
            documents = result.get("documents", [[]])[0]
            metadatas = result.get("metadatas", [[]])[0]
            distances = result.get("distances", [[]])[0]
            for document, metadata, distance in zip(documents, metadatas, distances):
                similarity = round(max(0.0, 1.0 - float(distance)), 4)
                sources.append(
                    {
                        "document_name": metadata.get(
                            "document_name", self.knowledge_path.name
                        ),
                        "retrieved_content": document,
                        "similarity_score": similarity,
                    }
                )
            return sources
        finally:
            logger.info(
                "rag.retrieve query_chunks=%d duration_ms=%.2f",
                len(sources),
                (time.perf_counter() - started) * 1000,
            )
