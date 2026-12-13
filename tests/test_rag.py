import tempfile
from pathlib import Path

from backend.rag_engine import RAGEngine


def test_knowledge_documents_load():
    knowledge = tempfile.TemporaryDirectory()
    path = Path(knowledge.name) / "knowledge.txt"
    path.write_text("SyntaxError: missing colon\n\nNameError: undefined name\n", encoding="utf-8")
    engine = RAGEngine(path, tempfile.mkdtemp(), "test-model")
    documents = engine._load_documents()
    assert len(documents) == 2
    assert documents[0]["document_name"] == "knowledge.txt"


def test_retrieve_queries_chromadb_and_returns_ranked_sources(monkeypatch, tmp_path):
    knowledge_path = tmp_path / "knowledge.txt"
    knowledge_path.write_text(
        "NameError: undefined name\n\nSyntaxError: invalid syntax\n",
        encoding="utf-8",
    )

    def deterministic_embeddings(texts, _model):
        return [
            [1.0, 0.0] if "NameError" in text else [0.0, 1.0]
            for text in texts
        ]

    monkeypatch.setattr("backend.rag_engine.embed_texts", deterministic_embeddings)
    engine = RAGEngine(
        knowledge_path,
        str(tmp_path / "chroma"),
        "test-embedding-model",
    )
    load_documents = engine._load_documents
    load_count = []

    def tracked_load():
        load_count.append(True)
        return load_documents()

    monkeypatch.setattr(engine, "_load_documents", tracked_load)

    sources = engine.retrieve("NameError: undefined name", top_k=1)
    engine.retrieve("NameError undefined name")

    assert len(sources) == 1
    assert sources[0]["document_name"] == "knowledge.txt"
    assert "NameError" in sources[0]["retrieved_content"]
    assert sources[0]["similarity_score"] == 1.0
    assert engine._document_count == 2
    assert len(load_count) == 1


def test_retrieval_never_returns_more_than_three_chunks(monkeypatch, tmp_path):
    knowledge_path = tmp_path / "knowledge.txt"
    knowledge_path.write_text(
        "\n\n".join(f"Entry {index}: Python debugging guidance." for index in range(5)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "backend.rag_engine.embed_texts",
        lambda texts, _model: [[1.0, 0.0] for _ in texts],
    )
    engine = RAGEngine(
        knowledge_path,
        str(tmp_path / "chroma-top-three"),
        "test-top-three-model",
    )

    sources = engine.retrieve("Python debugging", top_k=20)

    assert len(sources) == 3
