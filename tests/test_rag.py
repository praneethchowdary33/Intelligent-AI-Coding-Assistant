import builtins

import pytest

from backend.rag_engine import RAGEngine


def test_knowledge_documents_load_as_paragraph_chunks(tmp_path):
    knowledge_path = tmp_path / "knowledge.txt"
    knowledge_path.write_text(
        "SyntaxError: missing colon\n\nNameError: undefined name\n",
        encoding="utf-8",
    )

    documents = RAGEngine(knowledge_path)._load_documents()

    assert len(documents) == 2
    assert documents[0]["document_name"] == "knowledge.txt"
    assert documents[1]["text"] == "NameError: undefined name"


def test_bm25_retrieves_the_most_relevant_python_guidance(tmp_path):
    knowledge_path = tmp_path / "knowledge.txt"
    knowledge_path.write_text(
        "NameError: an undefined variable name may be misspelled. "
        "Define the variable before using it.\n\n"
        "An undefined variable may indicate that the name is not defined.\n\n"
        "SyntaxError: invalid Python syntax may be caused by a missing colon.\n\n"
        "IndexError: a sequence index is outside the available range.",
        encoding="utf-8",
    )

    sources = RAGEngine(knowledge_path).retrieve(
        "NameError undefined variable misspelled", top_k=2
    )

    assert len(sources) == 2
    assert "NameError" in sources[0]["retrieved_content"]
    assert sources[0]["similarity_score"] == 1.0
    assert all(0 <= source["similarity_score"] <= 1 for source in sources)
    assert sources[0]["similarity_score"] >= sources[1]["similarity_score"]


def test_retrieval_is_lazy_cached_and_limited_to_three_chunks(monkeypatch, tmp_path):
    knowledge_path = tmp_path / "knowledge.txt"
    knowledge_path.write_text(
        "\n\n".join(f"Python debugging guidance item {index}" for index in range(5)),
        encoding="utf-8",
    )
    engine = RAGEngine(knowledge_path)
    load_documents = engine._load_documents
    load_count = []

    def tracked_load():
        load_count.append(True)
        return load_documents()

    monkeypatch.setattr(engine, "_load_documents", tracked_load)

    assert engine._documents is None
    sources = engine.retrieve("Python debugging guidance", top_k=20)
    engine.retrieve("Python debugging guidance")

    assert len(sources) == 3
    assert len(load_count) == 1
    assert engine._documents is not None


def test_retrieval_returns_no_sources_for_empty_or_unmatched_queries(tmp_path):
    knowledge_path = tmp_path / "knowledge.txt"
    knowledge_path.write_text("Python syntax checking guidance.", encoding="utf-8")
    engine = RAGEngine(knowledge_path)

    assert engine.retrieve("  ") == []
    assert engine._documents is None
    assert engine.retrieve("unrelatedword") == []


def test_retrieval_does_not_import_heavy_ml_or_vector_store_packages(
    monkeypatch, tmp_path
):
    knowledge_path = tmp_path / "knowledge.txt"
    knowledge_path.write_text("Python NameError undefined name.", encoding="utf-8")
    original_import = builtins.__import__
    forbidden_roots = {"chromadb", "sentence_transformers", "torch"}

    def guarded_import(name, *args, **kwargs):
        if name.split(".", 1)[0] in forbidden_roots:
            raise AssertionError(f"Unexpected heavy dependency import: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    sources = RAGEngine(knowledge_path).retrieve("Python NameError undefined")

    assert len(sources) == 1


def test_missing_knowledge_base_is_reported(tmp_path):
    with pytest.raises(RuntimeError, match="Knowledge base not found"):
        RAGEngine(tmp_path / "missing.txt").retrieve("Python error guidance")
