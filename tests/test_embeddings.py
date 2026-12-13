import sys
from types import SimpleNamespace

from backend.embeddings import get_embedding_model


def test_embedding_model_is_reused(monkeypatch):
    created = []

    class FakeModel:
        def __init__(self, model_name):
            created.append(model_name)

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=FakeModel),
    )

    first = get_embedding_model("test-shared-model")
    second = get_embedding_model("test-shared-model")

    assert first is second
    assert created == ["test-shared-model"]
