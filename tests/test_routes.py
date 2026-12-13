import json
import pytest
from unittest.mock import Mock

from app import create_app
from backend.debugger import Debugger
from config import Config


class TestConfig(Config):
    TESTING = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    GEMINI_API_KEY = "test-key"


@pytest.fixture
def client():
    app = create_app(TestConfig)
    with app.test_client() as test_client:
        yield test_client


def test_dashboard(client):
    response = client.get("/dashboard")
    assert response.status_code == 200
    assert b'id="detectedIssues"' in response.data
    assert (
        b"<title>Dashboard - Intelligent AI Coding Assistant</title>"
        in response.data
    )
    assert b"LLM &amp; RAG POWERED CODING ASSISTANT" in response.data
    assert b"AI Code Generator" in response.data
    assert b"AI Code Debugger" in response.data
    assert b"AI Code Explainer" in response.data
    assert b"AI Code Doctor" not in response.data


def test_app_startup_does_not_initialize_rag_index(client):
    assert client.application.extensions["rag_engine"]._documents is None


def test_history_empty(client):
    response = client.get("/api/history")
    assert response.status_code == 200
    assert response.get_json() == []


def test_invalid_analyze(client):
    response = client.post("/api/analyze", json={})
    assert response.status_code == 400


def test_invalid_upload(client):
    response = client.post("/api/upload", data={}, content_type="multipart/form-data")
    assert response.status_code == 400


def test_history_delete_missing(client):
    response = client.delete("/api/history/999")
    assert response.status_code == 404


def test_analyze_api_calls_rag_and_returns_analysis(client):
    app = client.application
    rag = Mock()
    rag.retrieve.return_value = [
        {
            "document_name": "python_errors.txt",
            "retrieved_content": "NameError means a referenced name is undefined.",
            "similarity_score": 0.91,
        }
    ]
    debugger = Mock()
    debugger.analyze.return_value = {
        "error_type": "None",
        "error_line": None,
        "error_message": "",
        "severity": "low",
        "root_cause": "The function references c, which is not defined.",
        "corrected_code": "def add_numbers(a, b):\n    return a + b",
        "explanation": "Use the parameter b instead of c.",
        "debugging_steps": ["Check names used in the expression."],
        "best_practices": ["Use descriptive variable names."],
    }
    app.extensions["rag_engine"] = rag
    app.extensions["debugger"] = debugger

    response = client.post(
        "/api/analyze",
        json={
            "code": (
                "def add_numbers(a, b):\n"
                "    result = a + c\n"
                "    return result\n"
                "print(add_numbers(10, 20))\n"
            )
        },
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["result"]["error_type"] == "NameError"
    assert payload["result"]["error_line"] == 2
    assert payload["result"]["error_message"] == "Name 'c' is not defined."
    assert set(payload["performance"]) == {
        "static_analysis_ms",
        "rag_retrieval_ms",
        "gemini_response_ms",
        "total_ms",
    }
    assert payload["sources"][0]["document_name"] == "python_errors.txt"
    rag.retrieve.assert_called_once()
    assert "NameError" in rag.retrieve.call_args.args[0]
    debugger.analyze.assert_called_once()
    history = client.get("/api/history").get_json()
    assert history[0]["error_type"] == "NameError"


def test_analyze_api_returns_all_requested_example_findings(client, monkeypatch):
    source = "for i in rnge(1, 101):\nif i % 2 == 0\nprint(i)"
    response_data = {
        "error_type": "SyntaxError",
        "error_line": 2,
        "error_message": "Expected a colon.",
        "severity": "high",
        "root_cause": "There are multiple issues in the source.",
        "corrected_code": source,
        "explanation": "Correct the function name and condition syntax.",
        "debugging_steps": [],
        "best_practices": [],
    }

    class FakeModels:
        def generate_content(self, **_kwargs):
            return type("Response", (), {"text": json.dumps(response_data)})()

    class FakeClient:
        def __init__(self, **_kwargs):
            self.models = FakeModels()

    monkeypatch.setattr("backend.debugger.genai.Client", FakeClient)
    rag = Mock()
    rag.retrieve.return_value = []
    client.application.extensions["rag_engine"] = rag
    client.application.extensions["debugger"] = Debugger("test-key", "test-model")

    response = client.post("/api/analyze", json={"code": source})

    assert response.status_code == 200
    result = response.get_json()["result"]
    assert len(result["issues"]) == 2
    typo = next(issue for issue in result["issues"] if issue["replacement"] == "range")
    missing_colon = next(
        issue for issue in result["issues"] if issue["fix_kind"] == "missing_colon"
    )
    assert typo["line"] == 1
    assert missing_colon["line"] == 2
    assert "range(1, 101)" in result["corrected_code"]
    assert "if i % 2 == 0:" in result["corrected_code"]


def test_gemini_failure_is_returned_as_json(client):
    client.application.extensions["rag_engine"] = Mock(return_value=None)
    client.application.extensions["rag_engine"].retrieve.return_value = []
    debugger = Mock()
    debugger.analyze.side_effect = RuntimeError(
        "GEMINI_API_KEY is missing. Set it in a local .env file."
    )
    client.application.extensions["debugger"] = debugger

    response = client.post("/api/analyze", json={"code": "print('hello')"})

    assert response.status_code == 502
    assert response.get_json() == {
        "error": "GEMINI_API_KEY is missing. Set it in a local .env file.",
        "stage": "gemini",
    }


def test_analyze_stream_reports_real_pipeline_stages(client):
    rag = Mock()
    rag.retrieve.return_value = [
        {
            "document_name": "python_errors.txt",
            "retrieved_content": "NameError guidance.",
            "similarity_score": 0.9,
        }
    ]
    debugger = Mock()
    debugger.analyze.return_value = {
        "error_type": "NameError",
        "error_line": 1,
        "error_message": "name is undefined",
        "severity": "high",
        "root_cause": "An undefined name is referenced.",
        "corrected_code": "print('fixed')",
        "explanation": "Define the name before using it.",
        "debugging_steps": [],
        "best_practices": [],
    }
    client.application.extensions["rag_engine"] = rag
    client.application.extensions["debugger"] = debugger

    response = client.post(
        "/api/analyze",
        json={"code": "print(unknown_name)"},
        headers={"Accept": "text/event-stream"},
    )
    body = response.get_data(as_text=True)

    assert response.mimetype == "text/event-stream"
    assert body.index("Analyzing Python code...") < body.index(
        "Searching debugging knowledge..."
    ) < body.index("Generating AI solution...")
    assert "event: result" in body
    assert '"error_type": "NameError"' in body


def test_analyze_stream_returns_gemini_failure_event(client):
    client.application.extensions["rag_engine"] = Mock()
    client.application.extensions["rag_engine"].retrieve.return_value = []
    debugger = Mock()
    debugger.analyze.side_effect = RuntimeError("Gemini quota exceeded.")
    client.application.extensions["debugger"] = debugger

    response = client.post(
        "/api/analyze",
        json={"code": "print('hello')"},
        headers={"Accept": "text/event-stream"},
    )
    body = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "event: error" in body
    assert '"stage": "gemini"' in body
    assert "Gemini quota exceeded." in body


def test_generate_mode_saves_prompt_language_and_code(client, caplog):
    app = client.application
    rag = Mock()
    rag.retrieve.return_value = [
        {
            "document_name": "python_errors.txt",
            "retrieved_content": "Use a clear loop condition.",
            "similarity_score": 0.88,
        }
    ]
    debugger = Mock()
    debugger.generate_code.return_value = {
        "code": "for value in range(2, 101, 2):\n    print(value)",
        "explanation": "Print each even number.",
        "line_by_line": [
            {"line_number": 1, "code": "for value in range(...)", "explanation": "Loop."}
        ],
        "expected_output": "2 through 100",
    }
    app.extensions["rag_engine"] = rag
    app.extensions["debugger"] = debugger

    response = client.post(
        "/api/assistant/generate",
        json={"prompt": "Print even numbers through 100.", "language": "Python"},
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["result"]["code"].startswith("for value")
    assert payload["rag_used"] is False
    rag.retrieve.assert_not_called()
    debugger.generate_code.assert_called_once()
    history = client.get("/api/history").get_json()
    saved = next(item for item in history if item["mode"] == "generate")
    assert saved["prompt"] == "Print even numbers through 100."
    assert saved["language"] == "Python"
    assert saved["generated_code"] == payload["result"]["code"]
    assert client.get(f"/api/history/{saved['id']}").status_code == 200
    assert "performance.backend" in caplog.text
    assert "/api/assistant/generate" in caplog.text
    assert (
        "performance.assistant operation=generate stage=rag skipped=True"
        in caplog.text
    )
    assert "performance.assistant operation=generate stage=gemini" in caplog.text


def test_generate_mode_retrieves_knowledge_for_python_error_handling(client):
    rag = Mock()
    rag.retrieve.return_value = [
        {
            "document_name": "python_errors.txt",
            "retrieved_content": "Catch KeyError when a dictionary key is missing.",
            "similarity_score": 0.9,
        }
    ]
    debugger = Mock()
    debugger.generate_code.return_value = {
        "code": "try:\n    value = data['key']\nexcept KeyError:\n    value = None",
        "explanation": "Handles a missing key.",
        "line_by_line": [],
        "expected_output": "",
    }
    client.application.extensions["rag_engine"] = rag
    client.application.extensions["debugger"] = debugger

    response = client.post(
        "/api/assistant/generate",
        json={
            "prompt": "Generate Python code that catches a KeyError when reading a missing dictionary key.",
            "language": "Python",
        },
    )

    assert response.status_code == 200
    assert response.get_json()["rag_used"] is True
    rag.retrieve.assert_called_once()
    assert rag.retrieve.call_args.kwargs["top_k"] == 3
    debugger.generate_code.assert_called_once()


def test_explain_mode_skips_irrelevant_rag_and_saves_details(client):
    app = client.application
    rag = Mock()
    debugger = Mock()
    debugger.explain_code.return_value = {
        "summary": "Prints a greeting.",
        "line_by_line": [
            {"line_number": 1, "code": "print('hello')", "explanation": "Print the text."}
        ],
        "workflow": ["Write the string to standard output."],
        "expected_output": "hello",
        "symbols": [],
    }
    app.extensions["rag_engine"] = rag
    app.extensions["debugger"] = debugger

    response = client.post(
        "/api/assistant/explain",
        json={"code": "print('hello')", "language": "Python"},
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["result"]["summary"] == "Prints a greeting."
    assert payload["rag_used"] is False
    rag.retrieve.assert_not_called()
    saved = next(
        item
        for item in client.get("/api/history").get_json()
        if item["mode"] == "explain"
    )
    assert saved["details"]["workflow"] == ["Write the string to standard output."]


def test_explain_mode_retrieves_three_chunks_for_python_findings(client, monkeypatch):
    rag = Mock()
    rag.retrieve.return_value = [
        {
            "document_name": "python_errors.txt",
            "retrieved_content": "NameError guidance.",
            "similarity_score": 0.9,
        }
    ]
    debugger = Mock()
    debugger.explain_code.return_value = {
        "summary": "Explained code.",
        "line_by_line": [],
        "workflow": [],
        "expected_output": "",
        "symbols": [],
    }
    client.application.extensions["rag_engine"] = rag
    client.application.extensions["debugger"] = debugger
    monkeypatch.setattr(
        "app.analyze_python",
        lambda _code: {
            "issues": [
                {
                    "type": "NameError",
                    "message": "name is undefined",
                    "line": 1,
                }
            ],
            "summary": "1 potential issue detected.",
        },
    )

    response = client.post(
        "/api/assistant/explain",
        json={"code": "print(unknown_name)", "language": "Python"},
    )

    assert response.status_code == 200
    assert response.get_json()["rag_used"] is True
    rag.retrieve.assert_called_once_with(
        "Explain Python NameError: name is undefined\nprint(unknown_name)",
        top_k=3,
    )
    debugger.explain_code.assert_called_once()


def test_assistant_follow_up_updates_generation_and_is_saved(client):
    app = client.application
    rag = Mock()
    rag.retrieve.return_value = []
    app.extensions["rag_engine"] = rag
    debugger = Mock()
    debugger.generate_code.return_value = {
        "code": "print('hello')",
        "explanation": "Print a greeting.",
        "line_by_line": [],
        "expected_output": "hello",
    }
    debugger.follow_up.return_value = {
        "answer": "The updated code prints a custom greeting.",
        "updated_code": "print('hello there')",
        "explanation": "The string now contains the requested greeting.",
        "line_by_line": [
            {
                "line_number": 1,
                "code": "print('hello there')",
                "explanation": "Display the updated greeting.",
            }
        ],
    }
    app.extensions["debugger"] = debugger

    created = client.post(
        "/api/assistant/generate",
        json={"prompt": "Print hello.", "language": "Python"},
    ).get_json()
    response = client.post(
        f"/api/assistant/{created['session_id']}/follow-up",
        json={"question": "Change the greeting to hello there."},
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["session"]["generated_code"] == "print('hello there')"
    assert payload["session"]["follow_ups"][0]["question"] == (
        "Change the greeting to hello there."
    )
    history_id = f"assistant-{created['session_id']}"
    assert client.get(f"/api/history/{history_id}").status_code == 200
    assert client.delete(f"/api/history/{history_id}").status_code == 200
    assert client.get(f"/api/history/{history_id}").status_code == 404


def test_assistant_endpoints_reject_non_object_json(client):
    endpoints = (
        "/api/assistant/generate",
        "/api/assistant/explain",
        "/api/assistant/1/follow-up",
    )
    for endpoint in endpoints:
        response = client.post(endpoint, json=["not", "an", "object"])
        assert response.status_code == 400
        assert "JSON request body" in response.get_json()["error"]
