import json

import pytest

from backend.analyzer import analyze_python
from backend.debugger import Debugger


def test_gemini_client_is_reused_with_timeout(monkeypatch):
    client_options = []
    generate_calls = []
    response_data = {
        "error_type": "None",
        "error_line": None,
        "error_message": "",
        "severity": "low",
        "root_cause": "No error found.",
        "corrected_code": "print('ok')",
        "explanation": "The code is valid.",
        "debugging_steps": [],
        "best_practices": [],
    }

    class FakeModels:
        def generate_content(self, **kwargs):
            generate_calls.append(kwargs)
            return type("Response", (), {"text": json.dumps(response_data)})()

    class FakeClient:
        def __init__(self, **kwargs):
            client_options.append(kwargs)
            self.models = FakeModels()

    monkeypatch.setattr("backend.debugger.genai.Client", FakeClient)
    debugger = Debugger("test-key", "configured-test-model", timeout_ms=12345)

    for _ in range(2):
        debugger.analyze("print('ok')", {"issues": []}, [])

    assert len(client_options) == 1
    assert client_options[0]["http_options"].timeout == 12345
    assert len(generate_calls) == 2
    assert all(call["model"] == "configured-test-model" for call in generate_calls)
    assert all(call["config"].max_output_tokens == 4096 for call in generate_calls)


def test_generation_and_explanation_use_gemini_structured_responses(monkeypatch):
    responses = [
        {
            "code": "print('hello')",
            "explanation": "Print a greeting.",
            "line_by_line": [
                {
                    "line_number": 1,
                    "code": "print('hello')",
                    "explanation": "Display the greeting.",
                }
            ],
            "expected_output": "hello",
        },
        {
            "summary": "Prints a greeting.",
            "line_by_line": [
                {
                    "line_number": 1,
                    "code": "print('hello')",
                    "explanation": "Display the greeting.",
                }
            ],
            "workflow": ["Write the greeting to standard output."],
            "expected_output": "hello",
            "symbols": [],
        },
    ]
    calls = []

    class FakeModels:
        def generate_content(self, **kwargs):
            calls.append(kwargs)
            return type("Response", (), {"text": json.dumps(responses.pop(0))})()

    class FakeClient:
        def __init__(self, **_kwargs):
            self.models = FakeModels()

    monkeypatch.setattr("backend.debugger.genai.Client", FakeClient)
    debugger = Debugger("test-key", "configured-test-model")

    generated = debugger.generate_code("Print hello.", "Python", [])
    explained = debugger.explain_code(
        "print('hello')", "Python", {"issues": []}, []
    )

    assert generated["code"] == "print('hello')"
    assert generated["line_by_line"][0]["line_number"] == 1
    assert explained["summary"] == "Prints a greeting."
    assert explained["workflow"] == ["Write the greeting to standard output."]
    assert all(call["model"] == "configured-test-model" for call in calls)
    assert all(
        call["config"].response_mime_type == "application/json" for call in calls
    )
    assert all(call["config"].max_output_tokens == 8192 for call in calls)


def test_gemini_retries_one_transient_connection_error(monkeypatch):
    calls = []
    delays = []

    class TemporaryConnectError(Exception):
        pass

    class FakeModels:
        def generate_content(self, **_kwargs):
            calls.append(True)
            if len(calls) == 1:
                raise TemporaryConnectError("temporary network failure")
            return type("Response", (), {"text": '{"ok": true}'})()

    class FakeClient:
        def __init__(self, **_kwargs):
            self.models = FakeModels()

    monkeypatch.setattr("backend.debugger.genai.Client", FakeClient)
    monkeypatch.setattr("backend.debugger.time.sleep", delays.append)
    monkeypatch.setattr("backend.debugger.random.uniform", lambda _start, _end: 0)

    result = Debugger("test-key", "configured-test-model")._request_json(
        "short prompt", "test"
    )

    assert result == {"ok": True}
    assert len(calls) == 2
    assert delays == [0.5]


def test_gemini_retries_a_transient_rate_limit(monkeypatch):
    calls = []
    delays = []

    class RateLimitError(Exception):
        code = 429

    class FakeModels:
        def generate_content(self, **_kwargs):
            calls.append(True)
            if len(calls) < 3:
                raise RateLimitError("429 rate limit exceeded")
            return type("Response", (), {"text": '{"ok": true}'})()

    class FakeClient:
        def __init__(self, **_kwargs):
            self.models = FakeModels()

    monkeypatch.setattr("backend.debugger.genai.Client", FakeClient)
    monkeypatch.setattr("backend.debugger.time.sleep", delays.append)
    monkeypatch.setattr("backend.debugger.random.uniform", lambda _start, _end: 0)

    result = Debugger("test-key", "configured-test-model")._request_json(
        "short prompt", "test"
    )

    assert result == {"ok": True}
    assert len(calls) == 3
    assert delays == [0.5, 1.0]


def test_gemini_does_not_retry_a_permanent_quota_error(monkeypatch):
    calls = []

    class QuotaError(Exception):
        code = 429

        def __str__(self):
            return "429 quota exceeded for this account"

    class FakeModels:
        def generate_content(self, **_kwargs):
            calls.append(True)
            raise QuotaError()

    class FakeClient:
        def __init__(self, **_kwargs):
            self.models = FakeModels()

    monkeypatch.setattr("backend.debugger.genai.Client", FakeClient)

    with pytest.raises(RuntimeError, match="quota was exceeded"):
        Debugger("test-key", "configured-test-model")._request_json(
            "short prompt", "test"
        )

    assert len(calls) == 1


def test_gemini_timeout_is_reported_without_retry(monkeypatch):
    calls = []

    class FakeModels:
        def generate_content(self, **_kwargs):
            calls.append(True)
            raise TimeoutError("request timed out")

    class FakeClient:
        def __init__(self, **_kwargs):
            self.models = FakeModels()

    monkeypatch.setattr("backend.debugger.genai.Client", FakeClient)

    with pytest.raises(RuntimeError, match="Gemini API request timed out"):
        Debugger("test-key", "configured-test-model")._request_json(
            "short prompt", "test"
        )

    assert len(calls) == 1


def test_debugger_preserves_all_static_findings_when_gemini_omits_them(monkeypatch):
    source = "for i in rnge(1, 101):\nif i % 2 == 0\nprint(i)"
    response_data = {
        "error_type": "SyntaxError",
        "error_line": 2,
        "error_message": "Expected a colon.",
        "severity": "high",
        "root_cause": "The code contains syntax and name issues.",
        "corrected_code": source,
        "explanation": "The loop and condition need correction.",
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
    static_analysis = analyze_python(source)
    result = Debugger("test-key", "test-model").analyze(
        source, static_analysis, []
    )

    assert result["issues"] == static_analysis["issues"]
    assert any(issue["replacement"] == "range" for issue in result["issues"])
    assert any(issue["fix_kind"] == "missing_colon" for issue in result["issues"])
    assert result["error_type"] == "NameError"
    assert "range(1, 101)" in result["corrected_code"]
    assert "if i % 2 == 0:" in result["corrected_code"]
