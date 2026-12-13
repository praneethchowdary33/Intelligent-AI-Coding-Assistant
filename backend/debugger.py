import json
import logging
import random
import threading
import time
from typing import Optional

from google import genai
from google.genai import types

from backend.analyzer import apply_static_corrections

logger = logging.getLogger(__name__)
RETRY_BASE_DELAY_SECONDS = 0.5
RETRY_MAX_DELAY_SECONDS = 2.0
MAX_REQUEST_ATTEMPTS = 3


class Debugger:
    def __init__(self, api_key: Optional[str], model: str, timeout_ms: int = 45000):
        self.api_key = api_key
        self.model = model
        self.timeout_ms = timeout_ms
        self._client = None
        self._client_lock = threading.Lock()

    def _get_client(self):
        with self._client_lock:
            if self._client is not None:
                return self._client
            started = time.perf_counter()
            try:
                self._client = genai.Client(
                    api_key=self.api_key,
                    http_options=types.HttpOptions(timeout=self.timeout_ms),
                )
            except Exception:
                logger.exception(
                    "gemini.client_initialize failed duration_ms=%.2f",
                    (time.perf_counter() - started) * 1000,
                )
                raise
            logger.info(
                "gemini.client_initialize duration_ms=%.2f",
                (time.perf_counter() - started) * 1000,
            )
            return self._client

    def analyze(self, code: str, static_analysis: dict, rag_sources: list) -> dict:
        analysis_context = {
            "summary": static_analysis.get("summary", ""),
            "issues": static_analysis.get("issues", []),
        }
        prompt = f"""Review this Python code using the static findings and relevant
retrieved knowledge. Explain every finding without omission or contradiction. Apply
high-confidence corrections while preserving intent. If no issue is found, say so.
Do not execute the code.

Static analysis:
{json.dumps(analysis_context, ensure_ascii=False)}

Retrieved Python debugging knowledge:
{self._format_sources(rag_sources)}

Python code:
```python
{code}
```

Return only a JSON object with these keys:
error_type, error_line, error_message, severity, root_cause,
corrected_code, explanation, debugging_steps, best_practices.
debugging_steps and best_practices are arrays of strings. No markdown or extra text.
"""
        result = self._normalize(
            self._request_json(prompt, "debug", max_output_tokens=4096)
        )
        static_issues = static_analysis.get("issues", [])
        result["issues"] = static_issues
        if static_issues:
            primary_issue = static_issues[0]
            result.update(
                {
                    "error_type": primary_issue["type"],
                    "error_line": primary_issue["line"],
                    "error_message": primary_issue["message"],
                    "severity": primary_issue["severity"],
                    "corrected_code": apply_static_corrections(
                        result["corrected_code"] or code, static_issues
                    ),
                }
            )
        return result

    def generate_code(self, prompt: str, language: str, rag_sources: list) -> dict:
        prompt_text = f"""Generate a complete, runnable {language} solution for this
request. Return source code, not pseudocode; do not execute it. Include a concise
overview, an explanation for each source line, and expected behavior when determinable.
Do not invent output.

User request:
{prompt}

Retrieved programming knowledge (if any):
{self._format_sources(rag_sources)}

Return only a JSON object with these keys:
code, explanation, line_by_line, expected_output.
line_by_line contains objects with line_number, code, and explanation. No extra text.
"""
        data = self._request_json(
            prompt_text, "generate_code", max_output_tokens=8192
        )
        code = data.get("code")
        if not isinstance(code, str) or not code.strip():
            raise RuntimeError("Gemini returned no generated code.")
        return {
            "code": code,
            "explanation": str(data.get("explanation") or ""),
            "line_by_line": self._normalize_line_explanations(
                data.get("line_by_line", [])
            ),
            "expected_output": str(data.get("expected_output") or ""),
        }

    def explain_code(
        self,
        code: str,
        language: str,
        static_analysis: dict,
        rag_sources: list,
    ) -> dict:
        analysis_context = {
            "summary": static_analysis.get("summary", ""),
            "issues": static_analysis.get("issues", []),
        }
        prompt = f"""Explain this {language} code to a beginner: each source line,
the overall workflow, important functions and variables, and expected behavior only
when it can be reasoned about without execution. Use relevant findings and knowledge.

Static analysis:
{json.dumps(analysis_context, ensure_ascii=False)}

Retrieved knowledge (if any):
{self._format_sources(rag_sources)}

Source code:
```{language.lower()}
{code}
```

Return only a JSON object with these keys:
summary, line_by_line, workflow, expected_output, symbols.
line_by_line contains line_number, code, and explanation objects; workflow is an array
of strings; symbols contains name, kind, and explanation objects. No extra text.
"""
        data = self._request_json(
            prompt, "explain_code", max_output_tokens=8192
        )
        return {
            "summary": str(data.get("summary") or ""),
            "line_by_line": self._normalize_line_explanations(
                data.get("line_by_line", [])
            ),
            "workflow": self._normalize_string_list(data.get("workflow", []), "workflow"),
            "expected_output": str(data.get("expected_output") or ""),
            "symbols": self._normalize_symbols(data.get("symbols", [])),
        }

    def follow_up(
        self,
        mode: str,
        prompt: str,
        language: str,
        current_code: str,
        explanation: str,
        question: str,
        rag_sources: list,
    ) -> dict:
        prompt_text = f"""
Continue this {mode} conversation for a {language} program. Answer the user's
follow-up directly and accurately. Never execute code or invent program output.
For generate mode, return the complete updated code in updated_code if the request
changes the solution; otherwise preserve the current code. For explain mode,
updated_code should be an empty string. If updated_code is non-empty, provide a
line-by-line explanation for that updated code.

Original request:
{prompt}

Current code:
```{language.lower()}
{current_code}
```

Current explanation:
{explanation}

Retrieved knowledge (if any):
{self._format_sources(rag_sources)}

Follow-up question:
{question}

Return only a JSON object with exactly these keys:
answer, updated_code, explanation, line_by_line.
line_by_line must be an array of objects with line_number, code, and explanation.
Return no markdown or text outside the JSON object.
"""
        data = self._request_json(
            prompt_text, "follow_up", max_output_tokens=4096
        )
        return {
            "answer": str(data.get("answer") or ""),
            "updated_code": str(data.get("updated_code") or ""),
            "explanation": str(data.get("explanation") or ""),
            "line_by_line": self._normalize_line_explanations(
                data.get("line_by_line", [])
            ),
        }

    def _request_json(
        self, prompt: str, operation: str, max_output_tokens: int = 4096
    ) -> dict:
        started = time.perf_counter()
        if not self.api_key:
            logger.error(
                "gemini.response operation=%s failed=missing_api_key duration_ms=%.2f",
                operation,
                (time.perf_counter() - started) * 1000,
            )
            raise RuntimeError(
                "GEMINI_API_KEY is missing. Set it in a local .env file."
            )
        attempts = 0
        try:
            client = self._get_client()
            response = None
            for attempt in range(1, MAX_REQUEST_ATTEMPTS + 1):
                attempts = attempt
                try:
                    response = client.models.generate_content(
                        model=self.model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            temperature=0.2,
                            response_mime_type="application/json",
                            max_output_tokens=max_output_tokens,
                        ),
                    )
                    break
                except Exception as exc:
                    if attempt < MAX_REQUEST_ATTEMPTS and self._is_transient_network_error(
                        exc
                    ):
                        delay = min(
                            RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1)),
                            RETRY_MAX_DELAY_SECONDS,
                        )
                        delay += random.uniform(0, min(0.25, delay * 0.25))
                        logger.warning(
                            "gemini.retry operation=%s attempt=%d delay_ms=%.0f",
                            operation,
                            attempt,
                            delay * 1000,
                        )
                        time.sleep(delay)
                        continue
                    raise self._request_error(exc) from exc
            text = (response.text or "").strip()
            if not text:
                raise RuntimeError("The Gemini API returned an empty response.")
            result = json.loads(text)
            if not isinstance(result, dict):
                raise RuntimeError(
                    "The Gemini API response JSON must be an object."
                )
            return result
        except RuntimeError:
            raise
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "The Gemini API returned invalid JSON instead of a valid analysis."
            ) from exc
        except Exception as exc:
            message = str(exc)
            lowered = message.lower()
            if "api key" in lowered or "401" in lowered or "403" in lowered:
                raise RuntimeError(
                    "Gemini rejected the API key or credentials."
                ) from exc
            if "quota" in lowered or "429" in lowered:
                raise RuntimeError(
                    "Gemini API quota was exceeded or rate limiting occurred."
                ) from exc
            if "timeout" in lowered or "timed out" in lowered:
                raise RuntimeError(
                    "The Gemini API request timed out."
                ) from exc
            raise RuntimeError(f"Gemini API request failed: {message}") from exc
        finally:
            logger.info(
                "gemini.response operation=%s model=%s attempts=%d duration_ms=%.2f",
                operation,
                self.model,
                attempts,
                (time.perf_counter() - started) * 1000,
            )

    @staticmethod
    def _is_transient_network_error(exc: Exception) -> bool:
        if isinstance(exc, TimeoutError):
            return False
        status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        retryable_statuses = {
            408,
            500,
            502,
            503,
            504,
            "408",
            "500",
            "502",
            "503",
            "504",
            "UNAVAILABLE",
            "INTERNAL",
            "BAD_GATEWAY",
            "SERVICE_UNAVAILABLE",
            "GATEWAY_TIMEOUT",
        }
        try:
            if status is not None:
                numeric_status = int(status)
                if numeric_status == 429:
                    message = str(exc).lower()
                    return not any(
                        marker in message
                        for marker in ("quota exceeded", "billing", "insufficient quota")
                    )
                return numeric_status in (408, 500, 502, 503, 504)
        except (TypeError, ValueError):
            status_name = str(status).upper()
            if status_name == "429":
                message = str(exc).lower()
                return not any(
                    marker in message
                    for marker in ("quota exceeded", "billing", "insufficient quota")
                )
            return status_name in retryable_statuses
        error_name = type(exc).__name__.lower()
        if any(
            marker in error_name
            for marker in (
                "connecterror",
                "connectionerror",
                "connectionreset",
                "connecttimeout",
                "gaierror",
                "networkerror",
                "transporterror",
            )
        ):
            return True
        message = str(exc).lower()
        return any(
            marker in message
            for marker in (
                "connection reset",
                "connection refused",
                "network is unreachable",
                "temporarily unavailable",
                "temporary network failure",
            )
        )

    @staticmethod
    def _request_error(exc: Exception) -> RuntimeError:
        message = str(exc)
        lowered = message.lower()
        if "api key" in lowered or "401" in lowered or "403" in lowered:
            return RuntimeError("Gemini rejected the API key or credentials.")
        if any(marker in lowered for marker in ("quota exceeded", "billing", "insufficient quota")):
            return RuntimeError(
                "Gemini API quota was exceeded. Check the provider quota and billing status."
            )
        if "429" in lowered or "rate limit" in lowered or "too many requests" in lowered:
            return RuntimeError(
                "Gemini is rate limiting requests. Please wait briefly and try again."
            )
        if "timeout" in lowered or "timed out" in lowered:
            return RuntimeError("The Gemini API request timed out.")
        return RuntimeError(f"Gemini API request failed: {message}")

    @staticmethod
    def _format_sources(rag_sources: list) -> str:
        return "\n\n".join(
            f"[Source: {source['document_name']}]\n"
            f"{source['retrieved_content'][:500]}"
            for source in rag_sources[:3]
        ) or "No RAG documents were retrieved."

    @staticmethod
    def _normalize_string_list(value, field):
        if not isinstance(value, list):
            raise RuntimeError(
                f"The Gemini API response field '{field}' must be an array."
            )
        return [str(item) for item in value]

    @staticmethod
    def _normalize_line_explanations(value):
        if not isinstance(value, list):
            raise RuntimeError(
                "The Gemini API response field 'line_by_line' must be an array."
            )
        lines = []
        for item in value:
            if not isinstance(item, dict):
                continue
            line_number = item.get("line_number")
            lines.append(
                {
                    "line_number": (
                        line_number
                        if isinstance(line_number, int)
                        and not isinstance(line_number, bool)
                        else None
                    ),
                    "code": str(item.get("code") or ""),
                    "explanation": str(item.get("explanation") or ""),
                }
            )
        return lines

    @staticmethod
    def _normalize_symbols(value):
        if not isinstance(value, list):
            raise RuntimeError(
                "The Gemini API response field 'symbols' must be an array."
            )
        return [
            {
                "name": str(item.get("name") or ""),
                "kind": str(item.get("kind") or ""),
                "explanation": str(item.get("explanation") or ""),
            }
            for item in value
            if isinstance(item, dict)
        ]

    @staticmethod
    def _normalize(result: dict) -> dict:
        for field in ("debugging_steps", "best_practices"):
            if not isinstance(result.get(field, []), list):
                raise RuntimeError(
                    f"The Gemini API response field '{field}' must be an array."
                )
        return {
            "error_type": str(result.get("error_type") or "None"),
            "error_line": (
                result.get("error_line")
                if isinstance(result.get("error_line"), int)
                and not isinstance(result.get("error_line"), bool)
                else None
            ),
            "error_message": str(result.get("error_message") or ""),
            "severity": str(result.get("severity") or "low"),
            "root_cause": str(result.get("root_cause") or ""),
            "corrected_code": str(result.get("corrected_code") or ""),
            "explanation": str(result.get("explanation") or ""),
            "debugging_steps": [
                str(item) for item in result.get("debugging_steps", [])
            ],
            "best_practices": [
                str(item) for item in result.get("best_practices", [])
            ],
        }


def generate_code(debugger: Debugger, prompt: str, language: str, rag_sources: list):
    return debugger.generate_code(prompt, language, rag_sources)


def debug_code(
    debugger: Debugger, code: str, static_analysis: dict, rag_sources: list
):
    return debugger.analyze(code, static_analysis, rag_sources)


def explain_code(
    debugger: Debugger,
    code: str,
    language: str,
    static_analysis: dict,
    rag_sources: list,
):
    return debugger.explain_code(code, language, static_analysis, rag_sources)
