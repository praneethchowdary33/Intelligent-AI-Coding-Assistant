import os
import json
import logging
import time
from pathlib import Path

from flask import (
    Flask,
    Response,
    g,
    jsonify,
    render_template,
    request,
    stream_with_context,
)
from flask_cors import CORS
from sqlalchemy import or_

from config import Config
from backend.analyzer import analyze_python
from backend.debugger import (
    Debugger,
    debug_code,
    explain_code,
    generate_code,
)
from backend.rag_engine import RAGEngine
from database.db import (
    AnalysisSource,
    AssistantFollowUp,
    AssistantSession,
    DebugSession,
    db,
    init_db,
    serialize_assistant_session,
    serialize_session,
)

SUPPORTED_LANGUAGES = (
    "Python",
    "JavaScript",
    "TypeScript",
    "Java",
    "C++",
    "C#",
    "Go",
    "Rust",
    "SQL",
    "Bash",
)
GENERATION_RAG_HINTS = (
    "error",
    "exception",
    "traceback",
    "debug",
    "bug",
    "syntax",
    "nameerror",
    "typeerror",
    "valueerror",
    "indexerror",
    "keyerror",
    "zerodivisionerror",
    "indentationerror",
    "importerror",
    "encoding",
    "scope",
    "recursion",
    "mutable default",
    "argument mismatch",
)


def _should_retrieve_generation_knowledge(prompt, language):
    if language != "Python":
        return False
    normalized_prompt = prompt.casefold()
    return len(prompt) > 400 or any(
        hint in normalized_prompt for hint in GENERATION_RAG_HINTS
    )


class AnalysisFailure(Exception):
    def __init__(self, message, stage, status_code):
        super().__init__(message)
        self.stage = stage
        self.status_code = status_code


def _sse_message(event, payload):
    return (
        f"event: {event}\n"
        f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    )


def create_app(config_object=None):
    app = Flask(__name__)
    app.config.from_object(config_object or Config)
    logging.basicConfig(level=logging.INFO)
    app.logger.setLevel(logging.INFO)
    CORS(app, resources={r"/api/*": {"origins": "*"}})
    init_db(app)

    rag_engine = RAGEngine(
        app.config["KNOWLEDGE_BASE"],
        app.config["CHROMA_PERSIST_DIR"],
        app.config["EMBEDDING_MODEL"],
    )
    debugger = Debugger(
        app.config["GEMINI_API_KEY"],
        app.config["GEMINI_MODEL"],
        app.config["GEMINI_TIMEOUT_MS"],
    )
    app.extensions["rag_engine"] = rag_engine
    app.extensions["debugger"] = debugger

    @app.before_request
    def start_request_timer():
        g.request_started_at = time.perf_counter()

    @app.after_request
    def log_request_duration(response):
        started = getattr(g, "request_started_at", None)
        if started is not None:
            app.logger.info(
                "performance.backend method=%s path=%s status=%d duration_ms=%.2f",
                request.method,
                request.path,
                response.status_code,
                (time.perf_counter() - started) * 1000,
            )
        return response

    if app.config.get("RAG_PRELOAD", True) and not app.testing:
        try:
            rag_engine.warm_up()
        except RuntimeError:
            app.logger.exception(
                "RAG startup warm-up failed; analysis requests will retry initialization"
            )

    @app.get("/")
    @app.get("/dashboard")
    def dashboard():
        debug_sessions = DebugSession.query.order_by(
            DebugSession.created_at.desc()
        ).all()
        error_count = sum(
            1
            for item in debug_sessions
            if item.error_type and item.error_type.lower() not in ("none", "no error")
        )
        assistant_sessions = AssistantSession.query.order_by(
            AssistantSession.created_at.desc()
        ).limit(5).all()
        recent_sessions = [
            {
                "id": item.id,
                "mode": "debug",
                "error_type": item.error_type,
                "created_at": item.created_at,
            }
            for item in debug_sessions[:5]
        ] + [
            {
                "id": f"assistant-{item.id}",
                "mode": item.mode,
                "error_type": (
                    "Generated code" if item.mode == "generate" else "Code explained"
                ),
                "created_at": item.created_at,
            }
            for item in assistant_sessions
        ]
        recent_sessions.sort(key=lambda item: item["created_at"], reverse=True)
        return render_template(
            "dashboard.html",
            total_sessions=len(debug_sessions)
            + AssistantSession.query.count(),
            total_errors=error_count,
            recent_sessions=recent_sessions[:5],
        )

    @app.get("/history")
    def history():
        return render_template("history.html")

    @app.get("/settings")
    def settings():
        return render_template(
            "settings.html",
            gemini_configured=bool(app.config["GEMINI_API_KEY"]),
            gemini_model=app.config["GEMINI_MODEL"],
        )

    def analysis_pipeline(code):
        started = time.perf_counter()
        timings = {
            "static_analysis_ms": 0.0,
            "rag_retrieval_ms": 0.0,
            "gemini_response_ms": 0.0,
        }
        try:
            yield {"event": "progress", "message": "Analyzing Python code..."}
            stage_started = time.perf_counter()
            try:
                static_analysis = analyze_python(code)
            except Exception as exc:
                app.logger.exception("Static code analysis failed")
                raise AnalysisFailure(
                    "Static code analysis failed unexpectedly.", "analysis", 500
                ) from exc
            finally:
                timings["static_analysis_ms"] = (
                    time.perf_counter() - stage_started
                ) * 1000
                app.logger.info(
                    "performance.static_analysis duration_ms=%.2f",
                    timings["static_analysis_ms"],
                )

            issue = next(
                (
                    item
                    for item in static_analysis["issues"]
                    if item["type"] == "NameError"
                ),
                static_analysis["issues"][0] if static_analysis["issues"] else None,
            )
            query = (
                f"{issue['type']} {issue['message']}\n{code}"
                if issue
                else f"Python code review\n{code}"
            )

            yield {"event": "progress", "message": "Searching debugging knowledge..."}
            stage_started = time.perf_counter()
            try:
                rag_sources = app.extensions["rag_engine"].retrieve(query, top_k=3)
            except RuntimeError as exc:
                app.logger.warning("RAG retrieval failed: %s", exc)
                raise AnalysisFailure(str(exc), "rag", 503) from exc
            except Exception as exc:
                app.logger.exception("Unexpected RAG retrieval failure")
                raise AnalysisFailure(
                    "RAG retrieval failed unexpectedly.", "rag", 503
                ) from exc
            finally:
                timings["rag_retrieval_ms"] = (
                    time.perf_counter() - stage_started
                ) * 1000
                app.logger.info(
                    "performance.rag_retrieval duration_ms=%.2f chunks=%d",
                    timings["rag_retrieval_ms"],
                    len(rag_sources) if "rag_sources" in locals() else 0,
                )

            yield {"event": "progress", "message": "Generating AI solution..."}
            stage_started = time.perf_counter()
            try:
                result = debug_code(
                    app.extensions["debugger"], code, static_analysis, rag_sources
                )
            except RuntimeError as exc:
                app.logger.warning("Gemini analysis failed: %s", exc)
                raise AnalysisFailure(str(exc), "gemini", 502) from exc
            except Exception as exc:
                app.logger.exception("Unexpected Gemini analysis failure")
                raise AnalysisFailure(
                    "Gemini analysis failed unexpectedly.", "gemini", 502
                ) from exc
            finally:
                timings["gemini_response_ms"] = (
                    time.perf_counter() - stage_started
                ) * 1000
                app.logger.info(
                    "performance.gemini_response duration_ms=%.2f",
                    timings["gemini_response_ms"],
                )

            result = dict(result)
            result["issues"] = static_analysis["issues"]
            known_runtime_issue = next(
                (
                    item
                    for item in static_analysis["issues"]
                    if item["type"]
                    in ("NameError", "SyntaxError", "IndentationError")
                ),
                None,
            )
            if known_runtime_issue:
                result.update(
                    {
                        "error_type": known_runtime_issue["type"],
                        "error_line": known_runtime_issue["line"],
                        "error_message": known_runtime_issue["message"],
                        "severity": known_runtime_issue["severity"],
                    }
                )

            try:
                session = DebugSession(
                    original_code=code,
                    corrected_code=result["corrected_code"],
                    error_type=result["error_type"],
                    error_message=result["error_message"],
                    explanation=result["explanation"],
                )
                db.session.add(session)
                db.session.flush()
                for source in rag_sources:
                    db.session.add(
                        AnalysisSource(
                            session_id=session.id,
                            document_name=source["document_name"],
                            retrieved_content=source["retrieved_content"],
                            similarity_score=source["similarity_score"],
                        )
                    )
                db.session.commit()
            except Exception as exc:
                db.session.rollback()
                app.logger.exception("Failed to persist debugging analysis")
                raise AnalysisFailure(
                    "Analysis completed but could not be saved to history.",
                    "database",
                    500,
                ) from exc

            timings["total_ms"] = (time.perf_counter() - started) * 1000
            return {
                "session_id": session.id,
                "static_analysis": static_analysis,
                "result": result,
                "sources": rag_sources,
                "performance": timings,
            }
        finally:
            timings["total_ms"] = (time.perf_counter() - started) * 1000
            app.logger.info(
                "performance.analysis_total static_ms=%.2f rag_ms=%.2f "
                "gemini_ms=%.2f total_ms=%.2f",
                timings["static_analysis_ms"],
                timings["rag_retrieval_ms"],
                timings["gemini_response_ms"],
                timings["total_ms"],
            )

    def analyze():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "A JSON request body is required."}), 400
        code = payload.get("code")
        if not isinstance(code, str) or not code.strip():
            return jsonify({"error": "Code cannot be empty."}), 400
        if len(code) > app.config["MAX_CODE_LENGTH"]:
            return jsonify(
                {
                    "error": (
                        "Code exceeds the maximum length of "
                        f"{app.config['MAX_CODE_LENGTH']} characters."
                    )
                }
            ), 413

        def stream_analysis():
            steps = analysis_pipeline(code)
            while True:
                try:
                    event = next(steps)
                except StopIteration as completed:
                    yield _sse_message("result", completed.value)
                    return
                except AnalysisFailure as exc:
                    yield _sse_message(
                        "error", {"error": str(exc), "stage": exc.stage}
                    )
                    return
                yield _sse_message(event["event"], event)

        if request.accept_mimetypes.best == "text/event-stream":
            return Response(
                stream_with_context(stream_analysis()),
                mimetype="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        steps = analysis_pipeline(code)
        while True:
            try:
                next(steps)
            except StopIteration as completed:
                return jsonify(completed.value)
            except AnalysisFailure as exc:
                return jsonify({"error": str(exc), "stage": exc.stage}), exc.status_code

    app.add_url_rule("/api/analyze", "analyze", analyze, methods=["POST"])

    @app.post("/api/assistant/generate")
    def generate_api():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "A JSON request body is required."}), 400
        prompt = payload.get("prompt")
        language = payload.get("language")
        if not isinstance(prompt, str) or not prompt.strip():
            return jsonify({"error": "A coding request is required."}), 400
        prompt = prompt.strip()
        if len(prompt) > app.config["MAX_PROMPT_LENGTH"]:
            return jsonify({"error": "The coding request is too long."}), 413
        if language not in SUPPORTED_LANGUAGES:
            return jsonify({"error": "Select a supported programming language."}), 400

        rag_sources = []
        should_retrieve = _should_retrieve_generation_knowledge(prompt, language)
        rag_started = time.perf_counter()
        try:
            if should_retrieve:
                try:
                    rag_sources = app.extensions["rag_engine"].retrieve(
                        f"Python programming solution: {prompt}", top_k=3
                    )
                except RuntimeError as exc:
                    app.logger.warning("Code-generation RAG retrieval failed: %s", exc)
                    return jsonify({"error": str(exc), "stage": "rag"}), 503
                except Exception:
                    app.logger.exception("Unexpected code-generation RAG failure")
                    return jsonify(
                        {"error": "RAG retrieval failed unexpectedly.", "stage": "rag"}
                    ), 503
        finally:
            app.logger.info(
                "performance.assistant operation=generate stage=rag "
                "skipped=%s chunks=%d duration_ms=%.2f",
                not should_retrieve,
                len(rag_sources),
                (time.perf_counter() - rag_started) * 1000,
            )

        gemini_started = time.perf_counter()
        try:
            result = generate_code(
                app.extensions["debugger"], prompt, language, rag_sources
            )
        except RuntimeError as exc:
            app.logger.warning("Code generation failed: %s", exc)
            return jsonify({"error": str(exc), "stage": "gemini"}), 502
        except Exception:
            app.logger.exception("Unexpected code-generation failure")
            return jsonify(
                {"error": "Code generation failed unexpectedly.", "stage": "gemini"}
            ), 502
        finally:
            app.logger.info(
                "performance.assistant operation=generate stage=gemini duration_ms=%.2f",
                (time.perf_counter() - gemini_started) * 1000,
            )

        assistant_session = AssistantSession(
            mode="generate",
            prompt=prompt,
            language=language,
            generated_code=result["code"],
            explanation=result["explanation"],
            details_json=json.dumps(
                {
                    "line_by_line": result["line_by_line"],
                    "expected_output": result["expected_output"],
                },
                ensure_ascii=False,
            ),
            sources_json=json.dumps(rag_sources, ensure_ascii=False),
        )
        try:
            db.session.add(assistant_session)
            db.session.commit()
        except Exception:
            db.session.rollback()
            app.logger.exception("Failed to save generated-code history")
            return jsonify(
                {"error": "Generated code could not be saved to history."}
            ), 500

        return jsonify(
            {
                "session_id": assistant_session.id,
                "result": result,
                "sources": rag_sources,
                "rag_used": bool(rag_sources),
            }
        )

    @app.post("/api/assistant/explain")
    def explain_api():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "A JSON request body is required."}), 400
        code = payload.get("code")
        language = payload.get("language")
        if not isinstance(code, str) or not code.strip():
            return jsonify({"error": "Source code is required."}), 400
        code = code.strip()
        if len(code) > app.config["MAX_CODE_LENGTH"]:
            return jsonify({"error": "Source code exceeds the maximum length."}), 413
        if language not in SUPPORTED_LANGUAGES:
            return jsonify({"error": "Select a supported programming language."}), 400

        static_analysis = {"issues": [], "summary": "Static analysis not applicable."}
        if language == "Python":
            try:
                static_analysis = analyze_python(code)
            except Exception:
                app.logger.exception("Static analysis for explanation failed")
                return jsonify(
                    {"error": "Static code analysis failed.", "stage": "analysis"}
                ), 500

        rag_sources = []
        should_retrieve = language == "Python" and bool(static_analysis["issues"])
        rag_started = time.perf_counter()
        try:
            if should_retrieve:
                issue = static_analysis["issues"][0]
                try:
                    rag_sources = app.extensions["rag_engine"].retrieve(
                        f"Explain Python {issue['type']}: {issue['message']}\n{code}",
                        top_k=3,
                    )
                except RuntimeError as exc:
                    app.logger.warning("Code-explanation RAG retrieval failed: %s", exc)
                    return jsonify({"error": str(exc), "stage": "rag"}), 503
                except Exception:
                    app.logger.exception("Unexpected code-explanation RAG failure")
                    return jsonify(
                        {"error": "RAG retrieval failed unexpectedly.", "stage": "rag"}
                    ), 503
        finally:
            app.logger.info(
                "performance.assistant operation=explain stage=rag "
                "skipped=%s chunks=%d duration_ms=%.2f",
                not should_retrieve,
                len(rag_sources),
                (time.perf_counter() - rag_started) * 1000,
            )

        gemini_started = time.perf_counter()
        try:
            result = explain_code(
                app.extensions["debugger"],
                code,
                language,
                static_analysis,
                rag_sources,
            )
        except RuntimeError as exc:
            app.logger.warning("Code explanation failed: %s", exc)
            return jsonify({"error": str(exc), "stage": "gemini"}), 502
        except Exception:
            app.logger.exception("Unexpected code-explanation failure")
            return jsonify(
                {"error": "Code explanation failed unexpectedly.", "stage": "gemini"}
            ), 502
        finally:
            app.logger.info(
                "performance.assistant operation=explain stage=gemini duration_ms=%.2f",
                (time.perf_counter() - gemini_started) * 1000,
            )

        assistant_session = AssistantSession(
            mode="explain",
            prompt=code,
            language=language,
            explanation=result["summary"],
            details_json=json.dumps(result, ensure_ascii=False),
            sources_json=json.dumps(rag_sources, ensure_ascii=False),
        )
        try:
            db.session.add(assistant_session)
            db.session.commit()
        except Exception:
            db.session.rollback()
            app.logger.exception("Failed to save code-explanation history")
            return jsonify(
                {"error": "Code explanation could not be saved to history."}
            ), 500

        return jsonify(
            {
                "session_id": assistant_session.id,
                "result": result,
                "sources": rag_sources,
                "rag_used": bool(rag_sources),
            }
        )

    @app.post("/api/assistant/<int:session_id>/follow-up")
    def assistant_follow_up_api(session_id):
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "A JSON request body is required."}), 400
        question = payload.get("question")
        if not isinstance(question, str) or not question.strip():
            return jsonify({"error": "A follow-up question is required."}), 400
        question = question.strip()
        if len(question) > app.config["MAX_FOLLOW_UP_LENGTH"]:
            return jsonify({"error": "The follow-up question is too long."}), 413

        assistant_session = db.session.get(AssistantSession, session_id)
        if assistant_session is None:
            return jsonify({"error": "Assistant session not found."}), 404
        try:
            rag_sources = json.loads(assistant_session.sources_json or "[]")
            result = app.extensions["debugger"].follow_up(
                assistant_session.mode,
                assistant_session.prompt,
                assistant_session.language,
                assistant_session.generated_code or assistant_session.prompt,
                assistant_session.explanation,
                question,
                rag_sources,
            )
        except RuntimeError as exc:
            app.logger.warning("Assistant follow-up failed: %s", exc)
            return jsonify({"error": str(exc), "stage": "gemini"}), 502
        except Exception:
            app.logger.exception("Unexpected assistant follow-up failure")
            return jsonify(
                {"error": "Assistant follow-up failed unexpectedly.", "stage": "gemini"}
            ), 502

        if assistant_session.mode == "generate" and result["updated_code"].strip():
            assistant_session.generated_code = result["updated_code"]
            details = json.loads(assistant_session.details_json or "{}")
            details["line_by_line"] = result["line_by_line"]
            assistant_session.details_json = json.dumps(
                details, ensure_ascii=False
            )
        if result["explanation"].strip():
            assistant_session.explanation = result["explanation"]
        follow_up = AssistantFollowUp(
            session_id=assistant_session.id,
            question=question,
            answer=result["answer"],
            updated_code=result["updated_code"] or None,
            response_json=json.dumps(result, ensure_ascii=False),
        )
        try:
            db.session.add(follow_up)
            db.session.commit()
        except Exception:
            db.session.rollback()
            app.logger.exception("Failed to save assistant follow-up")
            return jsonify(
                {"error": "The follow-up could not be saved to history."}
            ), 500
        return jsonify(
            {
                "session": serialize_assistant_session(assistant_session),
                "follow_up": result,
            }
        )

    @app.get("/api/history")
    def history_api():
        search = (request.args.get("search") or "").strip()
        debug_query = DebugSession.query
        assistant_query = AssistantSession.query
        if search:
            like = f"%{search}%"
            debug_query = debug_query.filter(
                or_(
                    DebugSession.error_type.ilike(like),
                    DebugSession.error_message.ilike(like),
                    DebugSession.original_code.ilike(like),
                )
            )
            assistant_query = assistant_query.filter(
                or_(
                    AssistantSession.mode.ilike(like),
                    AssistantSession.prompt.ilike(like),
                    AssistantSession.generated_code.ilike(like),
                    AssistantSession.explanation.ilike(like),
                )
            )
        sessions = [
            serialize_session(item, include_code=False)
            for item in debug_query.order_by(DebugSession.created_at.desc()).all()
        ]
        sessions.extend(
            serialize_assistant_session(item, include_code=False)
            for item in assistant_query.order_by(
                AssistantSession.created_at.desc()
            ).all()
        )
        sessions.sort(key=lambda item: item["created_at"] or "", reverse=True)
        return jsonify(sessions)

    @app.get("/api/history/<path:session_id>")
    def history_detail(session_id):
        if session_id.startswith("assistant-"):
            try:
                assistant_id = int(session_id.removeprefix("assistant-"))
            except ValueError:
                return jsonify({"error": "Invalid history session ID."}), 400
            session = db.session.get(AssistantSession, assistant_id)
            if session is None:
                return jsonify({"error": "Assistant session not found."}), 404
            return jsonify(serialize_assistant_session(session))
        try:
            debug_id = int(session_id)
        except ValueError:
            return jsonify({"error": "Invalid history session ID."}), 400
        session = db.session.get(DebugSession, debug_id)
        if session is None:
            return jsonify({"error": "Debugging session not found."}), 404
        return jsonify(serialize_session(session))

    @app.delete("/api/history/<path:session_id>")
    def delete_history(session_id):
        if session_id.startswith("assistant-"):
            try:
                assistant_id = int(session_id.removeprefix("assistant-"))
            except ValueError:
                return jsonify({"error": "Invalid history session ID."}), 400
            session = db.session.get(AssistantSession, assistant_id)
            if session is None:
                return jsonify({"error": "Assistant session not found."}), 404
            db.session.delete(session)
            db.session.commit()
            return jsonify({"success": True})
        try:
            debug_id = int(session_id)
        except ValueError:
            return jsonify({"error": "Invalid history session ID."}), 400
        session = db.session.get(DebugSession, debug_id)
        if session is None:
            return jsonify({"error": "Debugging session not found."}), 404
        db.session.delete(session)
        db.session.commit()
        return jsonify({"success": True})

    @app.post("/api/upload")
    def upload():
        if "file" not in request.files:
            return jsonify({"error": "A Python file is required."}), 400
        uploaded = request.files["file"]
        if not uploaded.filename:
            return jsonify({"error": "A Python file is required."}), 400
        if not uploaded.filename.lower().endswith(".py"):
            return jsonify({"error": "Only .py files are supported."}), 400
        data = uploaded.read(app.config["MAX_CONTENT_LENGTH"] + 1)
        if len(data) > app.config["MAX_CONTENT_LENGTH"]:
            return jsonify({"error": "Uploaded file is too large."}), 413
        try:
            code = data.decode("utf-8")
        except UnicodeDecodeError:
            return jsonify({"error": "The file must contain UTF-8 text."}), 400
        if len(code) > app.config["MAX_CODE_LENGTH"]:
            return jsonify({"error": "Code exceeds the allowed length."}), 413
        return jsonify({"code": code, "filename": Path(uploaded.filename).name})

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify({"error": "The uploaded content is too large."}), 413

    @app.errorhandler(500)
    def internal_error(error):
        app.logger.exception("Unhandled server error: %s", error)
        return jsonify({"error": "An unexpected server error occurred."}), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG", "0") == "1",
    )
