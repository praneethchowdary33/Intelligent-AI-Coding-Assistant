# Intelligent AI Coding Assistant

*LLM & RAG Powered Coding Assistant*

A Flask application for AI-assisted code generation, Python debugging, and code explanation. Gemini provides the language-model responses. Python AST analysis and a lightweight local BM25 search over Python-focused guidance support the debugging workflows. Session history is stored with SQLite.

## Project links

- **GitHub:** [Intelligent AI Coding Assistant](https://github.com/praneethchowdary33/Intelligent-AI-Coding-Assistant)
- **Previously listed Render URL:** [intelligent-ai-coding-assistant.onrender.com](https://intelligent-ai-coding-assistant.onrender.com/) — availability has not been verified after this optimization; no live deployment is claimed.

## Features

- **AI Code Generator:** Generate code from a natural-language request, with a line-by-line explanation and expected behavior when available. Regenerate or copy code; download is available for Python output.
- **AI Code Debugger:** Analyze Python code with Python-specific static checks and Gemini-powered explanation and suggested corrections. Paste code or upload a UTF-8 `.py` file.
- **AI Code Explainer:** Request a summary, line-by-line explanation, workflow, and key symbols for source code.
- **Follow-up questions:** Continue saved code-generation and code-explanation sessions.
- **History:** Search, open, and delete debugging, generation, and explanation sessions. Assistant sessions include follow-up conversations.
- **Progress updates:** Python debugging supports regular JSON responses or Server-Sent Events (SSE) progress, result, and error events.
- **Code presentation:** Syntax highlighting, copy controls, generated Python download, and a responsive dark interface.
- Uploaded and generated code is not executed by the server.

## Supported languages and limitations

Code generation and explanation accept Python, JavaScript, TypeScript, Java, C++, C#, Go, Rust, SQL, and Bash. This is the language selection supported by those AI-assisted workflows; it does not mean every language has static analysis or RAG support.

The debugger and Python AST static analysis work only with Python. The analyzer parses Python and applies a limited set of rule-based checks, including syntax and indentation issues, some undefined or misspelled names, unused variables, constant division by zero, bare `except` clauses, and certain import patterns. It is not a runtime interpreter, does not execute programs, and cannot detect every bug or prove correctness. Results may be incomplete or include false positives.

## RAG retrieval

The knowledge source is `knowledge_base/python_errors.txt`, which contains Python programming and debugging guidance. Retrieval uses a pure-Python BM25 index built from its paragraphs. It relies on Python's standard library: no vector database, embedding model, model download, or ML framework is used.

Retrieval is conditional:

- Python debugging attempts retrieval for each valid analysis request.
- Code generation retrieves only for Python requests that exceed 400 characters or contain a recognized programming/debugging hint.
- Code explanation retrieves only for Python code when static analysis reports issues.
- Other languages do not receive Python static analysis or Python-knowledge retrieval through these workflows.

At most three matching chunks are returned. Requests with no lexical match can continue without retrieved sources. The API retains the `similarity_score` response field for compatibility; it contains a per-query normalized BM25 relevance score, not a semantic similarity measurement.

The small text index is created lazily in process memory on the first non-empty retrieval. No heavy ML model is loaded at application startup or during a request.

## Technology

- Python 3.12
- Flask, Flask-CORS, Flask-SQLAlchemy, and SQLAlchemy
- Google Gen AI SDK and Gemini
- Pure-Python BM25 retrieval using the standard library
- SQLite
- HTML, CSS, JavaScript, Bootstrap, and Highlight.js
- pytest and Gunicorn

## Project structure

```text
app.py
config.py
backend/
  analyzer.py
  debugger.py
  rag_engine.py
database/
knowledge_base/
templates/
static/
tests/
requirements.txt
Procfile
```

## Run locally

Python 3.12 is specified by `runtime.txt`. In Windows PowerShell, from the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Set `GEMINI_API_KEY` in `.env`, then start the application:

```powershell
python app.py
```

Open `http://localhost:5000`. The app reads configuration from the project-root `.env` file. A Gemini API key is required for AI requests and is not rendered into web pages. The default database is local SQLite. The RAG index is built from the knowledge file only when retrieval is first requested.

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `GEMINI_API_KEY` | Gemini API credential | Required for AI requests |
| `GEMINI_MODEL` | Gemini model name | `gemini-3.5-flash-lite` |
| `SECRET_KEY` | Flask secret key | Development placeholder; set a private value when deploying |
| `DATABASE_URL` | SQLAlchemy database connection | Local SQLite database |
| `GEMINI_TIMEOUT_MS` | Gemini request timeout in milliseconds | `45000` |
| `FLASK_DEBUG` | Enable Flask debug mode when running `app.py` | `0` |
| `PORT` | Port used by `app.py` and the Gunicorn Procfile | `5000` for `app.py` |

`KNOWLEDGE_BASE` is set in `config.py` to `knowledge_base/python_errors.txt`. `CHROMA_PERSIST_DIR`, `EMBEDDING_MODEL`, and `RAG_PRELOAD` are no longer used; remove these old settings from local or hosting environments if present.

## HTTP API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` or `/dashboard` | Dashboard |
| `GET` | `/history` | Session history page |
| `GET` | `/settings` | Configuration status page |
| `POST` | `/api/analyze` | Debug Python code using JSON such as `{"code": "print('hello')"}`. Returns JSON by default; request `Accept: text/event-stream` for SSE. |
| `POST` | `/api/assistant/generate` | Generate code from JSON containing `prompt` and `language` |
| `POST` | `/api/assistant/explain` | Explain code from JSON containing `code` and `language` |
| `POST` | `/api/assistant/<session_id>/follow-up` | Ask a follow-up question for a saved generation or explanation session |
| `POST` | `/api/upload` | Upload a UTF-8 `.py` file as multipart form data |
| `GET` | `/api/history` | List sessions; optional `?search=term` filter |
| `GET` | `/api/history/<session_id>` | Get a session and its details |
| `DELETE` | `/api/history/<session_id>` | Delete a session |

Assistant history endpoints use `assistant-<id>` as the session ID; debugging session IDs are numeric. Follow-up requests use the numeric assistant session ID.

## Tests

Run the full test suite with:

```powershell
python -m pytest -q
```

The RAG tests cover paragraph loading, BM25 ranking, score bounds, lazy caching, the three-result limit, unmatched queries, missing knowledge files, and prevention of heavy ML/vector-store imports during retrieval.

## Deploy to Render Free

The repository includes a `Procfile` with this Gunicorn command:

```text
gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
```

For a Render Web Service:

1. Connect the GitHub repository and select the Python runtime specified by `runtime.txt` (Python 3.12).
2. Set the build command to `pip install -r requirements.txt`.
3. Use the Gunicorn command above as the start command.
4. Add `GEMINI_API_KEY` and, as appropriate, `GEMINI_MODEL` and a private `SECRET_KEY` in the service environment. Do not commit credentials.
5. Deploy, then inspect the service logs and exercise the dashboard and AI workflows.

The application no longer imports ChromaDB, Sentence Transformers, or PyTorch, and the BM25 index is built from the local text file without downloading a model. This reduces the application's memory demands, but actual Render memory usage must still be checked after deployment; this README does not claim that a deployment has succeeded or fits within a measured memory budget.

SQLite uses a local file, so history may not survive restarts or redeploys on an ephemeral Free instance. The Python knowledge file is part of the application source and is re-indexed in memory as needed.
