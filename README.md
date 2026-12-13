# Intelligent AI Coding Assistant
## Live Demo

Try the application here:

https://intelligent-ai-coding-assistant.onrender.com/

## GitHub Repository

https://github.com/praneethchowdary33/Intelligent-AI-Coding-Assistant

*LLM & RAG Powered Coding Assistant*

A Flask web application with AI-assisted code generation, Python debugging, and code explanation. Gemini provides the language-model responses. Python AST-based checks, a Python-focused retrieval knowledge base, and SQLite-backed session history support the workflows.

## Features

- **AI Code Generator:** Generate source code from a natural-language request, with a line-by-line explanation and expected behavior when available. Regenerate a solution, copy it, or download it as a `.py` file when the selected language is Python.
- **AI Code Debugger:** Analyze Python code with Python-specific static checks and Gemini-powered explanation and suggested corrections. Paste code or upload a UTF-8 `.py` file.
- **AI Code Explainer:** Request a summary, line-by-line explanation, workflow, and key symbols for source code.
- **Follow-up questions:** Continue saved code-generation and code-explanation sessions.
- **Session history:** Search, open, and delete debugging, generation, and explanation sessions. Assistant session history includes follow-up conversations.
- **Progress updates:** The Python debugging endpoint can stream analysis stages using Server-Sent Events (SSE); it also supports a regular JSON response.
- **Code presentation:** Syntax highlighting, copy controls, generated Python download, and a responsive dark interface.

### Language support and limitations

Code generation and explanation accept Python, JavaScript, TypeScript, Java, C++, C#, Go, Rust, SQL, and Bash. This list describes the language choices for those AI-assisted workflows; it does not mean each language has static analysis or retrieval support.

The debugger and Python AST static analysis work only with Python code. The static analyzer parses Python and applies a limited set of rule-based checks, such as syntax and indentation issues, some undefined or misspelled names, unused variables, constant division by zero, bare `except` clauses, and certain import patterns. It is not a Python runtime, does not execute code, and cannot detect every bug or establish that a program is correct. Its results can be incomplete or include false positives.

### Retrieval-augmented generation (RAG)

The current knowledge base, `knowledge_base/python_errors.txt`, contains Python programming and debugging guidance. ChromaDB stores its text chunks, and Sentence Transformers creates embeddings using the configured embedding model. Retrieval is conditional:

- Python debugging requests attempt retrieval.
- Code generation retrieves only for Python requests that are long or contain recognized programming/debugging hints.
- Code explanation retrieves only for Python code when Python static analysis reports issues.
- Other languages do not receive Python static analysis or Python-knowledge retrieval through these workflows.

Retrieval can return up to three relevant chunks. If retrieval is skipped, the AI workflow can still run without retrieved sources.

Uploaded and generated code is not executed by the server.

## How it works

```text
Browser
  -> Flask routes
      -> Gemini for generation, debugging, explanation, and follow-ups
      -> Python static analysis for Python debugging and Python explanations
      -> Conditional Python-knowledge retrieval via Sentence Transformers and ChromaDB
      -> SQLite session and follow-up history
```

## Technology

- Python 3.12
- Flask, Flask-CORS, Flask-SQLAlchemy, and SQLAlchemy
- Google Gen AI SDK and Gemini
- ChromaDB and Sentence Transformers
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
  embeddings.py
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

Open `http://localhost:5000`. The app reads configuration from the project-root `.env` file. A Gemini API key is required for AI requests; the key is used by the backend and is not rendered into the web pages. By default, the app uses local SQLite and persists ChromaDB data in `chroma_db`. The default `RAG_PRELOAD=1` attempts to load the embedding model and initialize the Chroma collection during startup.

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `GEMINI_API_KEY` | Gemini API credential | Required for AI requests |
| `GEMINI_MODEL` | Gemini model name | `gemini-3.5-flash-lite` |
| `SECRET_KEY` | Flask secret key | Development placeholder; set a private value when deploying |
| `DATABASE_URL` | SQLAlchemy database connection | Local SQLite database |
| `CHROMA_PERSIST_DIR` | Persistent ChromaDB directory | `chroma_db` |
| `EMBEDDING_MODEL` | Sentence Transformers model for RAG | `sentence-transformers/all-MiniLM-L6-v2` |
| `GEMINI_TIMEOUT_MS` | Gemini request timeout in milliseconds | `45000` |
| `RAG_PRELOAD` | Attempt to initialize embeddings and ChromaDB on startup | `1`; `0`, `false`, or `no` disables it |
| `FLASK_DEBUG` | Enable Flask debug mode when running `app.py` | `0` |
| `PORT` | Port used by `app.py` and the Gunicorn Procfile | `5000` for `app.py` |

The `.env.example` file provides the project’s local SQLite URL and example values. Do not commit `.env` or real credentials.

## HTTP API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` or `/dashboard` | Dashboard |
| `GET` | `/history` | Session history page |
| `GET` | `/settings` | Configuration status page |
| `POST` | `/api/analyze` | Debug Python code using JSON such as `{"code": "print('hello')"}`. Returns JSON by default; request `Accept: text/event-stream` for progress, result, and error events. |
| `POST` | `/api/assistant/generate` | Generate code from JSON containing `prompt` and `language` |
| `POST` | `/api/assistant/explain` | Explain code from JSON containing `code` and `language` |
| `POST` | `/api/assistant/<session_id>/follow-up` | Ask a follow-up question for a saved generation or explanation session |
| `POST` | `/api/upload` | Upload a UTF-8 `.py` file as multipart form data |
| `GET` | `/api/history` | List sessions; optional `?search=term` filter |
| `GET` | `/api/history/<session_id>` | Get a session and its details |
| `DELETE` | `/api/history/<session_id>` | Delete a session |

For assistant history endpoints, use `assistant-<id>` as the session ID; debugging session IDs are numeric. Follow-up requests use the numeric assistant session ID.

## Tests

Run the test suite with:

```powershell
python -m pytest -q
```

## Deployment

The repository includes a `Procfile` with this Gunicorn web command:

```text
gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
```

Configure the hosting environment with the required Gemini credential and other appropriate settings. Use writable persistent storage for SQLite and the ChromaDB directory if data must survive restarts. A hosted deployment, including Render, is not claimed or verified by this README.
