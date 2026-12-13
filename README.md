# Intelligent AI Coding Assistant

*LLM & RAG Powered Coding Assistant*

Intelligent AI Coding Assistant is a Flask-based coding assistant with three AI-powered features:

1. **AI Code Generator**
2. **AI Code Debugger**
3. **AI Code Explainer**

It uses Google's Gemini model for AI responses, ChromaDB for relevant programming and debugging knowledge retrieval, and SQLite for session history. Uploaded, pasted, and generated code is never executed on the server.

## Features

- Flask dashboard with responsive dark UI
- Natural-language code generation with language selection, syntax highlighting, copy/download, regeneration, and follow-up questions
- Beginner-friendly source explanation with line-by-line and workflow details
- Three-mode navigation for AI Code Generator, AI Code Debugger, and AI Code Explainer
- Python AST parsing and basic static issue detection
- Syntax, indentation, name, type, value, index, key, import, and other guidance
- ChromaDB semantic retrieval with Sentence Transformers
- Official Google Gen AI SDK integration
- Structured Gemini JSON responses
- SQLite history for debugging, generation, explanation, and follow-up conversations
- `.py` file uploads and safe size limits
- Searchable session history and deletion
- Before/after corrected code display
- Mockable external AI integration for tests

## Technology stack

- Python 3.12
- Flask and Flask-CORS
- SQLAlchemy and SQLite
- ChromaDB
- Sentence Transformers with `all-MiniLM-L6-v2`
- Google Gen AI SDK
- Bootstrap 5, HTML, CSS, JavaScript
- pytest and Gunicorn

## Architecture

```text
Browser -> Flask routes -> Static analyzer -> RAG retrieval
                                      -> Gemini debugger
                                      -> SQLite persistence
```

The RAG engine chunks the knowledge base by paragraph, embeds each chunk, stores it in a persistent Chroma collection, embeds the query, and retrieves up to three relevant entries. Simple Python generation skips retrieval; longer requests and requests about Python errors or debugging may retrieve knowledge. Debugging uses retrieved guidance, while explanations retrieve it only when Python static analysis finds an issue. The UI shows whether RAG was used and displays retrieved sources. All three modes use Gemini for their actual responses.

The embedding model and persistent Chroma collection are warmed once during application startup by default. This moves the cold model/index cost out of the first Analyze request; set `RAG_PRELOAD=0` to disable startup preloading. Gemini uses one shared client with a configurable request timeout and up to two retries for transient network errors or rate limits, using exponential backoff. Requests cap generated output tokens and log Gemini, RAG, embedding, and backend durations. Code explanation retrieves up to three relevant chunks only when Python static analysis finds an issue; other requests keep their own independent RAG behavior.

Static analysis can identify syntax and basic suspicious patterns, but it is not a runtime interpreter and does not claim to detect every possible Python error.

## Project structure

```text
app.py
config.py
backend/
database/
knowledge_base/
templates/
static/
tests/
```

## Local installation

Python 3.12 is recommended.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python app.py
```

Open `http://localhost:5000`.

Set `GEMINI_API_KEY` in `.env`. Without a key, the application remains available but analysis requests return an explicit configuration error. No API key is sent to the browser.

## Environment variables

| Variable | Purpose | Default |
|---|---|---|
| `GEMINI_API_KEY` | Google Gemini API credential | Required for AI analysis |
| `GEMINI_MODEL` | Gemini model name | `gemini-3.5-flash-lite` |
| `SECRET_KEY` | Flask session secret | Development placeholder |
| `DATABASE_URL` | SQLAlchemy database URL | Local SQLite file |
| `CHROMA_PERSIST_DIR` | Chroma persistence directory | `chroma_db` |
| `EMBEDDING_MODEL` | Sentence Transformer model | `sentence-transformers/all-MiniLM-L6-v2` |
| `RAG_PRELOAD` | Warm the embedding model and Chroma collection at startup | `1` |
| `GEMINI_TIMEOUT_MS` | Gemini request timeout in milliseconds | `45000` |
| `FLASK_DEBUG` | Enables development reloader | `0` |
| `PORT` | Server port | `5000` |

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/dashboard` | Main dashboard |
| GET | `/history` | History page |
| GET | `/settings` | Settings page |
| POST | `/api/analyze` | Analyze a JSON `{ "code": "..." }` payload; supports SSE progress when `Accept: text/event-stream` |
| POST | `/api/assistant/generate` | Generate code from `{ "prompt": "...", "language": "Python" }` |
| POST | `/api/assistant/explain` | Explain source from `{ "code": "...", "language": "Python" }` |
| POST | `/api/assistant/<id>/follow-up` | Ask a follow-up question for a saved assistant session |
| POST | `/api/upload` | Upload a UTF-8 `.py` file |
| GET | `/api/history` | List all modes, optionally `?search=term` |
| GET | `/api/history/<id>` | Get one complete session; assistant IDs use `assistant-<id>` |
| DELETE | `/api/history/<id>` | Delete one session and its follow-ups |

## Testing

```powershell
pytest -q
```

Tests cover all assistant modes, Gemini response parsing with mocks, history persistence, AST analysis, invalid input, and knowledge retrieval. Tests do not make live Gemini requests or require API credits.

## Render deployment

1. Push the project to GitHub.
2. Create a Render Web Service from the repository.
3. Select Python and set build command `pip install -r requirements.txt`.
4. Set start command `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120`.
5. Add `GEMINI_API_KEY`, `GEMINI_MODEL`, `SECRET_KEY`, and a persistent disk path in environment variables.
6. Set `CHROMA_PERSIST_DIR` to the mounted disk path and `DATABASE_URL` to a SQLite path inside that disk if needed.
7. Deploy and test the live `/dashboard` page and `/api/history`.

SQLite and ChromaDB use local storage. A Render disk is required for persistent history and embeddings across deployments/restarts. Do not commit `.env` or database files.

Deployment is complete only after a real Render URL is created and tested.

## Future enhancements

- Pluggable model providers
- Runtime tracing for sandboxed Python execution
- Multi-file project analysis
- OAuth and per-user workspaces
- Additional language support
- Background analysis jobs
- Vector collection refresh/version management
