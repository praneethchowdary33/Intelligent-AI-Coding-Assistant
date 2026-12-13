import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "development-only-change-me")
    SQLALCHEMY_DATABASE_URI = os.getenv(
        "DATABASE_URL", f"sqlite:///{BASE_DIR / 'ai_code_doctor.db'}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    CHROMA_PERSIST_DIR = os.getenv(
        "CHROMA_PERSIST_DIR", str(BASE_DIR / "chroma_db")
    )
    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    GEMINI_TIMEOUT_MS = int(os.getenv("GEMINI_TIMEOUT_MS", "45000"))
    RAG_PRELOAD = os.getenv("RAG_PRELOAD", "1").lower() not in ("0", "false", "no")
    KNOWLEDGE_BASE = BASE_DIR / "knowledge_base" / "python_errors.txt"
    MAX_CONTENT_LENGTH = 1 * 1024 * 1024
    MAX_CODE_LENGTH = 100_000
    MAX_PROMPT_LENGTH = 10_000
    MAX_FOLLOW_UP_LENGTH = 5_000

