import json
from datetime import datetime, timezone

from flask_sqlalchemy import SQLAlchemy


db = SQLAlchemy()


class DebugSession(db.Model):
    __tablename__ = "debug_sessions"

    id = db.Column(db.Integer, primary_key=True)
    original_code = db.Column(db.Text, nullable=False)
    corrected_code = db.Column(db.Text, nullable=True)
    error_type = db.Column(db.String(100), nullable=True)
    error_message = db.Column(db.Text, nullable=True)
    explanation = db.Column(db.Text, nullable=True)
    created_at = db.Column(
        db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    sources = db.relationship(
        "AnalysisSource",
        back_populates="session",
        cascade="all, delete-orphan",
    )


class AnalysisSource(db.Model):
    __tablename__ = "analysis_sources"

    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(
        db.Integer, db.ForeignKey("debug_sessions.id"), nullable=False
    )
    document_name = db.Column(db.String(255), nullable=False)
    retrieved_content = db.Column(db.Text, nullable=False)
    similarity_score = db.Column(db.Float, nullable=True)
    session = db.relationship("DebugSession", back_populates="sources")


class AssistantSession(db.Model):
    __tablename__ = "assistant_sessions"

    id = db.Column(db.Integer, primary_key=True)
    mode = db.Column(db.String(20), nullable=False, index=True)
    prompt = db.Column(db.Text, nullable=False)
    language = db.Column(db.String(50), nullable=False)
    generated_code = db.Column(db.Text, nullable=True)
    explanation = db.Column(db.Text, nullable=False, default="")
    details_json = db.Column(db.Text, nullable=False, default="{}")
    sources_json = db.Column(db.Text, nullable=False, default="[]")
    created_at = db.Column(
        db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    follow_ups = db.relationship(
        "AssistantFollowUp",
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="AssistantFollowUp.created_at",
    )


class AssistantFollowUp(db.Model):
    __tablename__ = "assistant_follow_ups"

    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(
        db.Integer, db.ForeignKey("assistant_sessions.id"), nullable=False
    )
    question = db.Column(db.Text, nullable=False)
    answer = db.Column(db.Text, nullable=False)
    updated_code = db.Column(db.Text, nullable=True)
    response_json = db.Column(db.Text, nullable=False, default="{}")
    created_at = db.Column(
        db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    session = db.relationship("AssistantSession", back_populates="follow_ups")


def init_db(app):
    db.init_app(app)
    with app.app_context():
        db.create_all()


def serialize_session(session, include_code=True):
    data = {
        "id": session.id,
        "mode": "debug",
        "language": "Python",
        "error_type": session.error_type,
        "error_message": session.error_message,
        "explanation": session.explanation,
        "corrected_code": session.corrected_code,
        "created_at": session.created_at.isoformat() if session.created_at else None,
        "sources": [
            {
                "document_name": source.document_name,
                "retrieved_content": source.retrieved_content,
                "similarity_score": source.similarity_score,
            }
            for source in session.sources
        ],
    }
    if include_code:
        data["original_code"] = session.original_code
        data["prompt"] = session.original_code
    return data


def serialize_assistant_session(session, include_code=True):
    mode_labels = {
        "generate": "Generated code",
        "explain": "Code explained",
    }
    data = {
        "id": f"assistant-{session.id}",
        "mode": session.mode,
        "error_type": mode_labels.get(session.mode, session.mode.title()),
        "error_message": session.prompt[:500],
        "prompt": session.prompt,
        "language": session.language,
        "generated_code": session.generated_code,
        "explanation": session.explanation,
        "details": json.loads(session.details_json or "{}"),
        "sources": json.loads(session.sources_json or "[]"),
        "follow_ups": [
            {
                "id": item.id,
                "question": item.question,
                "answer": item.answer,
                "updated_code": item.updated_code,
                "created_at": item.created_at.isoformat()
                if item.created_at
                else None,
            }
            for item in session.follow_ups
        ],
        "created_at": session.created_at.isoformat() if session.created_at else None,
    }
    if include_code:
        data["original_code"] = session.generated_code or session.prompt
    return data
