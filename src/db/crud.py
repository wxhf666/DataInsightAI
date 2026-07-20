from __future__ import annotations

from typing import Optional, List
from loguru import logger
from src.db.models import Conversation, AnalysisReport, Feedback, get_session


def save_conversation(
    session_id: str,
    user_query: str,
    intent: str = "",
    response: str = "",
    metadata: dict | None = None,
) -> Conversation:
    s = get_session()
    try:
        record = Conversation(
            session_id=session_id,
            user_query=user_query,
            intent=intent,
            response=response,
            metadata_=metadata or {},
        )
        s.add(record)
        s.commit()
        logger.info(f"Saved conversation: {session_id}")
        return record
    finally:
        s.close()


def get_conversation_history(session_id: str, limit: int = 20) -> List[Conversation]:
    s = get_session()
    try:
        return (
            s.query(Conversation)
            .filter(Conversation.session_id == session_id)
            .order_by(Conversation.created_at.desc())
            .limit(limit)
            .all()
        )
    finally:
        s.close()


def save_report(
    session_id: str,
    filename: str = "",
    report_markdown: str = "",
    charts_json: str = "",
) -> AnalysisReport:
    s = get_session()
    try:
        record = AnalysisReport(
            session_id=session_id,
            filename=filename,
            report_markdown=report_markdown,
            charts_json=charts_json,
        )
        s.add(record)
        s.commit()
        return record
    finally:
        s.close()


def save_feedback(
    session_id: str,
    rating: int | None = None,
    helpful: int | None = None,
    comment: str = "",
) -> Feedback:
    s = get_session()
    try:
        record = Feedback(
            session_id=session_id,
            rating=rating,
            helpful=helpful,
            comment=comment,
        )
        s.add(record)
        s.commit()
        logger.info(f"Saved feedback: session={session_id}, rating={rating}, helpful={helpful}")
        return record
    finally:
        s.close()
