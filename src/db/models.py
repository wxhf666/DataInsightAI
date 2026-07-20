from __future__ import annotations

from datetime import datetime
from sqlalchemy import create_engine, Column, String, Text, Integer, DateTime, JSON
from sqlalchemy.orm import declarative_base, sessionmaker
from loguru import logger

Base = declarative_base()


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), index=True, nullable=False)
    user_query = Column(Text, nullable=False)
    intent = Column(String(64))
    response = Column(Text)
    metadata_ = Column("metadata", JSON)
    created_at = Column(DateTime, default=datetime.utcnow)


class AnalysisReport(Base):
    __tablename__ = "analysis_reports"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), index=True, nullable=False)
    filename = Column(String(256))
    report_markdown = Column(Text)
    charts_json = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)


class Feedback(Base):
    """用户反馈——用于评估分析质量。"""
    __tablename__ = "feedbacks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), index=True, nullable=False)
    rating = Column(Integer)            # 1-5 星评分
    helpful = Column(Integer)           # 1=有帮助, 0=无帮助, NULL=未评价
    comment = Column(Text)              # 用户文字反馈
    created_at = Column(DateTime, default=datetime.utcnow)


from src.config import get_settings

_engine = None
_SessionLocal = None


def get_engine():
    global _engine
    if _engine is None:
        settings = get_settings()
        engine_kwargs = {
            "echo": False,
            "pool_size": 5,
            "max_overflow": 10,
            "pool_pre_ping": True,
        }
        if "sqlite" in settings.database_url:
            engine_kwargs["connect_args"] = {"check_same_thread": False}
        _engine = create_engine(settings.database_url, **engine_kwargs)
        logger.info(f"Database engine initialized: {settings.database_url}")
    return _engine


def get_session():
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=get_engine(), expire_on_commit=False)
    return _SessionLocal()
