from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Generator

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Index,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

from fraud_detection.config import load_config, resolve_path


def get_database_url() -> str:
    env_url = os.getenv("DATABASE_URL")
    if env_url:
        return env_url
    cfg = load_config()
    default_url = cfg["database"]["default_url"]
    if default_url.startswith("sqlite:///./"):
        rel = default_url.replace("sqlite:///./", "", 1)
        abs_path = resolve_path(rel)
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{abs_path.as_posix()}"
    return default_url


class Base(DeclarativeBase):
    pass


class TransactionRecord(Base):
    __tablename__ = "transactions"
    __table_args__ = (
        Index("ix_tx_card_time", "card1", "transaction_dt"),
        Index("ix_tx_domain_time", "p_emaildomain", "transaction_dt"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_id = Column(Integer, unique=True, nullable=False, index=True)
    transaction_dt = Column(BigInteger, nullable=False, index=True)
    transaction_amt = Column(Float, nullable=False)
    product_cd = Column(String(16), nullable=True)
    card1 = Column(Integer, nullable=True, index=True)
    card2 = Column(Float, nullable=True)
    addr1 = Column(Float, nullable=True)
    p_emaildomain = Column(String(128), nullable=True, index=True)
    r_emaildomain = Column(String(128), nullable=True)
    raw_features = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    predictions = relationship("PredictionRecord", back_populates="transaction", cascade="all, delete-orphan")


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_pk = Column(Integer, ForeignKey("transactions.id"), nullable=False, index=True)
    transaction_id = Column(Integer, nullable=False, index=True)
    score = Column(Float, nullable=False, index=True)
    threshold_used = Column(Float, nullable=False)
    is_flagged = Column(Boolean, nullable=False, index=True)
    model_version = Column(String(64), nullable=False)
    reasons = Column(JSON, nullable=False, default=list)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    transaction = relationship("TransactionRecord", back_populates="predictions")
    review = relationship("ReviewRecord", back_populates="prediction", uselist=False, cascade="all, delete-orphan")


class ReviewRecord(Base):
    __tablename__ = "reviews"

    id = Column(Integer, primary_key=True, autoincrement=True)
    prediction_id = Column(Integer, ForeignKey("predictions.id"), unique=True, nullable=False, index=True)
    status = Column(String(32), nullable=False, default="pending")
    reviewer = Column(String(64), nullable=True)
    notes = Column(Text, nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    prediction = relationship("PredictionRecord", back_populates="review")


def create_db_engine(database_url: str | None = None):
    url = database_url or get_database_url()
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, pool_pre_ping=True)


_engine = None
_SessionLocal = None


def init_db(database_url: str | None = None) -> None:
    global _engine, _SessionLocal
    _engine = create_db_engine(database_url)
    _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_engine)
    Base.metadata.create_all(bind=_engine)


def get_session_factory():
    global _engine, _SessionLocal
    if _SessionLocal is None:
        init_db()
    return _SessionLocal


def get_db() -> Generator[Session, None, None]:
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def dispose_db() -> None:
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None
