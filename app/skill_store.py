"""Persistence for the skill-intelligence page.

The skills page keeps its topics and sessions in ``localStorage``. This module
mirrors that state in Postgres so it survives a cleared browser and can be
shared across devices. It uses its own table (``skill_states``) rather than the
``rag`` mastery tables, because the page's model (topics with dated sessions)
does not map onto them one to one.

The table is created on first use, so no migration is needed.
"""

from __future__ import annotations

import json
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_RAG_ROOT = Path(__file__).resolve().parent.parent / "rag"
if str(_RAG_ROOT) not in sys.path:
    sys.path.insert(0, str(_RAG_ROOT))

from sqlalchemy import DateTime, String, Text, func, select  # noqa: E402
from sqlalchemy.dialects.postgresql import JSONB  # noqa: E402
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column  # noqa: E402

from src.database import UserRecord, create_db_engine, session_factory  # noqa: E402

# Reuse rag's engine factory for DATABASE_URL handling.


class _Base(DeclarativeBase):
    pass


class SkillStateRecord(_Base):
    __tablename__ = "skill_states"

    user_id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    topics: Mapped[Any] = mapped_column(JSONB, nullable=False, server_default="[]")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


_ENGINE_LOCK = threading.Lock()
_ENGINE = None
_INIT_LOCK = threading.Lock()
_INITIALISED = False


def _engine():
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                _ENGINE = create_db_engine()
    return _ENGINE


def _ensure_table() -> None:
    global _INITIALISED
    if _INITIALISED:
        return
    with _INIT_LOCK:
        if _INITIALISED:
            return
        _Base.metadata.create_all(_engine(), tables=[SkillStateRecord.__table__])
        _INITIALISED = True


def _owner_id(session) -> uuid.UUID:
    owners = list(
        session.scalars(
            select(UserRecord.id).order_by(UserRecord.created_at).limit(2)
        )
    )
    if not owners:
        raise RuntimeError("No account exists to own a skill state.")
    if len(owners) > 1:
        raise RuntimeError("This database has several accounts.")
    return owners[0]


def load_topics() -> list[dict[str, Any]]:
    _ensure_table()
    engine = _engine()
    with session_factory(engine)() as session:
        owner = _owner_id(session)
        record = session.get(SkillStateRecord, owner)
        if record is None or not record.topics:
            return []
        return list(record.topics)


def save_topics(topics: list[dict[str, Any]]) -> None:
    _ensure_table()
    engine = _engine()
    with session_factory(engine)() as session, session.begin():
        owner = _owner_id(session)
        record = session.get(SkillStateRecord, owner)
        if record is None:
            record = SkillStateRecord(user_id=owner, topics=topics)
            session.add(record)
        else:
            record.topics = topics
            record.updated_at = datetime.now(timezone.utc)
