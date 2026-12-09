"""Persistence for interview sessions.

The interview module plans, runs and scores an interview in memory. This module
writes that run to the ``interview_sessions`` / ``interview_evaluations`` tables
that the migrations already define, so a finished report survives a reload and
can be reopened from a history list. It reuses ``rag/src/database`` for the
engine and the ORM records and never changes them.

A run is stored as one session row (status moving ``created`` → ``in_progress``
→ ``completed``) plus one evaluation row whose ``evaluation_breakdown`` JSONB
column carries the full report the API produced. The report is the artefact the
UI reopens, so keeping it as JSONB means no second table and no schema change.
"""

from __future__ import annotations

import json
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

_RAG_ROOT = Path(__file__).resolve().parent.parent / "rag"
if str(_RAG_ROOT) not in sys.path:
    sys.path.insert(0, str(_RAG_ROOT))

from sqlalchemy import select  # noqa: E402

from src.database import (  # noqa: E402
    InterviewEvaluationRecord,
    InterviewSessionRecord,
    UserRecord,
    WorkspaceRecord,
    create_db_engine,
    session_factory,
)

_ENGINE_LOCK = threading.Lock()
_ENGINE = None


def _engine():
    global _ENGINE
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                _ENGINE = create_db_engine()
    return _ENGINE


def _owner_id(session) -> uuid.UUID:
    owners = list(
        session.scalars(
            select(UserRecord.id).order_by(UserRecord.created_at).limit(2)
        )
    )
    if not owners:
        raise RuntimeError("No account exists to own an interview session.")
    if len(owners) > 1:
        raise RuntimeError("This database has several accounts.")
    return owners[0]


def _interview_workspace_id(session, owner: uuid.UUID) -> uuid.UUID:
    name = "Metacog interviews"
    existing = session.scalar(
        select(WorkspaceRecord.id).where(
            WorkspaceRecord.name == name,
            WorkspaceRecord.created_by == owner,
        )
    )
    if existing is not None:
        return existing
    workspace = WorkspaceRecord(created_by=owner, name=name)
    session.add(workspace)
    session.flush()
    return workspace.id


def create_session(
    *,
    title: str,
    role: str | None = None,
    difficulty: str | None = None,
) -> str:
    """Create a session row and return its id as a string."""
    engine = _engine()
    with session_factory(engine)() as session, session.begin():
        owner = _owner_id(session)
        workspace_id = _interview_workspace_id(session, owner)
        record = InterviewSessionRecord(
            workspace_id=workspace_id,
            user_id=owner,
            title=title[:255],
            role=role,
            difficulty=difficulty,
            status="in_progress",
        )
        from datetime import datetime, timezone

        record.started_at = datetime.now(timezone.utc)
        session.add(record)
        session.flush()
        return str(record.id)


def complete_session(session_id: str, report: dict[str, Any]) -> None:
    """Mark the session completed and store the report in an evaluation row."""
    engine = _engine()
    sid = uuid.UUID(session_id)
    with session_factory(engine)() as session, session.begin():
        record = session.get(InterviewSessionRecord, sid)
        if record is None:
            raise RuntimeError("That interview session does not exist.")
        from datetime import datetime, timezone

        record.status = "completed"
        record.completed_at = datetime.now(timezone.utc)
        record.updated_at = datetime.now(timezone.utc)

        score = report.get("score")
        evaluation = InterviewEvaluationRecord(
            session_id=sid,
            overall_score=score,
            evaluation_breakdown={"report": report},
        )
        session.add(evaluation)


def list_sessions() -> list[dict[str, Any]]:
    """Return the user's sessions, newest first, with the latest score."""
    engine = _engine()
    with session_factory(engine)() as session:
        owner = _owner_id(session)
        rows = list(
            session.scalars(
                select(InterviewSessionRecord)
                .where(InterviewSessionRecord.user_id == owner)
                .order_by(InterviewSessionRecord.created_at.desc())
            )
        )
        result = []
        for row in rows:
            latest = None
            if row.evaluations:
                latest = max(row.evaluations, key=lambda e: e.created_at)
            result.append(
                {
                    "id": str(row.id),
                    "title": row.title,
                    "role": row.role,
                    "difficulty": row.difficulty,
                    "status": row.status,
                    "created_at": row.created_at.isoformat() if row.created_at else "",
                    "completed_at": row.completed_at.isoformat() if row.completed_at else None,
                    "score": float(latest.overall_score) if latest and latest.overall_score is not None else None,
                }
            )
        return result


def get_session(session_id: str) -> dict[str, Any] | None:
    """Return one session with its stored report, or None if it is missing."""
    engine = _engine()
    sid = uuid.UUID(session_id)
    with session_factory(engine)() as session:
        record = session.get(InterviewSessionRecord, sid)
        if record is None:
            return None
        latest = None
        if record.evaluations:
            latest = max(record.evaluations, key=lambda e: e.created_at)
        report = None
        if latest and latest.evaluation_breakdown:
            report = latest.evaluation_breakdown.get("report")
        return {
            "id": str(record.id),
            "title": record.title,
            "role": record.role,
            "difficulty": record.difficulty,
            "status": record.status,
            "created_at": record.created_at.isoformat() if record.created_at else "",
            "completed_at": record.completed_at.isoformat() if record.completed_at else None,
            "report": report,
        }
