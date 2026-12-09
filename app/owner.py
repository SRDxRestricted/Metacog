"""The single account Metacog runs under.

Metacog is a single-tenant app: notes, workspaces, interviews and skill state
all belong to one account, the one in the ``users`` table. This module is the
one place that rule is defined, so the stores do not each guess at it.

Supporting several accounts needs signed-in identity on the request (a verified
Supabase token) and per-user scoping in every query. That is a larger change
and is tracked separately; until then, a database with zero or more than one
account is refused with a sentence naming the reason.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

_RAG_ROOT = Path(__file__).resolve().parent.parent / "rag"
if str(_RAG_ROOT) not in sys.path:
    sys.path.insert(0, str(_RAG_ROOT))

from sqlalchemy import select  # noqa: E402

from src.database import UserRecord, create_db_engine, session_factory  # noqa: E402


def user_count() -> int:
    """How many accounts exist. Used by /health to make the single-tenant rule visible."""
    engine = create_db_engine()
    with session_factory(engine)() as session:
        return len(list(session.scalars(select(UserRecord.id))))


def owner_id(session) -> uuid.UUID:
    """Return the one account's id, or raise RuntimeError if there is not one."""
    owners = list(
        session.scalars(
            select(UserRecord.id).order_by(UserRecord.created_at).limit(2)
        )
    )

    if not owners:
        raise RuntimeError(
            "No account exists to own this data. Create one account first."
        )

    if len(owners) > 1:
        raise RuntimeError(
            f"Metacog runs for one account, but this database has "
            f"{len(owners)} or more. Remove the extra accounts, or wait for "
            "multi-user support."
        )

    return owners[0]
