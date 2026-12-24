"""Which name holds a model's rating, when several names stand for the same model file."""

from __future__ import annotations

import sqlite3


def _held_content(conn: sqlite3.Connection | sqlite3.Cursor, participant_id: str) -> str | None:
    """Return the hash of what the participant's file held when it was last checked, if known."""
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ('participants', 'model_identities')"
        ).fetchall()
    }
    if tables != {"participants", "model_identities"}:
        return None
    row = conn.execute(
        "SELECT mi.content_sha256 FROM participants p JOIN model_identities mi ON mi.model_path = p.model_path "
        "WHERE p.participant_id = ? ORDER BY mi.last_verified_at DESC, mi.rowid DESC LIMIT 1",
        (participant_id,),
    ).fetchone()
    return row[0] if row else None


def resolve_participant_alias(conn: sqlite3.Connection | sqlite3.Cursor, participant_id: str) -> str:
    """Follow the links from a name to the name that holds its rating.

    A link counts only while both names still hold the content it was made for: names such as
    ringrift_best_* are reused, and a database can hold links from before they changed. Names
    linked in a loop all resolve to the first one in sort order.
    """
    seen = [participant_id]
    while True:
        current = seen[-1]
        held = _held_content(conn, current)
        for primary, content in conn.execute(
            "SELECT primary_participant_id, content_sha256 FROM participant_aliases "
            "WHERE alias_participant_id = ? ORDER BY rowid DESC",
            (current,),
        ).fetchall():
            if held in (None, content) and _held_content(conn, primary) in (None, content):
                break
        else:
            return current
        if primary in seen:
            return min(seen[seen.index(primary):])
        seen.append(primary)
