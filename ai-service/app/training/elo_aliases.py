"""Which name holds a model's rating, when several names stand for the same model file."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterable
from typing import Any


def _has_tables(conn: sqlite3.Connection | sqlite3.Cursor, required: set[str]) -> bool:
    placeholders = ", ".join("?" * len(required))
    found = {
        row[0]
        for row in conn.execute(
            f"SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ({placeholders})",
            tuple(sorted(required)),
        ).fetchall()
    }
    return found == required


def _held_content(conn: sqlite3.Connection | sqlite3.Cursor, participant_id: str) -> str | None:
    """Return the hash of what the participant's file held when it was last checked, if known."""
    if not _has_tables(conn, {"participants", "model_identities"}):
        return None
    row = conn.execute(
        "SELECT mi.content_sha256 FROM participants p JOIN model_identities mi ON mi.model_path = p.model_path "
        "WHERE p.participant_id = ? ORDER BY mi.last_verified_at DESC, mi.rowid DESC LIMIT 1",
        (participant_id,),
    ).fetchone()
    return row[0] if row else None


def find_participant_by_hash(
    conn: sqlite3.Connection | sqlite3.Cursor, content_sha256: str
) -> str | None:
    """Return the earliest registered participant whose file currently holds content_sha256."""
    if not _has_tables(conn, {"participants", "model_identities"}):
        return None
    row = conn.execute(
        """
        SELECT DISTINCT p.participant_id
        FROM model_identities mi
        JOIN participants p ON mi.model_path = p.model_path
        WHERE mi.content_sha256 = ?
          AND NOT EXISTS (
            SELECT 1 FROM model_identities newer
            WHERE newer.model_path = mi.model_path
              AND (newer.last_verified_at, newer.rowid) > (mi.last_verified_at, mi.rowid)
          )
        ORDER BY p.created_at ASC, p.participant_id ASC
        LIMIT 1
        """,
        (content_sha256,),
    ).fetchone()
    return row[0] if row else None


def has_any_alias_link(conn: sqlite3.Connection | sqlite3.Cursor, participant_id: str) -> bool:
    """Return True if participant_id appears in participant_aliases in either direction."""
    if not _has_tables(conn, {"participant_aliases"}):
        return False
    row = conn.execute(
        "SELECT 1 FROM participant_aliases WHERE alias_participant_id = ? OR primary_participant_id = ? LIMIT 1",
        (participant_id, participant_id),
    ).fetchone()
    return row is not None


def file_held_multiple_contents(
    conn: sqlite3.Connection | sqlite3.Cursor, participant_id: str
) -> bool:
    """Return True if the participant's model_path has recorded more than one distinct content hash."""
    if not _has_tables(conn, {"participants", "model_identities"}):
        return False
    row = conn.execute(
        "SELECT COUNT(DISTINCT mi.content_sha256) "
        "FROM participants p JOIN model_identities mi ON mi.model_path = p.model_path "
        "WHERE p.participant_id = ? AND mi.content_sha256 IS NOT NULL AND mi.content_sha256 != ''",
        (participant_id,),
    ).fetchone()
    return bool(row and row[0] > 1)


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


def attach_match_content_hashes(
    conn: sqlite3.Connection | sqlite3.Cursor,
    participant_ids: Iterable[str],
    metadata: Any,
) -> Any:
    """Return match metadata carrying content_sha256 for players with known contents, without mutating caller dict."""
    hashes: dict[str, str] = {}
    for pid in dict.fromkeys(participant_ids):
        sha = _held_content(conn, pid)
        if isinstance(sha, str) and sha:
            hashes[pid] = sha
    if not hashes:
        return dict(metadata) if isinstance(metadata, dict) else metadata
    if isinstance(metadata, dict):
        updated = dict(metadata)
        updated["content_sha256"] = hashes
        return updated
    if metadata is None:
        return {"content_sha256": hashes}
    return {"unreadable_metadata": metadata, "content_sha256": hashes}


def serialize_match_metadata(value: Any) -> str | None:
    """Serialize match metadata safely for SQLite TEXT storage."""
    if value is None or value == {}:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value)


def parse_match_metadata(raw_metadata: Any) -> tuple[dict[str, Any] | None, dict[str, str], Any]:
    """Parse incoming match metadata, dropping any remote elo_unrated mark.

    Returns (meta_dict_or_none, content_hashes, unreadable_raw_or_none).
    Missing, non-JSON, or non-object metadata yields (None, {}, raw_for_storage).
    """
    if raw_metadata is None:
        return None, {}, None
    if isinstance(raw_metadata, dict):
        meta = dict(raw_metadata)
    elif isinstance(raw_metadata, str):
        try:
            parsed = json.loads(raw_metadata)
        except (ValueError, TypeError):
            return None, {}, raw_metadata
        if not isinstance(parsed, dict):
            return None, {}, raw_metadata
        meta = dict(parsed)
    else:
        return None, {}, json.dumps(raw_metadata, default=repr)

    meta.pop("elo_unrated", None)
    raw_hashes = meta.get("content_sha256")
    hashes: dict[str, str] = {}
    if isinstance(raw_hashes, dict):
        for name, sha in raw_hashes.items():
            if isinstance(name, str) and isinstance(sha, str) and sha:
                hashes[name] = sha
    return meta, hashes, None


def mark_unrated_metadata(meta_dict: dict[str, Any] | None, unreadable_raw: Any, reason: str) -> str:
    """Build JSON metadata marking a match row as elo_unrated while preserving existing/unreadable metadata."""
    if meta_dict is not None:
        marked = dict(meta_dict)
        marked["elo_unrated"] = reason
        return json.dumps(marked)
    marked = {"elo_unrated": reason}
    if unreadable_raw is not None:
        marked["unreadable_metadata"] = unreadable_raw
    return json.dumps(marked)


def resolve_merge_participant(
    conn: sqlite3.Connection | sqlite3.Cursor,
    participant_id: str,
    match_hashes: dict[str, str],
    has_aliases: bool,
    get_pinned_baseline_rating_fn: Callable[[str], float | None],
) -> tuple[str | None, bool, str | None]:
    """Resolve which rating row a player in a merged match belongs to.

    Returns (target_id_or_none, sync_alias_row, unknown_reason_or_none).
    """
    if get_pinned_baseline_rating_fn(participant_id) is not None:
        return participant_id, False, None

    match_hash = match_hashes.get(participant_id)
    if match_hash:
        held = _held_content(conn, participant_id)
        if held == match_hash:
            target = resolve_participant_alias(conn, participant_id) if has_aliases else participant_id
            return target, target != participant_id, None
        holder = find_participant_by_hash(conn, match_hash)
        if holder is not None:
            target = resolve_participant_alias(conn, holder) if has_aliases else holder
            return target, False, None
        if held is None and not (has_aliases and has_any_alias_link(conn, participant_id)):
            return participant_id, False, None
        return None, False, f"unknown content_sha256 for {participant_id}"

    if (has_aliases and has_any_alias_link(conn, participant_id)) or file_held_multiple_contents(
        conn, participant_id
    ):
        return None, False, f"missing content_sha256 for {participant_id}"
    return participant_id, False, None
