"""Which name holds a model's rating, when several names stand for the same model file."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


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


def resolve_model_file_path(model_path: str) -> Path | None:
    """Resolve model_path using the same lookup order as registration."""
    path = Path(model_path)
    if path.exists():
        return path
    for model_dir in (Path("models"), Path("models_essential")):
        candidate = model_dir / path.name
        if candidate.exists():
            return candidate
    return None


def _hash_resolved_file(path: Path) -> tuple[str, int] | None:
    """Compute (sha256_hex, file_size) for an existing file path."""
    try:
        sha256 = hashlib.sha256()
        total_size = 0
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha256.update(chunk)
                total_size += len(chunk)
        return sha256.hexdigest(), total_size
    except OSError as exc:
        logger.warning(f"Could not compute hash for {path}: {exc}")
        return None


def compute_model_file_hash(model_path: str) -> tuple[str, int] | None:
    """Resolve model_path like registration and return (sha256_hex, file_size) or None."""
    resolved = resolve_model_file_path(model_path)
    if resolved is None:
        return None
    return _hash_resolved_file(resolved)


def _latest_stored_identity(
    conn: sqlite3.Connection | sqlite3.Cursor, participant_id: str
) -> tuple[str, str, float | None] | None:
    """Return (model_path, content_sha256, last_verified_at) for the participant's latest stored identity."""
    if not _has_tables(conn, {"participants", "model_identities"}):
        return None
    row = conn.execute(
        "SELECT p.model_path, mi.content_sha256, mi.last_verified_at "
        "FROM participants p JOIN model_identities mi ON mi.model_path = p.model_path "
        "WHERE p.participant_id = ? ORDER BY mi.last_verified_at DESC, mi.rowid DESC LIMIT 1",
        (participant_id,),
    ).fetchone()
    if not row or not row[0] or not row[1]:
        return None
    return row[0], row[1], row[2]


def _held_content(conn: sqlite3.Connection | sqlite3.Cursor, participant_id: str) -> str | None:
    """Return the hash of what the participant's file held when it was last checked, if known."""
    identity = _latest_stored_identity(conn, participant_id)
    return identity[1] if identity else None


def find_participant_by_hash(
    conn: sqlite3.Connection | sqlite3.Cursor,
    content_sha256: str,
    *,
    exclude_participant_id: str | None = None,
) -> str | None:
    """Return the earliest registered participant whose file currently holds content_sha256."""
    if not _has_tables(conn, {"participants", "model_identities"}):
        return None
    if exclude_participant_id is not None:
        row = conn.execute(
            """
            SELECT DISTINCT p.participant_id
            FROM model_identities mi
            JOIN participants p ON mi.model_path = p.model_path
            WHERE mi.content_sha256 = ?
              AND p.participant_id != ?
              AND NOT EXISTS (
                SELECT 1 FROM model_identities newer
                WHERE newer.model_path = mi.model_path
                  AND (newer.last_verified_at, newer.rowid) > (mi.last_verified_at, mi.rowid)
              )
            ORDER BY p.created_at ASC, p.participant_id ASC
            LIMIT 1
            """,
            (content_sha256, exclude_participant_id),
        ).fetchone()
    else:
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
                if primary in seen:
                    return min(seen[seen.index(primary):])
                seen.append(primary)
                break
        else:
            return current


def find_rating_in_other_database(
    conn: sqlite3.Connection | sqlite3.Cursor, other: sqlite3.Connection, participant_id: str
) -> tuple[str | None, str]:
    """Find the name that holds this participant's rating in another database.

    A reused name such as ringrift_best_* can stand for another model there, so the content
    decides. If no name there holds this model, the name decides, because without a rating
    the model would count as a new one.

    Returns:
        The name that the model has there (None if it has none), and the name with the rating.
    """
    known_as: str | None = participant_id
    here, there = _held_content(conn, participant_id), _held_content(other, participant_id)
    if here is not None and here != there:
        known_as = find_participant_by_hash(other, here)
        if known_as is None and there is None:
            known_as = participant_id
    source = known_as or participant_id
    if _has_tables(other, {"participant_aliases"}):
        source = resolve_participant_alias(other, source)
    return known_as, source


def sync_participant_model_identity(
    conn: sqlite3.Connection | sqlite3.Cursor,
    participant_id: str,
    model_path: str,
    content_sha256: str,
    *,
    file_size: int | None = None,
    verified_at: float | None = None,
    sync_aliases: bool = True,
) -> str | None:
    """Record a verified file hash and, when requested, update participant aliases like register_model.

    Returns the primary participant_id linked to participant_id, if any.
    """
    ts = time.time() if verified_at is None else verified_at
    linked_primary: str | None = None

    if sync_aliases and _has_tables(conn, {"participant_aliases"}):
        conn.execute(
            "DELETE FROM participant_aliases "
            "WHERE (alias_participant_id = ? OR primary_participant_id = ?) AND content_sha256 != ?",
            (participant_id, participant_id, content_sha256),
        )
        existing = find_participant_by_hash(
            conn, content_sha256, exclude_participant_id=participant_id
        )
        if existing and resolve_participant_alias(conn, existing) != participant_id:
            conn.execute(
                "INSERT INTO participant_aliases "
                "(primary_participant_id, alias_participant_id, content_sha256) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(primary_participant_id, alias_participant_id) DO UPDATE SET "
                "content_sha256 = excluded.content_sha256, created_at = strftime('%s', 'now')",
                (existing, participant_id, content_sha256),
            )
            linked_primary = existing

    if _has_tables(conn, {"model_identities"}):
        existing_row = conn.execute(
            "SELECT rowid, first_seen_at FROM model_identities "
            "WHERE model_path = ? AND content_sha256 = ?",
            (model_path, content_sha256),
        ).fetchone()
        if existing_row is not None:
            row_id, first_seen_at = existing_row[0], existing_row[1]
            same_ts_newer = conn.execute(
                "SELECT 1 FROM model_identities "
                "WHERE model_path = ? AND last_verified_at = ? AND rowid > ? LIMIT 1",
                (model_path, ts, row_id),
            ).fetchone()
            if same_ts_newer is not None:
                conn.execute("DELETE FROM model_identities WHERE rowid = ?", (row_id,))
                conn.execute(
                    "INSERT INTO model_identities "
                    "(model_path, content_sha256, file_size, first_seen_at, last_verified_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (model_path, content_sha256, file_size, first_seen_at, ts),
                )
            else:
                conn.execute(
                    "UPDATE model_identities "
                    "SET file_size = COALESCE(?, file_size), last_verified_at = ? "
                    "WHERE rowid = ?",
                    (file_size, ts, row_id),
                )
        else:
            conn.execute(
                "INSERT INTO model_identities (model_path, content_sha256, file_size, last_verified_at) "
                "VALUES (?, ?, ?, ?)",
                (model_path, content_sha256, file_size, ts),
            )

    return linked_primary


def refresh_match_content_hashes(
    conn_read: sqlite3.Connection | sqlite3.Cursor,
    commit_fn: Callable[[Callable[[sqlite3.Connection], Any]], Any],
    participant_ids: Iterable[str],
) -> dict[str, str]:
    """Verify current on-disk hashes for participants before ratings are read.

    Hashing happens outside any write transaction. Unchanged files cost only
    stat()+lstat() with zero reads. Missing or unreadable changed files are
    omitted (never reusing an old hash), and failures never stop match recording.
    """
    verified: dict[str, str] = {}
    for pid in dict.fromkeys(participant_ids):
        try:
            identity = _latest_stored_identity(conn_read, pid)
            if identity is None:
                continue
            model_path, stored_hash, last_verified_at = identity
            resolved = resolve_model_file_path(model_path)
            if resolved is None:
                continue
            try:
                st = os.stat(resolved)
                lst = os.lstat(resolved)
            except OSError:
                continue
            file_ctime = max(st.st_ctime, lst.st_ctime)
            if last_verified_at is not None and file_ctime < last_verified_at:
                verified[pid] = stored_hash
                continue

            # Capture timestamp before reading so a concurrent replacement while
            # hashing is still detected on the next match.
            verified_at = time.time()
            hashed = _hash_resolved_file(resolved)
            if hashed is None:
                continue
            new_hash, file_size = hashed
            content_changed = new_hash != stored_hash
            commit_fn(
                lambda write_conn, _pid=pid, _mp=model_path, _nh=new_hash, _fs=file_size, _ts=verified_at, _chg=content_changed: sync_participant_model_identity(
                    write_conn,
                    _pid,
                    _mp,
                    _nh,
                    file_size=_fs,
                    verified_at=_ts,
                    sync_aliases=_chg,
                )
            )
            verified[pid] = new_hash
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Could not refresh model identity for {pid}: {exc}")
    return verified


def refresh_known_content_hashes(conn: sqlite3.Connection) -> set[str]:
    """Check the files of all known models, as before a match. Call it outside a transaction.

    Returns the names whose file is there but could not be checked. What they hold is unknown.
    """
    if not _has_tables(conn, {"participants", "model_identities"}):
        return set()

    def commit(fn: Callable[[sqlite3.Connection], Any]) -> None:
        conn.execute("BEGIN IMMEDIATE")
        try:
            fn(conn)
            conn.execute("COMMIT")
        except Exception:
            conn.rollback()
            raise

    def exists(model_path: str) -> bool:
        try:
            return resolve_model_file_path(model_path) is not None
        except OSError:
            return True

    paths = dict(conn.execute(
        "SELECT participant_id, model_path FROM participants "
        "WHERE model_path IN (SELECT model_path FROM model_identities)"
    ).fetchall())
    checked = refresh_match_content_hashes(conn, commit, paths)
    return {name for name, path in paths.items() if name not in checked and exists(path)}


def merge_match_content_hashes(metadata: Any, hashes: dict[str, str]) -> Any:
    """Return match metadata with verified content_sha256 attached, never mutating caller's dict."""
    if not hashes:
        return dict(metadata) if isinstance(metadata, dict) else metadata
    if isinstance(metadata, dict):
        updated = dict(metadata)
        updated["content_sha256"] = dict(hashes)
        return updated
    if metadata is None:
        return {"content_sha256": dict(hashes)}
    return {"unreadable_metadata": metadata, "content_sha256": dict(hashes)}


def attach_match_content_hashes(
    conn: sqlite3.Connection | sqlite3.Cursor,
    participant_ids: Iterable[str],
    metadata: Any,
) -> Any:
    """Return match metadata with content_sha256 for players with known stored contents, never mutating caller's dict."""
    hashes: dict[str, str] = {}
    for pid in dict.fromkeys(participant_ids):
        held = _held_content(conn, pid)
        if held:
            hashes[pid] = held
    return merge_match_content_hashes(metadata, hashes)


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
