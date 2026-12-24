"""What happens to a game database after it was pulled from another node.

A pulled copy may only be deleted once every game in it is in the canonical database, or
in a newer copy from the same node. Everything here blocks, so call it in a thread.
"""

from __future__ import annotations

import os
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from app.config.thresholds import SQLITE_TIMEOUT
from app.coordination.canonical_schema import (
    _GAME_TABLES,
    _OTHER_GAME_TABLES,
    CREATE_MOVES_TRIGGER,
    DROP_MOVES_TRIGGER,
    LostMovesError,
    _columns,
    _is_same_game,
    _open_read_only,
    copy_game_data,
    ensure_canonical_schema,
    find_game_not_in_canonical,
    read_moves,
    read_start,
    refuse_damaged,
)
from app.db.move_data_validator import MIN_MOVES_REQUIRED
from app.utils.sqlite_utils import connect_safe

SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
FINISHED_STATUSES = ("completed", "finished", "victory")


class PulledDatabaseError(RuntimeError):
    """A pulled database can't be merged or moved. Every file is still where it was."""


def _sidecars(db_path: Path) -> list[Path]:
    paths = (db_path.with_name(db_path.name + suffix) for suffix in SIDECAR_SUFFIXES)
    return [path for path in paths if path.exists()]


def delete_pulled(db_path: Path) -> None:
    """Delete a pulled copy, with the files SQLite made next to it."""
    db_path.unlink(missing_ok=True)
    for sidecar in _sidecars(db_path):
        sidecar.unlink(missing_ok=True)


def _count_games(db_path: Path) -> tuple[int, int]:
    """Return the number of all games and of the finished ones. Raises if the database is damaged."""
    marks = ",".join("?" * len(FINISHED_STATUSES))
    with _open_read_only(db_path) as conn:
        refuse_damaged(conn, db_path)
        query = f"SELECT COUNT(*), COUNT(CASE WHEN game_status IN ({marks}) THEN 1 END) FROM games"
        return conn.execute(query, FINISHED_STATUSES).fetchone()


def _fold_wal_in(db_path: Path) -> None:
    """Bring the games in a -wal file into the database, so that it can be moved alone.

    SQLite only leaves WAL mode, and removes the -wal and -shm files itself, if no other
    program has the database open in that mode.
    """
    if db_path.with_name(db_path.name + "-journal").exists():
        raise PulledDatabaseError(f"{db_path} has a rollback journal")
    try:
        with closing(sqlite3.connect(str(db_path), timeout=5.0)) as conn:
            mode = conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
    except sqlite3.Error as e:
        raise PulledDatabaseError(f"the -wal of {db_path} can't be brought in: {e}") from e
    if mode != "delete":
        raise PulledDatabaseError(f"{db_path} is in use")
    for sidecar in _sidecars(db_path):
        if not sidecar.name.endswith("-shm") and sidecar.stat().st_size:
            raise PulledDatabaseError(f"{sidecar} isn't empty")
    # What is left is older than this database, which no longer uses such files
    for sidecar in _sidecars(db_path):
        sidecar.unlink(missing_ok=True)


def _refuse_old_sidecars(canonical: Path) -> None:
    """Refuse to fill a missing or empty canonical database whose games may be in its -wal file."""
    if _sidecars(canonical):
        raise PulledDatabaseError(f"{canonical} has no games, but {_sidecars(canonical)[0].name} may hold them")


def _make_canonical(pulled: Path, canonical: Path) -> None:
    """Make a pulled database the canonical one, where there is none yet."""
    _refuse_old_sidecars(canonical)
    _fold_wal_in(pulled)
    try:
        # Unlike a rename, this fails if another program has just made the canonical database
        os.link(pulled, canonical)
    except OSError as e:
        raise PulledDatabaseError(f"{pulled} can't become {canonical}: {e}") from e
    try:
        pulled.unlink()
    except OSError:
        canonical.unlink()  # Only its second name. Under two names, SQLite would mix up its -wal files
        raise


def _copy_new_games(pulled: Path, canonical: Path) -> int:
    """Copy the finished games that canonical doesn't have, and return how many."""
    merged = 0
    with _open_read_only(pulled) as source, connect_safe(
        canonical, timeout=SQLITE_TIMEOUT, row_factory=None
    ) as target:
        # All in one transaction, so that a failed merge puts the trigger back
        target.execute("BEGIN IMMEDIATE")
        target.execute(DROP_MOVES_TRIGGER)
        known = {row[0] for row in target.execute("SELECT game_id FROM games")}
        columns = ",".join(sorted((_columns(source, "games") & _columns(target, "games")) - {"consolidated_at"}))
        # An unfinished game would keep out its finished version, which has the same id
        finished = ",".join("?" * len(FINISHED_STATUSES))
        ids = source.execute(
            f"SELECT game_id FROM games WHERE game_status IN ({finished})", FINISHED_STATUSES
        ).fetchall()
        for (game_id,) in ids:
            if game_id in known:
                continue
            row = source.execute(f"SELECT {columns} FROM games WHERE game_id = ?", (game_id,)).fetchone()
            target.execute("SAVEPOINT pulled_game")
            try:
                target.execute(
                    f"INSERT INTO games ({columns},consolidated_at) VALUES ({','.join('?' * len(row))},?)",
                    (*row, time.time()),
                )
                copy_game_data(source, target, game_id)
                complete = len(read_moves(target, game_id)) >= MIN_MOVES_REQUIRED
            except Exception:  # Any error, or a part of the game would stay
                if not target.in_transaction:
                    raise  # SQLite has undone the whole transaction, not just this game
                complete = False
            if not complete:
                target.execute("ROLLBACK TO pulled_game")
            target.execute("RELEASE pulled_game")
            merged += complete
        target.execute(CREATE_MOVES_TRIGGER)
        target.commit()
    return merged


def merge_pulled(pulled: Path, canonical: Path) -> tuple[int, str | None]:
    """Merge a pulled database into canonical, or make it canonical if there is none.

    Returns the number of new games, and why the pulled copy must be kept. Only if that
    is None does canonical have every game of it, each read back and compared.
    """
    merged = 0
    try:
        if canonical.exists() and pulled.samefile(canonical):
            return 0, None  # Interrupted after it became canonical, before its old name was removed
        games, finished = _count_games(pulled)
        if not canonical.exists():
            if games == finished:
                _make_canonical(pulled, canonical)
                return games, None
            # As canonical, it would keep out the finished versions of its unfinished games
            if not finished:
                return 0, "it has no finished game yet"
            _refuse_old_sidecars(canonical)
        elif not canonical.stat().st_size:
            _refuse_old_sidecars(canonical)
        ensure_canonical_schema(canonical)
        merged = _copy_new_games(pulled, canonical)
        missing = find_game_not_in_canonical(pulled, lambda _board, _players: canonical)
    except (PulledDatabaseError, LostMovesError, sqlite3.Error, OSError) as e:
        return merged, str(e)
    if missing is not None:
        return merged, f"{canonical.name} doesn't have game {missing} as it is in the pulled copy"
    return merged, None


def _has_same_rows(old: sqlite3.Connection, new: sqlite3.Connection, game_id: str) -> bool:
    """Tell whether two copies have exactly the same rows of a game, readable or not."""
    for table in ("games", *_GAME_TABLES, *_OTHER_GAME_TABLES):
        columns = sorted(_columns(old, table))
        if columns != sorted(_columns(new, table)):
            return False
        if columns:
            query = f"SELECT {','.join(columns)} FROM {table} WHERE game_id = ?"
            if Counter(old.execute(query, (game_id,))) != Counter(new.execute(query, (game_id,))):
                return False
    return True


def _has_all_games_of(newer: Path, older: Path) -> bool:
    """Tell whether a newer copy has every game of an older one, or a later point of it."""
    try:
        with _open_read_only(newer) as new, _open_read_only(older) as old:
            if old.execute("PRAGMA integrity_check(1)").fetchone()[0] != "ok":
                return False
            if old.execute(
                "SELECT 1 FROM game_moves WHERE game_id NOT IN (SELECT game_id FROM games) LIMIT 1"
            ).fetchone():
                return False
            known = {row[0] for row in new.execute("SELECT game_id FROM games")}
            for game_id, status in old.execute("SELECT game_id, game_status FROM games").fetchall():
                if game_id not in known:
                    return False
                if _is_same_game(old, new, game_id) or _has_same_rows(old, new, game_id):
                    continue
                if status in FINISHED_STATUSES:
                    return False
                rows = old.execute("SELECT COUNT(*) FROM game_moves WHERE game_id = ?", (game_id,)).fetchone()[0]
                moves = read_moves(old, game_id)
                if len(moves) != rows or read_moves(new, game_id)[:rows] != moves:
                    return False
                start = read_start(old, game_id)
                if start is not None and start != read_start(new, game_id):
                    return False
        return True
    except (sqlite3.Error, OSError, ValueError, TypeError, AttributeError, EOFError):
        return False


def set_aside(db_path: Path, node_dir: Path) -> Path:
    """Move a copy into a new folder of its own, under its name, and return its new path."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    number = 0
    while True:
        folder = node_dir / (f"older-{stamp}-{number}" if number else f"older-{stamp}")
        try:
            folder.mkdir()
            break
        except FileExistsError:
            number += 1
    for sidecar in _sidecars(db_path):
        sidecar.rename(folder / sidecar.name)
    return db_path.rename(folder / db_path.name)


def keep_pulled(fresh: Path, node_dir: Path) -> Path:
    """Keep a copy that couldn't be merged completely, and return its new path.

    It replaces the one kept before from this node only if it has all of its games.
    Otherwise that one is set aside, so that at most one copy is added each time the
    node loses games, rather than one at every pull.
    """
    kept = node_dir / fresh.name
    _fold_wal_in(fresh)
    if kept.exists():
        _fold_wal_in(kept)
        if not _has_all_games_of(fresh, kept):
            set_aside(kept, node_dir)
    return fresh.replace(kept)


def kept_databases(node_dir: Path) -> list[Path]:
    """Return the copies of a node's databases that couldn't be merged completely."""
    return sorted([*node_dir.glob("*.db"), *node_dir.glob("older-*/*.db")])
