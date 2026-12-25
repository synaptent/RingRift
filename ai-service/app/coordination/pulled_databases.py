"""What happens to a game database after it was pulled from another node.

A pulled copy may only be deleted once every game in it is in the canonical database, or
in a newer copy from the same node. Everything here blocks, so call it in a thread.
"""

from __future__ import annotations

import shutil
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from app.config.thresholds import DISK_PRODUCTION_HALT_PERCENT, SQLITE_TIMEOUT
from app.coordination.canonical_replay_check import ReplayRound, accept_copy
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
    import_version,
    read_moves,
    read_start,
    refuse_damaged,
)
from app.db.move_data_validator import MIN_MOVES_REQUIRED
from app.utils.sqlite_utils import connect_safe

SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
FINISHED_STATUSES = ("completed", "finished", "complete", "victory")
MAX_SET_ASIDE = 3

# Copies that are only kept for games that failed the replay check, with their version
_only_failing_games: dict[Path, tuple[int, ...]] = {}
# Why a copy is still there, as the last attempt to merge it said
_why_kept: dict[Path, str] = {}


class PulledDatabaseError(RuntimeError):
    """A pulled database can't be merged or moved. Every file is still where it was."""


def note_problem(db_path: Path, problem: str | None) -> None:
    """Remember why a copy is still there, for the message of check_kept."""
    if problem:
        _why_kept[db_path.resolve()] = problem
    else:
        _why_kept.pop(db_path.resolve(), None)


def _move(db_path: Path, new_path: Path) -> Path:
    old_path = db_path.resolve()
    db_path.rename(new_path)
    note_problem(new_path, _why_kept.pop(old_path, None))
    return new_path


def _sidecars(db_path: Path) -> list[Path]:
    paths = (db_path.with_name(db_path.name + suffix) for suffix in SIDECAR_SUFFIXES)
    return [path for path in paths if path.exists()]


def _find_unsaved(db_path: Path) -> Path | None:
    """Return a file next to a database that may hold games which the database doesn't have.

    macOS's own SQLite leaves a -shm file and an empty -wal behind. They hold none.
    """
    paths = (path for path in _sidecars(db_path) if not path.name.endswith("-shm") and path.stat().st_size)
    return next(paths, None)


def has_unsaved_games(db_path: Path) -> bool:
    """Tell whether games may be in a file next to a database, so that it is not complete alone."""
    return _find_unsaved(db_path) is not None


def delete_pulled(db_path: Path) -> None:
    """Delete a pulled copy, with the files SQLite made next to it."""
    db_path.unlink(missing_ok=True)
    for sidecar in _sidecars(db_path):
        sidecar.unlink(missing_ok=True)


def _count_finished_games(db_path: Path) -> int:
    """Return the number of finished games. Raises if the database is damaged."""
    if not db_path.stat().st_size:  # SQLite would delete a -wal next to it
        raise PulledDatabaseError(f"{db_path} is empty")
    marks = ",".join("?" * len(FINISHED_STATUSES))
    with _open_read_only(db_path) as conn:
        refuse_damaged(conn, db_path)
        return conn.execute(f"SELECT COUNT(*) FROM games WHERE game_status IN ({marks})", FINISHED_STATUSES).fetchone()[0]


def _is_finished(db_path: Path, game_id: str) -> bool:
    with _open_read_only(db_path) as conn:
        row = conn.execute("SELECT game_status FROM games WHERE game_id = ?", (game_id,)).fetchone()
    return row is None or row[0] in FINISHED_STATUSES


def read_game_ids(db_path: Path) -> frozenset[str]:
    """Return the ids of all games in a database, none if it can't be read."""
    try:
        with _open_read_only(db_path) as conn:
            return frozenset(row[0] for row in conn.execute("SELECT game_id FROM games"))
    except (sqlite3.Error, OSError):
        return frozenset()


def fold_wal_in(db_path: Path) -> None:
    """Bring the games in a -wal file into the database, so that it can be moved alone.

    SQLite only leaves WAL mode if no other program has the database open in that mode, and
    then empties or removes the -wal itself. Nothing is deleted here.
    """
    if db_path.with_name(db_path.name + "-journal").exists():
        raise PulledDatabaseError(f"{db_path} has a rollback journal")
    wal = db_path.with_name(db_path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        with db_path.open("rb") as file:
            if file.read(20)[18:] != b"\x02\x02":  # Not in WAL mode, or empty: SQLite would delete the -wal
                raise PulledDatabaseError(f"{wal} doesn't belong to {db_path.name}")
    try:
        # mode=rw, as a database that has just gone must not be made anew
        uri = f"{db_path.resolve().as_uri()}?mode=rw"
        with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as conn:
            mode = conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
    except sqlite3.Error as e:
        raise PulledDatabaseError(f"the -wal of {db_path} can't be brought in: {e}") from e
    if mode != "delete":
        raise PulledDatabaseError(f"{db_path} is in use")
    if unsaved := _find_unsaved(db_path):
        raise PulledDatabaseError(f"{unsaved} is still there")


def _find_new_games(pulled: Path, canonical: Path) -> list[str]:
    """Return the finished games that canonical doesn't have."""
    with _open_read_only(canonical) as target:
        known = {row[0] for row in target.execute("SELECT game_id FROM games")}
    # An unfinished game would keep out its finished version, which has the same id
    finished = ",".join("?" * len(FINISHED_STATUSES))
    with _open_read_only(pulled) as source:
        ids = source.execute(f"SELECT game_id FROM games WHERE game_status IN ({finished})", FINISHED_STATUSES)
        return [game_id for (game_id,) in ids if game_id not in known]


def _copy_new_games(pulled: Path, canonical: Path, passed: dict[str, str]) -> int:
    """Copy the games that passed the replay check, and return how many."""
    merged = 0
    if not passed:
        return merged
    with _open_read_only(pulled) as source, connect_safe(
        canonical, timeout=SQLITE_TIMEOUT, row_factory=None
    ) as target:
        # All in one transaction, so that a failed merge puts the trigger back
        target.execute("BEGIN IMMEDIATE")
        target.execute(DROP_MOVES_TRIGGER)
        known = {row[0] for row in target.execute("SELECT game_id FROM games")}
        columns = ",".join(sorted((_columns(source, "games") & _columns(target, "games")) - {"consolidated_at"}))
        for game_id, fingerprint in passed.items():
            if game_id in known:  # Another program was faster
                continue
            row = source.execute(f"SELECT {columns} FROM games WHERE game_id = ?", (game_id,)).fetchone()
            target.execute("SAVEPOINT pulled_game")
            try:
                target.execute(
                    f"INSERT INTO games ({columns},consolidated_at) VALUES ({','.join('?' * len(row))},?)",
                    (*row, time.time()),
                )
                copy_game_data(source, target, game_id)
                accept_copy(target, game_id, fingerprint)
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


def merge_pulled(pulled: Path, canonical: Path, replay: ReplayRound | None = None) -> tuple[int, str | None]:
    """Merge a pulled database into canonical, which is made if there is none.

    Returns the number of new games, and why the pulled copy must be kept. Only if that
    is None does canonical have every game of it, each read back and compared.
    A game that fails the replay check doesn't get in, so its file is always kept. Pass the
    same replay for all files of a round, as they share its time.
    """
    merged, problem = _merge_pulled(pulled, canonical, replay)
    note_problem(pulled, problem)
    return merged, problem


def _merge_pulled(pulled: Path, canonical: Path, replay: ReplayRound | None) -> tuple[int, str | None]:
    merged = 0
    try:
        if not _count_finished_games(pulled):
            return 0, "it has no finished game yet"
        ensure_canonical_schema(canonical)
        checked = (replay or ReplayRound(canonical)).check(pulled, _find_new_games(pulled, canonical))
        merged = _copy_new_games(pulled, canonical, checked.passed)
        problem = checked.describe()
        if checked.waiting:
            return merged, problem
        version = import_version(pulled)
        missing = find_game_not_in_canonical(pulled, lambda _board, _players: canonical, except_for=checked.failed)
        if problem and missing is None:
            _only_failing_games[pulled.resolve()] = version
        unfinished = missing is not None and not _is_finished(pulled, missing)
    except (PulledDatabaseError, LostMovesError, sqlite3.Error, OSError) as e:
        return merged, str(e)
    if missing is not None:
        other = f"{canonical.name} doesn't have game {missing} as it is in the pulled copy"
        if unfinished:
            other = f"its game {missing} isn't finished"
        return merged, f"{problem}, and {other}" if problem else other
    return merged, problem or None


def _has_same_rows(old: sqlite3.Connection, new: sqlite3.Connection, game_id: str) -> bool:
    """Tell whether the newer copy has every row of a game unchanged, readable or not."""
    for table in ("games", *_GAME_TABLES, *_OTHER_GAME_TABLES):
        columns = sorted(_columns(old, table))
        if columns:
            query = f"SELECT {','.join(columns)} FROM {table} WHERE game_id = ?"
            rows = Counter(old.execute(query, (game_id,)))
            if rows and not set(columns) <= _columns(new, table):
                return False
            if rows and not rows <= Counter(new.execute(query, (game_id,))):
                return False
    return True


def _has_all_games_of(newer: Path, older: Path) -> bool:
    """Tell whether a newer copy has every game of an older one, or a later point of it."""
    try:
        with _open_read_only(newer) as new, _open_read_only(older) as old:
            if old.execute("PRAGMA integrity_check(1)").fetchone()[0] != "ok":
                return False
            for table in (*_GAME_TABLES, *_OTHER_GAME_TABLES):
                if not _columns(old, table):
                    continue
                without_game = f"SELECT DISTINCT game_id FROM {table} WHERE game_id NOT IN (SELECT game_id FROM games)"
                if not all(_has_same_rows(old, new, game_id) for (game_id,) in old.execute(without_game).fetchall()):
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
    moved = []
    try:
        for path in (*_sidecars(db_path), db_path):
            _move(path, folder / path.name)
            moved.append(path)
    except OSError:
        for path in moved:
            _move(folder / path.name, path)
        folder.rmdir()
        raise
    return folder / db_path.name


def check_kept(kept: Path) -> None:
    """Raise if the next pull couldn't take the place of a kept copy, or stand beside it.

    Called before a download, as its file would otherwise be set aside at every round. The
    limit covers every other reason for that, such as a damaged database. It doesn't count a
    copy of which only games that failed the replay check are missing, as nothing more can
    come of it, and the node's next games may be good. warn_about_failing_files reports them.
    On a nearly full disk they count too, as nothing else limits them.
    """
    older = sorted(kept.parent.glob(f"older-*/{kept.name}"))
    full = ""
    if len(older) >= MAX_SET_ASIDE:
        disk = shutil.disk_usage(kept.parent)
        used = 100 * (disk.total - disk.free) / disk.total
        others = [path for path in older if _only_failing_games.get(path.resolve()) != import_version(path)]
        if used < DISK_PRODUCTION_HALT_PERCENT:
            older = others
        elif len(others) < MAX_SET_ASIDE:
            full = f". The disk is {used:.0f}% full, so copies count too that only lack games which failed the check"
    if len(older) >= MAX_SET_ASIDE:
        reasons = [f"{path.parent.name}: {_why_kept.get(path.resolve(), 'not looked at yet')}" for path in older]
        if more := len(reasons) - MAX_SET_ASIDE:
            reasons[MAX_SET_ASIDE:] = [f"and {more} more"]
        raise PulledDatabaseError(
            f"{len(older)} older copies of {kept.name} are in {kept.parent}. It isn't pulled again before "
            f"their games are merged or somebody has looked at them ({'; '.join(reasons)}){full}"
        )
    if kept.is_symlink():
        raise PulledDatabaseError(f"{kept} is a link, not a copy")
    if kept.exists():
        fold_wal_in(kept)
    elif unsaved := _find_unsaved(kept):
        raise PulledDatabaseError(f"{kept} is gone, but {unsaved.name} may hold its games")


def keep_pulled(fresh: Path, node_dir: Path) -> Path:
    """Keep a copy that couldn't be merged completely, and return its new path.

    It replaces the one kept before from this node only if it has all of its games.
    Otherwise that one is set aside, so that at most one copy is added each time the
    node loses games, rather than one at every pull.
    """
    kept = node_dir / fresh.name
    fold_wal_in(fresh)
    check_kept(kept)
    if kept.exists() and not _has_all_games_of(fresh, kept):
        set_aside(kept, node_dir)
    return _move(fresh, kept)


def kept_databases(node_dir: Path) -> list[Path]:
    """Return the copies of a node's databases that couldn't be merged completely."""
    return sorted([*node_dir.glob("*.db"), *node_dir.glob("older-*/*.db")])
