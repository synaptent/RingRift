"""The replay check for games on their way into a canonical database.

A game only gets in if it passes the same check as in the training export: it replays
completely under today's rules and ends as recorded (app/training/replay_filter.py). A game
that fails stays in its file, which is only read here. Its id and the reason are logged, and
kept in the table replay_checks of the canonical database, so that it isn't replayed again
in every round. A changed record, or a new version of the check, is looked at again.

A game that is marked as different under the TypeScript rules fails too, without a replay.
The export doesn't look at that mark.

Everything here blocks, so call it in a thread.
"""

from __future__ import annotations

import hashlib
import logging
import math
import sqlite3
import time
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config.coordination_defaults import _env_float
from app.config.thresholds import SQLITE_TIMEOUT
from app.coordination.canonical_schema import (
    _columns,
    _open_read_only,
    find_columns_left_out,
    import_version,
    refuse_damaged_file,
    refused_mark,
)
from app.db.replay_serialization import _decompress_json, _deserialize_move, _deserialize_state
from app.utils.sqlite_utils import connect_safe

logger = logging.getLogger(__name__)

# The daemons run inside the master loop, which would otherwise become slow. The games that
# are left follow in the next round. 1,000 games take from 1 minute (square8, 2 players) to
# about half an hour (hexagonal).
SECONDS_PER_ROUND = _env_float("RINGRIFT_CONSOLIDATION_REPLAY_SECONDS", 60.0)
# Files with failing games are never deleted by themselves, so somebody has to notice them
WARN_ABOVE_GB = _env_float("RINGRIFT_FAILING_GAMES_WARN_GB", 20.0)
NO_LIMIT = math.inf  # For a program that somebody starts by hand and waits for
SAVE_EVERY_SECONDS = 60.0

CHECK_FAILED = "check_error"  # The check itself broke off. Not remembered

_READ_ERRORS = (ValueError, TypeError, KeyError, OSError, EOFError, zlib.error)

# What the last look at each file found, for each canonical database it has games for: the
# version of the file and of the check, and the reason for each game that failed. As long as
# the version is the same, these games aren't even read again.
_files_with_failing_games: dict[tuple[Path, Path], tuple[tuple[int, ...], dict[str, str]]] = {}
_files_with_waiting_games: dict[tuple[Path, Path], int] = {}


class ChangedGameError(sqlite3.IntegrityError):
    """The copy of a game isn't what was checked."""


def _fingerprint(conn: sqlite3.Connection, game_id: str) -> str:
    """Return a hash of everything in a game's record that the check looks at."""
    digest = hashlib.sha256()
    for table, *wanted in (
        ("games", "board_type", "num_players", "total_moves", "winner"),
        ("game_moves", "move_number", "player", "move_json"),
        ("game_initial_state", "initial_state_json", "compressed"),
        ("game_state_snapshots", "move_number", "state_json", "compressed"),
    ):
        digest.update(table.encode())
        known = _columns(conn, table)
        if not known:
            continue
        columns = [column if column in known else "NULL" for column in wanted]
        if wanted[-1] == "compressed":  # Tables of earlier versions don't have it, and hold plain text
            columns[-1] = f"COALESCE({columns[-1]}, 0)"
        # Rows may have the same number, in a table without a primary key
        order = ",".join(str(place) for place in range(1, len(wanted) + 1))
        query = f"SELECT {','.join(columns)} FROM {table} WHERE game_id = ? ORDER BY {order}"
        for row in conn.execute(query, (game_id,)):
            digest.update(repr(tuple(row)).encode())
    # Only a mark that keeps the game out, so that other games keep the results they have
    digest.update((refused_mark(conn, game_id) or "").encode())
    return digest.hexdigest()


def find_problem(conn: sqlite3.Connection, game_id: str) -> str | None:
    """Check a game's mark, and then the game as the export does. Return the first problem, or None."""
    from app.models import BoardType
    from app.training.initial_state import create_initial_state
    from app.training.replay_filter import (
        UNREADABLE_MOVES,
        UNREADABLE_POSITION,
        game_problem,
        with_right_board_size,
    )

    if mark := refused_mark(conn, game_id):
        return f"marked_{mark}"
    if "move_json" not in _columns(conn, "game_moves"):
        return UNREADABLE_MOVES
    rows = conn.execute("SELECT move_json FROM game_moves WHERE game_id = ? ORDER BY move_number", (game_id,))
    try:
        moves = [_deserialize_move(row[0]) for row in rows.fetchall()]
    except _READ_ERRORS:
        return UNREADABLE_MOVES
    try:
        row = None
        if columns := _columns(conn, "game_initial_state"):
            if "initial_state_json" not in columns:
                return UNREADABLE_POSITION
            compressed = "compressed" if "compressed" in columns else "0"
            row = conn.execute(
                f"SELECT initial_state_json, {compressed} FROM game_initial_state WHERE game_id = ?", (game_id,)
            ).fetchone()
        if row:
            start = _deserialize_state(_decompress_json(row[0]) if row[1] else row[0])
        else:  # As GameReplayDB does
            board, players = conn.execute(
                "SELECT board_type, num_players FROM games WHERE game_id = ?", (game_id,)
            ).fetchone()
            start = create_initial_state(BoardType(board), num_players=players)
        start = with_right_board_size(start)
    except _READ_ERRORS:
        return UNREADABLE_POSITION
    return game_problem(conn, game_id, start, moves)


def _describe(failed: Counter[str], waiting: int, files_with_errors: int = 0) -> str:
    """Say how many games didn't get in, or return an empty text."""
    parts = []
    if failed:
        reasons = ", ".join(f"{reason} {count}" for reason, count in failed.most_common())
        parts.append(f"{sum(failed.values())} games fail the replay check ({reasons})")
    if waiting:
        parts.append(f"{waiting} games are waiting for the replay check")
    if files_with_errors:
        parts.append(f"{files_with_errors} files couldn't be read or merged")
    return ", ".join(parts)


@dataclass
class CheckedGames:
    """What the check found in one file."""

    passed: dict[str, str] = field(default_factory=dict)  # Game id -> fingerprint, for accept_copy
    failed: dict[str, str] = field(default_factory=dict)  # Game id -> reason
    waiting: int = 0  # Games that no time was left for. They have neither passed nor failed

    def describe(self) -> str:
        return _describe(Counter(self.failed.values()), self.waiting)


class ReplayRound:
    """The check of all games that one round wants to bring into one canonical database."""

    def __init__(self, canonical_db: Path, seconds: float | None = None):
        """Take a canonical database that has its tables.

        seconds is the limit for reading and replaying the games. The game it is at is finished.
        Looking for damage doesn't count, as it reads a whole file, but only once until that changes.
        """
        self.canonical_db = canonical_db
        self.seconds_left = SECONDS_PER_ROUND if seconds is None else seconds
        self.failed: Counter[str] = Counter()  # Games left out, by reason
        self.waiting = 0
        # Files that an error kept from being looked at or merged. The caller adds those of its own errors
        self.files_with_errors: set[Path] = set()
        self._results: dict[tuple[str, str], str | None] | None = None

    def check(self, source_db: Path, game_ids: list[str]) -> CheckedGames:
        """Check these games of a file.

        Only reads the file, and locks the canonical database just for noting the results.
        Raises sqlite3.Error if the file is damaged.
        """
        from app.training.replay_filter import REPLAY_FILTER_VERSION

        found = CheckedGames()
        where = (self.canonical_db.resolve(), source_db.resolve())
        version: tuple[int, ...] = ()
        if game_ids:
            news: dict[tuple[str, str], str | None] = {}
            try:
                # Before the look, so that a change during it isn't missed next time
                version = (REPLAY_FILTER_VERSION, *import_version(source_db))
                last_version, last_failed = _files_with_failing_games.get(where, ((), {}))
                # New games first, or those that failed could use up the time of every round
                game_ids = sorted(game_ids, key=last_failed.__contains__)
                unchanged = last_failed if last_version == version else {}
                with _open_read_only(source_db) as source:
                    try:
                        self._check_games(source, source_db, game_ids, unchanged, found, news)
                    finally:
                        self._save(source_db, news)
                    if found.passed:
                        self._warn_about_columns_left_out(source, source_db)
            except Exception:
                self.files_with_errors.add(source_db)
                raise
        self.failed.update(found.failed.values())
        self.waiting += found.waiting
        if found.failed:
            _files_with_failing_games[where] = (version, found.failed)
        else:
            _files_with_failing_games.pop(where, None)
        if found.waiting:
            _files_with_waiting_games[where] = found.waiting
        else:
            _files_with_waiting_games.pop(where, None)
        if text := found.describe():
            logger.warning(f"Not in {self.canonical_db.name} from {source_db}: {text}. They stay in that file")
        return found

    def _check_games(
        self,
        source: sqlite3.Connection,
        source_db: Path,
        game_ids: list[str],
        unchanged: dict[str, str],
        found: CheckedGames,
        news: dict[tuple[str, str], str | None],
    ) -> None:
        from app.training.replay_filter import UNREADABLE_MOVES

        known = self._known_results()
        saved_at = time.monotonic()
        looked_for_damage = False
        for game_id in game_ids:
            if unchanged.get(game_id, CHECK_FAILED) != CHECK_FAILED:
                found.failed[game_id] = unchanged[game_id]
                continue
            if self.seconds_left <= 0:
                found.waiting += 1
                continue
            started = time.monotonic()
            source.execute("BEGIN")  # So that all of a game is read from one state of the file
            try:
                try:
                    key = (game_id, _fingerprint(source, game_id))
                except (sqlite3.Error, ValueError) as e:
                    key = None
                    # An OperationalError may pass, such as one of the disk
                    unreadable = CHECK_FAILED if isinstance(e, sqlite3.OperationalError) else UNREADABLE_MOVES
                if not looked_for_damage and not known.get(key):
                    # Only now, as it reads the whole file. Damage could hide moves.
                    before = time.monotonic()
                    try:
                        refuse_damaged_file(source_db)
                    finally:
                        started += time.monotonic() - before
                    looked_for_damage = True
                if key is None:
                    problem = unreadable
                elif key in known:
                    problem = known[key]
                else:
                    try:
                        problem = known[key] = news[key] = find_problem(source, game_id)
                    except Exception as e:  # noqa: BLE001 - one game must not keep out all others of the file
                        logger.warning(f"Replay check of {game_id} of {source_db} broke off: {e!r}")
                        problem = CHECK_FAILED
                    if problem is not None:
                        logger.info(f"Replay check: {game_id} of {source_db} fails: {problem}")
            finally:
                source.rollback()
                self.seconds_left -= time.monotonic() - started
            if problem is None:
                found.passed[game_id] = key[1]
            else:
                found.failed[game_id] = problem
            if time.monotonic() - saved_at > SAVE_EVERY_SECONDS:
                self._save(source_db, news)
                news.clear()
                saved_at = time.monotonic()

    def _warn_about_columns_left_out(self, source: sqlite3.Connection, source_db: Path) -> None:
        """Say which columns of a file won't get into canonical with its games."""
        with _open_read_only(self.canonical_db) as canonical:
            columns = find_columns_left_out(source, canonical)
        if columns:
            logger.warning(f"{self.canonical_db.name} has no column for {', '.join(columns)} of {source_db}")

    def _known_results(self) -> dict[tuple[str, str], str | None]:
        """Return what this version of the check found earlier, by game id and fingerprint."""
        from app.training.replay_filter import REPLAY_FILTER_VERSION

        if self._results is None:
            with _open_read_only(self.canonical_db) as conn:
                self._results = {
                    (game_id, fingerprint): problem
                    for game_id, fingerprint, problem in conn.execute(
                        "SELECT game_id, fingerprint, problem FROM replay_checks WHERE replay_filter_version = ?",
                        (REPLAY_FILTER_VERSION,),
                    )
                }
        return self._results

    def _save(self, source_db: Path, results: dict[tuple[str, str], str | None]) -> None:
        """Note results in the canonical database.

        Those of games that passed are noted too, as a game that can't be copied after all
        would otherwise be replayed in every round. accept_copy removes them.
        """
        from app.training.replay_filter import REPLAY_FILTER_VERSION

        if not results:
            return
        with connect_safe(self.canonical_db, timeout=SQLITE_TIMEOUT, row_factory=None) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO replay_checks "
                "(game_id, fingerprint, replay_filter_version, problem, source_db, checked_at) VALUES (?,?,?,?,?,?)",
                [
                    (game_id, fingerprint, REPLAY_FILTER_VERSION, problem, str(source_db), time.time())
                    for (game_id, fingerprint), problem in results.items()
                ],
            )
            conn.commit()

    @property
    def complete(self) -> bool:
        """Tell whether every game was looked at. Some may have failed."""
        return not self.waiting and not self.files_with_errors

    def describe(self) -> str:
        """Say how many games didn't get in, or return an empty text."""
        return _describe(self.failed, self.waiting, len(self.files_with_errors))


def accept_copy(target: sqlite3.Connection, game_id: str, fingerprint: str) -> None:
    """Mark a game that was just copied with the version of the check it passed.

    Raises ChangedGameError if the copy isn't what was checked. A mark that came with the
    game is replaced, as only this check may set it.
    """
    from app.training.replay_filter import REPLAY_FILTER_VERSION

    if _fingerprint(target, game_id) != fingerprint:
        raise ChangedGameError("the copy isn't what was checked, perhaps as the source was changed in between")
    target.execute(
        "UPDATE games SET replay_filter_version = ? WHERE game_id = ?", (REPLAY_FILTER_VERSION, game_id)
    )
    target.execute("DELETE FROM replay_checks WHERE game_id = ? AND problem IS NULL", (game_id,))


def has_waiting_games(source_db: Path) -> bool:
    """Tell whether the last look at a file left games for the next round."""
    source = source_db.resolve()
    return any(path == source for _, path in list(_files_with_waiting_games))


def failing_files() -> dict[str, Any]:
    """Return the number and total size of the files that hold games which failed.

    Covers the files this process has looked at, as long as they are there.
    """
    size = 0
    paths = set()
    for where in list(_files_with_failing_games):
        try:
            file_size = where[1].stat().st_size
        except FileNotFoundError:  # Moved or deleted
            _files_with_failing_games.pop(where, None)
            continue
        if where[1] not in paths:
            paths.add(where[1])
            size += file_size
    return {"files": len(paths), "bytes": size}


def warn_about_failing_files() -> None:
    """Log the number and size of the files with failing games, as a warning above the limit."""
    kept = failing_files()
    if not kept["files"]:
        return
    gigabytes = kept["bytes"] / 1e9
    text = (
        f"{kept['files']} files ({gigabytes:.2f} GB) hold games that fail the replay check. "
        "They stay until somebody has looked at them"
    )
    if gigabytes > WARN_ABOVE_GB:
        logger.warning(f"{text}. That is above the limit of {WARN_ABOVE_GB:g} GB")
    else:
        logger.info(text)
