"""Tables of the canonical game databases, shared by the consolidation daemons.

The data, cluster and comprehensive consolidation daemons merge games into the same
databases. The table definitions and the copying of a game are here once, so that none
of them can make or fill a database that the others, or GameReplayDB, can't use.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import zlib
from collections.abc import Callable, Collection, Iterator
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.config.thresholds import SQLITE_TIMEOUT
from app.db.game_replay import SCHEMA_SQL, SCHEMA_VERSION
from app.db.replay_serialization import _decompress_json, _deserialize_move
from app.models import Move
from app.utils.sqlite_utils import connect_safe

logger = logging.getLogger(__name__)

_GAME_TABLES = ("game_moves", "game_initial_state", "game_state_snapshots", "game_players")
# Tables of GameReplayDB that aren't copied, but can hold rows of a game
_OTHER_GAME_TABLES = ("game_choices", "game_history_entries", "game_nnue_features")

# What the comparison with the TypeScript rules, or somebody by hand, noted in parity_status.
# A game marked like this doesn't get into a canonical database.
REFUSED_MARKS = ("failed", "non_canonical_history")

# The trigger wants moves before their game, and the foreign key wants the game first.
# So a merge drops it and puts it back, all in one transaction.
DROP_MOVES_TRIGGER = "DROP TRIGGER IF EXISTS enforce_moves_on_insert"
CREATE_MOVES_TRIGGER = """
CREATE TRIGGER IF NOT EXISTS enforce_moves_on_insert
AFTER INSERT ON games
WHEN NEW.game_status IN ('completed', 'finished')
BEGIN
    SELECT CASE
        WHEN (SELECT COUNT(*) FROM game_moves WHERE game_id = NEW.game_id) < 5
        THEN RAISE(ABORT, 'Cannot insert completed game with fewer than 5 moves. Move data must be inserted before completing the game.')
    END;
END
"""


# What the complete check found in a file: its version at that time, and the damage or None
_checked_files: dict[Path, tuple[tuple[int, ...], str | None]] = {}


class LostMovesError(RuntimeError):
    """A canonical database has games whose moves were lost."""


def is_canonical(db_path: str | Path) -> bool:
    """Tell by its name whether a file, or the file a link leads to, is a canonical database."""
    path = Path(db_path)
    return any(name.lower().startswith("canonical_") for name in (path.name, path.resolve().name))


class LongerGameLeftError(sqlite3.IntegrityError):
    """Rows left under a game's id, without the game itself, hold more moves than its new copy."""


def _connect_read_only(db_path: Path) -> sqlite3.Connection:
    # Not mode=ro: with macOS's own SQLite it can't open a WAL database that was closed
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=rw", uri=True, timeout=SQLITE_TIMEOUT)
    try:
        conn.execute("PRAGMA query_only=ON")
    except BaseException:
        conn.close()
        raise
    return conn


@contextmanager
def _open_read_only(db_path: Path) -> Iterator[sqlite3.Connection]:
    with closing(_connect_read_only(db_path)) as conn:
        yield conn


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    quoted = table.replace('"', '""')
    return {row[1] for row in conn.execute(f'PRAGMA table_info("{quoted}")')}


def _stored_columns() -> list[tuple[str, str]]:
    """Return each table and column that GameReplayDB stores a game in, so that a merge drops none."""
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(SCHEMA_SQL)
        return [
            (table, f"{name} {kind}" if default is None else f"{name} {kind} DEFAULT {default}")
            for table in ("games", *_GAME_TABLES)
            for _, name, kind, _, default, _ in conn.execute(f"PRAGMA table_info({table})")
        ]


def find_columns_left_out(source: sqlite3.Connection, canonical: sqlite3.Connection) -> list[str]:
    """Return the columns of a source that a merge doesn't copy, as canonical doesn't have them."""
    return [
        f"{table}.{column}"
        for table in ("games", *_GAME_TABLES)
        for column in sorted(_columns(source, table) - _columns(canonical, table))
    ]


def refused_mark(conn: sqlite3.Connection, game_id: str) -> str | None:
    """Return the mark that keeps a game out of canonical databases, or None."""
    if "parity_status" not in _columns(conn, "games"):
        return None
    row = conn.execute("SELECT parity_status FROM games WHERE game_id = ?", (game_id,)).fetchone()
    return row[0] if row and row[0] in REFUSED_MARKS else None


def _refuse_lost_moves(db_path: Path) -> None:
    with _open_read_only(db_path) as conn:
        columns = _columns(conn, "game_moves")
        if not columns or not _columns(conn, "games"):
            return
        # A game is copied with move_json or without, so its first move is enough. This
        # doesn't see a game that lost only later moves, or that has no move rows at all.
        lost = "COALESCE(move_json, '') = ''" if "move_json" in columns else "1"
        count = conn.execute(f"""
            SELECT COUNT(*) FROM games WHERE (
                SELECT {lost} FROM game_moves WHERE game_id = games.game_id ORDER BY move_number LIMIT 1
            )
        """).fetchone()[0]
    if count:
        raise LostMovesError(
            f"{db_path} has {count} games whose moves were lost (no move_json). Nothing was changed. "
            "Don't delete it: the moves may still be in its game_state_snapshots."
        )


def ensure_canonical_schema(db_path: Path) -> None:
    """Create a canonical database, or add what one made by an earlier version lacks.

    Every merge calls this first. Before changing anything, it raises sqlite3.DatabaseError
    if the database is damaged, as new games could then overwrite old ones that are still
    readable, and LostMovesError if games in it have lost their moves.
    """
    refuse_damaged_target(db_path)
    if db_path.exists() and db_path.stat().st_size:
        _refuse_lost_moves(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(":memory:")) as conn:
        _add_what_is_missing(conn)
        complete = _parts(conn)
    with connect_safe(db_path, timeout=SQLITE_TIMEOUT, row_factory=None) as conn:
        if complete <= _parts(conn):
            return
        # One transaction that takes the write lock first. So another program that opens the
        # file sees none of it or all of it, and after an error the file is as it was.
        conn.execute("BEGIN IMMEDIATE")
        _add_what_is_missing(conn)
        conn.commit()


def _parts(conn: sqlite3.Connection) -> set[str | tuple[str, str]]:
    """Return the names of the tables and indexes, and each table with each of its columns."""
    names = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table', 'index') AND name NOT LIKE 'sqlite_%'")}
    return names | {(name, column) for name in names for column in _columns(conn, name)}


def _add_what_is_missing(conn: sqlite3.Connection) -> None:
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS games (
            game_id TEXT PRIMARY KEY,
            board_type TEXT NOT NULL,
            num_players INTEGER NOT NULL,
            rng_seed INTEGER,
            created_at TEXT NOT NULL,
            completed_at TEXT,
            game_status TEXT NOT NULL,
            winner INTEGER,
            termination_reason TEXT,
            total_moves INTEGER NOT NULL,
            total_turns INTEGER NOT NULL,
            duration_ms INTEGER,
            source TEXT,
            schema_version INTEGER NOT NULL DEFAULT {SCHEMA_VERSION},
            time_control_type TEXT DEFAULT 'none',
            initial_time_ms INTEGER,
            time_increment_ms INTEGER,
            metadata_json TEXT,
            quality_score REAL,
            quality_category TEXT,
            consolidated_at REAL
        )
    """)

    # Moves table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS game_moves (
            game_id TEXT NOT NULL,
            move_number INTEGER NOT NULL,
            player INTEGER NOT NULL,
            position_q INTEGER,
            position_r INTEGER,
            move_type TEXT,
            move_probs TEXT,
            PRIMARY KEY (game_id, move_number),
            FOREIGN KEY (game_id) REFERENCES games(game_id)
        )
    """)

    # Initial state table (must use initial_state_json to match TypeScript)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS game_initial_state (
            game_id TEXT PRIMARY KEY,
            initial_state_json TEXT NOT NULL,
            compressed INTEGER DEFAULT 0,
            FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
        )
    """)

    # State snapshots table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS game_state_snapshots (
            game_id TEXT NOT NULL,
            move_number INTEGER NOT NULL,
            state_json TEXT NOT NULL,
            PRIMARY KEY (game_id, move_number),
            FOREIGN KEY (game_id) REFERENCES games(game_id)
        )
    """)

    # Players table (must match TypeScript schema in SelfPlayGameService)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS game_players (
            game_id TEXT NOT NULL,
            player_number INTEGER NOT NULL,
            player_type TEXT,
            ai_type TEXT,
            ai_difficulty INTEGER,
            ai_profile_id TEXT,
            final_eliminated_rings INTEGER,
            final_territory_spaces INTEGER,
            final_rings_in_hand INTEGER,
            model_version TEXT,
            PRIMARY KEY (game_id, player_number),
            FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
        )
    """)

    # What the replay check found for games that aren't in this database, by canonical_replay_check.py.
    # problem is NULL for a game that passed and wasn't copied yet.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS replay_checks (
            game_id TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            replay_filter_version INTEGER NOT NULL,
            problem TEXT,
            source_db TEXT,
            checked_at REAL,
            PRIMARY KEY (game_id, fingerprint)
        )
    """)

    # Add the columns that the tables above, or databases made by earlier versions, don't have.
    # A merge copies only what canonical has a column for.
    for table, column in (
        *_stored_columns(),
        ("games", "consolidated_at REAL"),
        ("games", "excluded_from_training INTEGER DEFAULT 0"),
        # The version of the replay check that a game passed. Empty for games from before it
        ("games", "replay_filter_version INTEGER"),
    ):
        if column.split()[0] not in _columns(conn, table):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column}")

    # Filtering by config, looking up a game's rows, and querying by time of merging
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_games_board_players
        ON games(board_type, num_players)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_games_consolidated_at
        ON games(consolidated_at)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_moves_game_id
        ON game_moves(game_id)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_snapshots_game_id
        ON game_state_snapshots(game_id)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_players_game_id
        ON game_players(game_id)
    """)


def refuse_damaged(source: sqlite3.Connection, source_db: Path) -> None:
    """Raise sqlite3.DatabaseError if a database is damaged.

    An index can hide rows. A merge would then copy only a part of a game, and as canonical
    has its id from then on, the full copy would never get in.
    """
    damage = source.execute("PRAGMA integrity_check(1)").fetchone()[0]
    if damage != "ok":
        raise sqlite3.DatabaseError(f"{source_db} is damaged: {damage}")


def refuse_damaged_file(db_path: Path) -> None:
    """Do the same for a file, but not again until it has changed.

    The check reads the whole file, and the daemons come back every few minutes.
    """
    version = import_version(db_path)
    checked_version, damage = _checked_files.get(db_path.resolve(), (None, None))
    if checked_version == version:
        if damage:
            raise sqlite3.DatabaseError(damage)
        return
    try:
        with _open_read_only(db_path) as conn:
            refuse_damaged(conn, db_path)
    except sqlite3.DatabaseError as e:
        if type(e) is sqlite3.DatabaseError:  # Not one that may pass, such as a lock
            _checked_files[db_path.resolve()] = (version, str(e))
        raise
    _checked_files[db_path.resolve()] = (version, None)


def refuse_damaged_target(db_path: Path) -> None:
    """Raise sqlite3.DatabaseError if nothing may be written into a database.

    One that is missing or empty can be made new, but not beside a side file with content, as
    SQLite would delete that.
    """
    if db_path.exists() and db_path.stat().st_size:
        refuse_damaged_file(db_path)
        return
    for suffix in ("-wal", "-journal"):
        side_file = db_path.with_name(db_path.name + suffix)
        if side_file.exists() and side_file.stat().st_size:
            raise sqlite3.DatabaseError(f"{db_path} has no games, but {side_file.name} may hold them")


def mark_undamaged(db_path: Path) -> None:
    """Don't check a database again because of what this process has just written into it."""
    _checked_files[db_path.resolve()] = (import_version(db_path), None)


def _refuse_missing_moves(source: sqlite3.Connection, game_id: str) -> None:
    """Raise sqlite3.IntegrityError if a game has fewer moves than it should, or a gap in them."""
    # numpy numbers are stored as raw bytes, which SQLite sorts after all others
    bad = source.execute(
        "SELECT move_number FROM game_moves WHERE game_id = ? AND typeof(move_number) != 'integer' LIMIT 1",
        (game_id,),
    ).fetchone()
    if bad:
        raise sqlite3.IntegrityError(f"it has a move whose number is {bad[0]!r}")
    count, first, last = source.execute(
        "SELECT COUNT(DISTINCT move_number), MIN(move_number), MAX(move_number) FROM game_moves WHERE game_id = ?",
        (game_id,),
    ).fetchone()
    total = source.execute("SELECT total_moves FROM games WHERE game_id = ?", (game_id,)).fetchone()[0] or 0
    # Some programs number the moves from 1
    if count < total or (count and (first not in (0, 1) or last - first + 1 != count)):
        raise sqlite3.IntegrityError(f"it has {count} moves, up to number {last}, and should have {total}")


def _last_state(conn: sqlite3.Connection, game_id: str) -> int:
    """Return the number of the last move with a stored state, or -1 if there is none."""
    last = -1
    for table in ("game_state_snapshots", "game_history_entries"):
        if _columns(conn, table):
            query = f"SELECT COALESCE(MAX(move_number), -1) FROM {table} WHERE game_id = ?"
            last = max(last, conn.execute(query, (game_id,)).fetchone()[0])
    return last


def _remove_left_rows(source: sqlite3.Connection, target: sqlite3.Connection, game_id: str) -> None:
    """Remove the rows a target has for a game that it didn't have, so they don't mix with the copy."""
    # Unreadable ones count too, as the readable ones may be later than all of the new copy
    left_moves = target.execute("SELECT COUNT(*) FROM game_moves WHERE game_id = ?", (game_id,)).fetchone()[0]
    # A state holds the history of all moves up to it, even where the moves were lost
    left_state = _last_state(target, game_id)
    if left_moves or left_state >= 0:
        new_moves = len(read_moves(source, game_id))
        if left_moves > new_moves or left_state > max(new_moves - 1, _last_state(source, game_id)):
            raise LongerGameLeftError(
                f"rows left under this id hold {max(left_moves, left_state + 1)} moves, "
                f"more than the {new_moves} of the new copy. Both stay where they are"
            )
    for table in _GAME_TABLES + _OTHER_GAME_TABLES:
        if _columns(target, table):
            target.execute(f"DELETE FROM {table} WHERE game_id = ?", (game_id,))


def copy_game_data(source: sqlite3.Connection, target: sqlite3.Connection, game_id: str) -> None:
    """Copy a new game's moves, states and players, as far as the target has the columns.

    Raises sqlite3.Error if anything can't be copied, so that the caller can leave the
    game out rather than keep part of it. That includes a game with missing moves.
    """
    _refuse_missing_moves(source, game_id)
    _remove_left_rows(source, target, game_id)
    for table in _GAME_TABLES:
        target_columns = _columns(target, table)
        source_columns = [row[1] for row in source.execute(f"PRAGMA table_info({table})")]
        columns = ",".join(c for c in source_columns if c in target_columns)
        if not columns:
            continue  # One of them doesn't have this table
        rows = source.execute(f"SELECT {columns} FROM {table} WHERE game_id = ?", (game_id,)).fetchall()
        if not rows:
            continue
        placeholders = ",".join("?" * len(rows[0]))
        # REPLACE, as a source without primary keys may have a row twice
        target.executemany(
            f"INSERT OR REPLACE INTO {table} ({columns}) VALUES ({placeholders})",
            [tuple(row) for row in rows],
        )


def read_moves(conn: sqlite3.Connection, game_id: str) -> list[dict[str, Any]]:
    """Return a game's moves, or an empty list if any of them can't be read.

    Without move_json a move has at most its target, so a game can't be replayed.
    """
    if "move_json" not in _columns(conn, "game_moves"):
        return []
    rows = conn.execute(
        "SELECT move_number, player, move_json FROM game_moves WHERE game_id = ? ORDER BY move_number",
        (game_id,),
    )
    try:
        # Written again by another program, the same move can have another id and other times
        return [
            {"number": number, "recorded_player": player}
            | _deserialize_move(move).model_dump(exclude={"id", "timestamp", "think_time", "move_number"})
            for number, player, move in rows.fetchall()
        ]
    except ValidationError:
        return []


def read_start(conn: sqlite3.Connection, game_id: str) -> dict[str, Any] | None:
    """Return a game's starting position, or None if it has none. Raises if it can't be read."""
    columns = _columns(conn, "game_initial_state")
    # scripts/aggregate_cluster_dbs.py used to write state_json
    state = next((c for c in ("initial_state_json", "state_json") if c in columns), None)
    if state is None:
        return None
    compressed = "compressed" if "compressed" in columns else "0"
    row = conn.execute(
        f"SELECT {state}, {compressed} FROM game_initial_state WHERE game_id = ?", (game_id,)
    ).fetchone()
    if row is None:
        return None
    start = json.loads(_decompress_json(row[0]) if row[1] else row[0])
    # Written again by another program, the same position can have another id and other times
    return {key: value for key, value in start.items() if key not in ("id", "createdAt", "lastMoveAt")}


_MOVE_FIELDS = set(Move.model_fields) | {field.alias for field in Move.model_fields.values()}


def _read_unknown_fields(conn: sqlite3.Connection, game_id: str) -> set[tuple[int, str, str]]:
    """Return what a game's stored moves have besides the fields of Move, which read_moves drops."""
    rows = conn.execute("SELECT move_number, move_json FROM game_moves WHERE game_id = ?", (game_id,))
    return {
        (number, key, json.dumps(value, sort_keys=True))
        for number, move in rows
        for key, value in json.loads(move).items()
        if key not in _MOVE_FIELDS and value is not None
    }


def _has_rows_of(
    source: sqlite3.Connection, canonical: sqlite3.Connection, game_id: str, table: str, *wanted: str
) -> bool:
    """Tell whether canonical has a game's rows of a table, as far as the source has these columns."""
    columns = [c for c in wanted if c in _columns(source, table)]
    if not columns:
        return True
    query = f"SELECT {','.join(columns)} FROM {table} WHERE game_id = ? AND {columns[-1]} IS NOT NULL"
    rows = set(source.execute(query, (game_id,)))
    if not rows:
        return True
    return set(columns) <= _columns(canonical, table) and rows <= set(canonical.execute(query, (game_id,)))


def _has_metadata_of(source: sqlite3.Connection, canonical: sqlite3.Connection, game_id: str) -> bool:
    """Tell whether canonical has a game's rng_seed, and a value for each key of its metadata."""
    known = _columns(source, "games")
    seed, metadata = (c if c in known else "NULL" for c in ("rng_seed", "metadata_json"))
    query = f"SELECT {seed}, {metadata} FROM games WHERE game_id = ?"
    source_seed, source_metadata = source.execute(query, (game_id,)).fetchone()
    canonical_seed, canonical_metadata = canonical.execute(query, (game_id,)).fetchone()
    if source_seed is not None and source_seed != canonical_seed:
        return False
    if not source_metadata or source_metadata == canonical_metadata:
        return True
    keys = {key for key, value in json.loads(source_metadata).items() if value is not None}
    return keys <= json.loads(canonical_metadata or "{}").keys()


def _is_excluded(conn: sqlite3.Connection, game_id: str) -> bool:
    """Tell whether a game is marked as unfit for training."""
    if "excluded_from_training" not in _columns(conn, "games"):
        return False
    return bool(conn.execute("SELECT excluded_from_training FROM games WHERE game_id = ?", (game_id,)).fetchone()[0])


def _is_same_game(source: sqlite3.Connection, canonical: sqlite3.Connection, game_id: str) -> bool:
    """Tell whether canonical has all of a game that find_game_not_in_canonical compares."""
    try:
        moves = read_moves(source, game_id)
        if not moves or moves != read_moves(canonical, game_id):
            return False
        known = _columns(source, "games")
        result = ",".join(c for c in ("game_status", "winner", "termination_reason") if c in known)
        query = f"SELECT {result} FROM games WHERE game_id = ?"
        if source.execute(query, (game_id,)).fetchall() != canonical.execute(query, (game_id,)).fetchall():
            return False
        if _is_excluded(source, game_id) and not _is_excluded(canonical, game_id):
            return False
        if refused_mark(source, game_id) and not refused_mark(canonical, game_id):
            return False
        if not _read_unknown_fields(source, game_id) <= _read_unknown_fields(canonical, game_id):
            return False
        if not _has_metadata_of(source, canonical, game_id):
            return False
        for table, *columns in (
            ("game_moves", "move_number", "move_probs"),
            ("game_moves", "move_number", "search_stats_json"),
            ("game_players", "player_number"),
            ("game_choices", "move_number", "choice_type", "options_json", "selected_option_json"),
        ):
            if not _has_rows_of(source, canonical, game_id, table, *columns):
                return False
        start = read_start(source, game_id)
        return start is None or start == read_start(canonical, game_id)
    except (AttributeError, TypeError, ValueError, OSError, EOFError, zlib.error):
        return False  # A move, starting position or metadata that can't be read


def import_version(import_db: Path) -> tuple[int, ...]:
    """Return the mtime and size of a database and its WAL file, which can hold its newest games."""
    stats = [import_db.stat()]
    with suppress(FileNotFoundError):
        stats.append(import_db.with_name(import_db.name + "-wal").stat())
    # Opening a database can make an empty WAL file
    return tuple(value for stat in stats if stat.st_size for value in (stat.st_mtime_ns, stat.st_size))


def cannot_be_read(db_path: Path) -> bool:
    """Tell whether a file may hold games that can't be read, so that it isn't just one without games."""
    try:
        with _open_read_only(db_path) as conn:
            if {"board_type", "num_players"} <= _columns(conn, "games"):
                conn.execute("SELECT COUNT(*) FROM games WHERE board_type IS NULL").fetchone()
    except (sqlite3.Error, OSError):
        return db_path.exists()
    return False


def find_game_not_in_canonical(
    import_db: Path, canonical_path: Callable[[str, int], Path], except_for: Collection[str] = ()
) -> str | None:
    """Return the first game of an import that its canonical database doesn't hold as it is.

    Doesn't look for the games in except_for.

    Each game is read back from both. Canonical must have the same moves and result. It
    must also have these, if the import has them: the starting position, move_probs,
    search_stats_json, rng_seed, the mark excluded_from_training, a mark in parity_status that
    keeps games out (REFUSED_MARKS), player rows, choices, each key of the metadata, and move
    fields that Move doesn't know.

    Earlier merges left out search_stats_json and parity_status. An import whose games came in
    that way is kept if it has search statistics or such a mark, until somebody looks at it.

    Not compared:
    - History entries and features. Nearly every database of GameReplayDB has them, and the
      daemons don't copy them, so an import would never go. Their number is logged.
    - Intermediate positions, and what the player rows and metadata say.
    - ai_reasoning of a choice, and unknown fields inside a move's from or to.
    - Other columns of games. GameReplayDB also writes engine_mode and the opponent into the
      metadata. Any other parity_status, such as "passed", can be lost with its time, but that
      comparison can be repeated.

    Only if there is none (None) is it safe to delete the import. Raises sqlite3.Error if
    the import is damaged, as games or moves could then be missing without a sign, or if
    canonical is.

    Nothing may write to an import in place. A caller can see a change during the check with
    import_version, but a game saved just before the file is deleted is lost.
    """
    with _open_read_only(import_db) as source:
        games: dict[tuple[str, int], list[str]] = {}
        for board_type, num_players, game_id in source.execute(
            "SELECT board_type, num_players, game_id FROM games"
        ):
            games.setdefault((board_type, num_players), []).append(game_id)
        for table in _GAME_TABLES:
            if not _columns(source, table):
                continue
            orphan = source.execute(
                f"SELECT game_id FROM {table} WHERE game_id NOT IN (SELECT game_id FROM games) LIMIT 1"
            ).fetchone()
            if orphan:
                return orphan[0]

        # All ids first, as reading the moves takes long
        for config, game_ids in games.items():
            if not canonical_path(*config).exists():
                return game_ids[0]
            with _open_read_only(canonical_path(*config)) as canonical:
                known = {row[0] for row in canonical.execute("SELECT game_id FROM games")}
            missing = next((game_id for game_id in game_ids if game_id not in known and game_id not in except_for), None)
            if missing is not None:
                return missing
        for config, game_ids in games.items():
            with _open_read_only(canonical_path(*config)) as canonical:
                for game_id in game_ids:
                    if game_id not in except_for and not _is_same_game(source, canonical, game_id):
                        return game_id

        # Last, as it reads the whole files. A damaged canonical may lose games later, even
        # if it still has all of them now.
        refuse_damaged(source, import_db)
        for config in games:
            refuse_damaged_file(canonical_path(*config))
        not_copied = {
            table: source.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("game_history_entries", "game_nnue_features")
            if _columns(source, table)
        }
        if any(not_copied.values()):
            rows = " and ".join(f"{count} rows of {table}" for table, count in not_copied.items() if count)
            logger.info(f"All games of {import_db.name} are in canonical. Only the import has its {rows}")
    return None
