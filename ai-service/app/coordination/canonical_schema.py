"""Tables of the canonical game databases, shared by the consolidation daemons.

The data, cluster and comprehensive consolidation daemons merge games into the same
databases. The table definitions and the copying of a game are here once, so that none
of them can make or fill a database that the others, or GameReplayDB, can't use.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.config.thresholds import SQLITE_TIMEOUT
from app.db.game_replay import SCHEMA_VERSION
from app.db.replay_serialization import _deserialize_move
from app.utils.sqlite_utils import connect_safe

_GAME_TABLES = ("game_moves", "game_initial_state", "game_state_snapshots", "game_players")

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


class LostMovesError(RuntimeError):
    """A canonical database has games whose moves were lost."""


@contextmanager
def _open_read_only(db_path: Path) -> Iterator[sqlite3.Connection]:
    # Not mode=ro: with macOS's own SQLite it can't open a WAL database that was closed
    uri = f"{db_path.resolve().as_uri()}?mode=rw"
    with closing(sqlite3.connect(uri, uri=True, timeout=SQLITE_TIMEOUT)) as conn:
        conn.execute("PRAGMA query_only=ON")
        yield conn


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _refuse_lost_moves(db_path: Path) -> None:
    with _open_read_only(db_path) as conn:
        columns = _columns(conn, "game_moves")
        if not columns or not _columns(conn, "games"):
            return
        # A game is copied with move_json or without, so its first move is enough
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

    Raises LostMovesError, before changing anything, if games in it have lost their moves.
    """
    if db_path.exists():
        _refuse_lost_moves(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with connect_safe(db_path, timeout=SQLITE_TIMEOUT, row_factory=None) as conn:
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

        # Add columns that databases made by earlier versions don't have. Without
        # move_json, merged games lose where each move was played.
        for table, column in (
            ("games", "consolidated_at REAL"),
            ("game_moves", "turn_number INTEGER"),
            ("game_moves", "phase TEXT"),
            ("game_moves", "move_json TEXT"),
            ("game_moves", "timestamp TEXT"),
            ("game_moves", "think_time_ms INTEGER"),
            ("game_state_snapshots", "compressed INTEGER DEFAULT 0"),
        ):
            with suppress(sqlite3.OperationalError):  # Column already exists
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

        conn.commit()


def copy_game_data(source: sqlite3.Connection, target: sqlite3.Connection, game_id: str) -> None:
    """Copy a game's moves, states and players, as far as the target has the columns.

    Raises sqlite3.Error if anything can't be copied, so that the caller can leave the
    game out rather than keep part of it.
    """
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
        # REPLACE, as orphan rows of a game left out earlier may be in the way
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


def find_game_not_in_canonical(import_db: Path, canonical_path: Callable[[str, int], Path]) -> str | None:
    """Return the first game of an import that its canonical database doesn't hold move by move.

    Only if there is none (None) is it safe to delete the import.
    """
    with _open_read_only(import_db) as source:
        games: dict[tuple[str, int], list[str]] = {}
        for board_type, num_players, game_id in source.execute(
            "SELECT board_type, num_players, game_id FROM games"
        ):
            games.setdefault((board_type, num_players), []).append(game_id)
        orphan = source.execute(
            "SELECT game_id FROM game_moves WHERE game_id NOT IN (SELECT game_id FROM games) LIMIT 1"
        ).fetchone()
        if orphan:
            return orphan[0]

        # All ids first, as reading the moves takes long
        for config, game_ids in games.items():
            if not canonical_path(*config).exists():
                return game_ids[0]
            with _open_read_only(canonical_path(*config)) as canonical:
                known = {row[0] for row in canonical.execute("SELECT game_id FROM games")}
            missing = next((game_id for game_id in game_ids if game_id not in known), None)
            if missing is not None:
                return missing
        for config, game_ids in games.items():
            with _open_read_only(canonical_path(*config)) as canonical:
                for game_id in game_ids:
                    moves = read_moves(source, game_id)
                    if not moves or moves != read_moves(canonical, game_id):
                        return game_id
    return None
