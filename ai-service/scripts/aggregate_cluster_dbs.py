#!/usr/bin/env python3
"""
Aggregate Cluster DBs - Consolidates selfplay databases from cluster nodes.

This script aggregates SQLite game databases from multiple cluster nodes into
a single unified database for training. It handles deduplication, validation,
and parity checking.

IMPORTANT: This script creates a minimal, legacy-compatible GameReplayDB
output (games + game_moves + game_initial_state) for export/analysis.
It is not a full canonical schema and should not be treated as canonical
training data. It can read from:
- Old format: `moves` table with action_type, action_data columns
- New format: `game_moves` table with move_json column

Usage:
    python scripts/aggregate_cluster_dbs.py --input-dir PATH --output PATH [options]

Example:
    python scripts/aggregate_cluster_dbs.py \
        --input-dir /Volumes/RingRift-Data/canonical_data/cluster_20251222 \
        --output data/games/cluster_aggregated_20251222.db
"""

import argparse
import contextlib
import hashlib
import json
import logging
import os
import sqlite3
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Legacy schema marker for aggregated outputs. Keep aligned with the
# minimal schema emitted by create_output_schema().
OUTPUT_SCHEMA_VERSION = 9


def get_db_schema_version(conn: sqlite3.Connection) -> Optional[str]:
    """Get the schema version of a database."""
    for table in ("schema_metadata", "metadata"):
        try:
            cursor = conn.execute(
                f"SELECT value FROM {table} WHERE key = 'schema_version'"
            )
            row = cursor.fetchone()
            if row:
                return row[0]
        except sqlite3.OperationalError:
            continue
    return None


def get_game_count(conn: sqlite3.Connection) -> int:
    """Get the number of games in a database."""
    try:
        cursor = conn.execute("SELECT COUNT(*) FROM games")
        return cursor.fetchone()[0]
    except sqlite3.OperationalError:
        return 0


def get_move_count(conn: sqlite3.Connection) -> int:
    """Get the number of moves in a database (handles both schema formats)."""
    # Try new format first (game_moves)
    try:
        cursor = conn.execute("SELECT COUNT(*) FROM game_moves")
        return cursor.fetchone()[0]
    except sqlite3.OperationalError:
        pass
    # Fall back to old format (moves)
    try:
        cursor = conn.execute("SELECT COUNT(*) FROM moves")
        return cursor.fetchone()[0]
    except sqlite3.OperationalError:
        return 0


def detect_db_format(conn: sqlite3.Connection) -> str:
    """Detect whether DB uses old 'moves' or new 'game_moves' table format.

    Returns:
        'game_moves' if using GameReplayDB format with move_json
        'moves' if using old format with action_type/action_data
        'unknown' if neither table exists
    """
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('game_moves', 'moves')"
    )
    tables = {row[0] for row in cursor.fetchall()}

    if 'game_moves' in tables:
        # Verify it has move_json column
        cursor = conn.execute("PRAGMA table_info(game_moves)")
        columns = {row[1] for row in cursor.fetchall()}
        if 'move_json' in columns:
            return 'game_moves'

    if 'moves' in tables:
        return 'moves'

    return 'unknown'


def convert_old_move_to_json(
    player: int,
    action_type: str,
    action_data: str,
    move_number: int
) -> str:
    """Convert old format (action_type, action_data) to move_json.

    Creates a Move-compatible JSON structure from legacy format.
    """
    # Parse action_data if it's JSON
    try:
        data = json.loads(action_data) if action_data else {}
    except (json.JSONDecodeError, TypeError):
        data = {"raw": action_data}

    # Build a Move-like structure
    move_dict = {
        "type": action_type,
        "player": player,
    }

    # Map common action types to Move fields
    if action_type in ("placement", "place"):
        move_dict["type"] = "placement"
        if "position" in data:
            move_dict["to"] = data["position"]
        elif "to" in data:
            move_dict["to"] = data["to"]
    elif action_type in ("movement", "move", "slide"):
        move_dict["type"] = "movement"
        if "from" in data:
            move_dict["from"] = data["from"]
        if "to" in data:
            move_dict["to"] = data["to"]
    elif action_type in ("line_process", "process_line"):
        move_dict["type"] = "line_process"
        if "positions" in data:
            move_dict["positions"] = data["positions"]
    elif action_type in ("territory_claim", "claim"):
        move_dict["type"] = "territory_claim"
        if "position" in data:
            move_dict["position"] = data["position"]
    else:
        # Keep original type and merge data
        move_dict.update(data)

    return json.dumps(move_dict)


def compute_game_hash(game_row: tuple, moves: List[tuple]) -> str:
    """Compute a deterministic hash for a game (for deduplication)."""
    # Hash based on board_type, num_players, and move sequence
    data = f"{game_row[1]}:{game_row[2]}:"  # board_type, num_players
    for move in moves:
        data += f"{move[2]}:{move[3]}:{move[4]},"  # player, action_type, action_data
    return hashlib.sha256(data.encode()).hexdigest()[:16]


def validate_game(game_row: tuple, moves: List[tuple]) -> Tuple[bool, str]:
    """Validate a game for inclusion in aggregated dataset."""
    game_id, board_type, num_players, status, winner_id, created_at, *_ = game_row

    # Must have a terminal status
    if status not in ("completed", "finished", "abandoned"):
        return False, f"Non-terminal status: {status}"

    # Must have moves
    if not moves:
        return False, "No moves"

    # Sanity checks (reject None/bool/non-int before numeric range check)
    if not isinstance(num_players, int) or isinstance(num_players, bool) or num_players < 2 or num_players > 4:
        return False, f"Invalid player count: {num_players!r}"

    if board_type not in ("square8", "square19", "hexagonal", "hex8"):
        return False, f"Unknown board type: {board_type!r}"

    if winner_id is not None and (
        not isinstance(winner_id, int)
        or isinstance(winner_id, bool)
        or winner_id < 0  # chunked_jsonl_converter.py stores 0 when nobody won
        or winner_id > num_players
    ):
        return False, f"Invalid winner: {winner_id!r} for {num_players}p"

    return True, "ok"


def create_output_schema(conn: sqlite3.Connection):
    """Create the output database schema (legacy GameReplayDB-compatible).

    Uses the standard `game_moves` table with `move_json` for compatibility
    with GameReplayDB.iterate_games() and export_replay_dataset, but omits
    newer canonical tables (snapshots/history/choices).
    """
    conn.executescript("""
        -- Schema metadata table
        CREATE TABLE IF NOT EXISTS schema_metadata (
            key TEXT PRIMARY KEY,
            value TEXT
        );

        -- Games table (GameReplayDB-compatible)
        CREATE TABLE IF NOT EXISTS games (
            game_id TEXT PRIMARY KEY,
            original_id TEXT,
            source_db TEXT,
            board_type TEXT NOT NULL,
            num_players INTEGER NOT NULL,
            game_status TEXT NOT NULL,
            winner INTEGER,
            termination_reason TEXT,
            created_at TEXT,
            ended_at TEXT,
            total_moves INTEGER,
            game_hash TEXT UNIQUE,
            -- Additional GameReplayDB columns
            victory_type TEXT,
            excluded_from_training INTEGER DEFAULT 0
        );

        -- Moves table (GameReplayDB-compatible with move_json)
        CREATE TABLE IF NOT EXISTS game_moves (
            game_id TEXT NOT NULL,
            move_number INTEGER NOT NULL,
            turn_number INTEGER NOT NULL DEFAULT 0,
            player INTEGER NOT NULL,
            phase TEXT NOT NULL DEFAULT 'play',
            move_type TEXT NOT NULL,
            move_json TEXT NOT NULL,
            timestamp TEXT,
            think_time_ms INTEGER,
            PRIMARY KEY (game_id, move_number),
            FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
        );

        -- Game initial state (required by GameReplayDB)
        CREATE TABLE IF NOT EXISTS game_initial_state (
            game_id TEXT PRIMARY KEY,
            initial_state_json TEXT NOT NULL,
            compressed INTEGER DEFAULT 0,
            FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
        );

        -- Indexes for efficient querying
        CREATE INDEX IF NOT EXISTS idx_games_board_type ON games(board_type);
        CREATE INDEX IF NOT EXISTS idx_games_num_players ON games(num_players);
        CREATE INDEX IF NOT EXISTS idx_games_status ON games(game_status);
        CREATE INDEX IF NOT EXISTS idx_games_hash ON games(game_hash);
        CREATE INDEX IF NOT EXISTS idx_moves_game_id ON game_moves(game_id);
        CREATE INDEX IF NOT EXISTS idx_moves_game_turn ON game_moves(game_id, turn_number);
    """)


def get_moves_from_db(
    input_conn: sqlite3.Connection,
    game_id: str,
    db_format: str
) -> List[Dict]:
    """Get moves from a database, handling both old and new formats.

    Returns list of dicts with standardized fields:
    - move_number, turn_number, player, phase, move_type, move_json
    """
    moves = []

    if db_format == 'game_moves':
        # New GameReplayDB format - move_json already present
        cursor = input_conn.execute("""
            SELECT move_number, turn_number, player, phase, move_type, move_json
            FROM game_moves
            WHERE game_id = ?
            ORDER BY move_number
        """, (game_id,))
        for row in cursor:
            moves.append({
                'move_number': row[0],
                'turn_number': row[1],
                'player': row[2],
                'phase': row[3],
                'move_type': row[4],
                'move_json': row[5],
            })
    elif db_format == 'moves':
        # Old format - need to convert to move_json
        cursor = input_conn.execute("""
            SELECT move_number, player, action_type, action_data
            FROM moves
            WHERE game_id = ?
            ORDER BY move_number
        """, (game_id,))
        for row in cursor:
            move_number = row[0]
            player = row[1]
            action_type = row[2]
            action_data = row[3]
            move_json = convert_old_move_to_json(player, action_type, action_data, move_number)
            moves.append({
                'move_number': move_number,
                'turn_number': move_number,  # Approximate turn from move number
                'player': player,
                'phase': 'play',  # Default phase
                'move_type': action_type,
                'move_json': move_json,
            })

    return moves


def get_initial_state_from_db(
    input_conn: sqlite3.Connection,
    game_id: str
) -> Optional[Tuple[str, int]]:
    """Get the initial state, and whether it is compressed, if available."""
    # GameReplayDB's column is initial_state_json; this script's earlier outputs have state_json
    columns = {row[1] for row in input_conn.execute("PRAGMA table_info(game_initial_state)")}
    state = next((c for c in ("initial_state_json", "state_json") if c in columns), None)
    if state is None:
        return None
    compressed = "COALESCE(compressed, 0)" if "compressed" in columns else "0"
    row = input_conn.execute(
        f"SELECT {state}, {compressed} FROM game_initial_state WHERE game_id = ?", (game_id,)
    ).fetchone()
    return (row[0], row[1]) if row and row[0] else None


def aggregate_database(
    input_path: Path,
    output_conn: sqlite3.Connection,
    seen_hashes: Set[str],
    stats: Dict[str, int],
    *,
    include_excluded: bool = False,
) -> Dict[str, int]:
    """Aggregate games from a single input database.

    Handles both old 'moves' format and new 'game_moves' format,
    outputting in GameReplayDB-compatible format.
    """
    source_name = input_path.name
    stats.setdefault("games_skipped_excluded", 0)

    try:
        input_conn = sqlite3.connect(str(input_path))
        input_conn.row_factory = sqlite3.Row
    except sqlite3.Error as e:
        logger.warning(f"Could not open {input_path}: {e}")
        stats["failed_dbs"] += 1
        return stats

    try:
        game_count = get_game_count(input_conn)
        if game_count == 0:
            logger.info(f"  Skipping {source_name}: no games")
            stats["empty_dbs"] += 1
            return stats

        # Detect source format
        db_format = detect_db_format(input_conn)
        if db_format == 'unknown':
            logger.warning(f"  Skipping {source_name}: unknown schema format")
            stats["failed_dbs"] += 1
            return stats

        logger.info(f"  Processing {source_name}: {game_count} games (format: {db_format})")

        # Detect games table columns (may vary between versions)
        cursor = input_conn.execute("PRAGMA table_info(games)")
        games_columns = {row[1] for row in cursor.fetchall()}

        # Build flexible query based on available columns
        game_id_col = 'game_id' if 'game_id' in games_columns else 'id'
        status_col = 'game_status' if 'game_status' in games_columns else 'status'
        winner_col = 'winner' if 'winner' in games_columns else (
            'winner_id' if 'winner_id' in games_columns else 'NULL'
        )
        moves_col = 'total_moves' if 'total_moves' in games_columns else (
            'move_count' if 'move_count' in games_columns else 'NULL'
        )
        # Handle ended_at vs completed_at schema difference
        ended_col = 'ended_at' if 'ended_at' in games_columns else (
            'completed_at' if 'completed_at' in games_columns else (
                'created_at' if 'created_at' in games_columns else 'NULL'
            )
        )
        created_col = 'created_at' if 'created_at' in games_columns else 'NULL'
        victory_col = 'victory_type' if 'victory_type' in games_columns else 'NULL'
        termination_col = 'termination_reason' if 'termination_reason' in games_columns else 'NULL'
        excluded_col = 'excluded_from_training' if 'excluded_from_training' in games_columns else '0'

        query = f"""
            SELECT {game_id_col} as game_id, board_type, num_players,
                   {status_col} as status, {winner_col} as winner,
                   {created_col} as created_at, {ended_col} as ended_at,
                   {moves_col} as move_count,
                   {victory_col} as victory_type,
                   {termination_col} as termination_reason,
                   {excluded_col} as excluded_from_training
            FROM games
            WHERE {status_col} IN ('completed', 'finished', 'abandoned')
        """

        games_cursor = input_conn.execute(query)

        added = 0
        skipped_dup = 0
        skipped_invalid = 0
        skipped_excluded = 0

        # One transaction per database; without it, every savepoint below is its own commit
        if not output_conn.in_transaction:
            output_conn.execute("BEGIN")

        for game_row in games_cursor:
            game_id = game_row['game_id']
            excluded_flag = 1 if game_row['excluded_from_training'] else 0
            if excluded_flag and not include_excluded:
                skipped_excluded += 1
                continue

            # Get moves using format-aware function
            moves = get_moves_from_db(input_conn, game_id, db_format)

            # Create tuple for validation (legacy format)
            game_tuple = (
                game_id,
                game_row['board_type'],
                game_row['num_players'],
                game_row['status'],
                game_row['winner'],
                game_row['created_at'],
            )
            moves_tuples = [
                (None, game_id, m['player'], m['move_type'], m['move_json'], None, m['move_number'])
                for m in moves
            ]

            # Validate
            is_valid, reason = validate_game(game_tuple, moves_tuples)
            if not is_valid:
                skipped_invalid += 1
                continue

            # Compute hash for deduplication (using move_json for consistency)
            hash_data = f"{game_row['board_type']}:{game_row['num_players']}:"
            for m in moves:
                hash_data += f"{m['player']}:{m['move_json']},"
            game_hash = hashlib.sha256(hash_data.encode()).hexdigest()[:16]

            if game_hash in seen_hashes:
                skipped_dup += 1
                continue

            # Generate new ID
            new_game_id = f"agg_{game_hash}"
            initial_state = get_initial_state_from_db(input_conn, game_id)
            actual_total_moves = len(moves)

            # Wrap per-game writes in a savepoint so a bad move row rolls back
            # cleanly without leaving partial rows or poisoning seen_hashes.
            try:
                output_conn.execute("SAVEPOINT agg_game")
                output_conn.execute("""
                    INSERT INTO games
                    (game_id, original_id, source_db, board_type, num_players,
                     game_status, winner, termination_reason, created_at, ended_at,
                     total_moves, game_hash, victory_type, excluded_from_training)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    new_game_id, game_id, source_name,
                    game_row['board_type'], game_row['num_players'],
                    game_row['status'], game_row['winner'],
                    game_row['termination_reason'],
                    game_row['created_at'], game_row['ended_at'],
                    actual_total_moves, game_hash,
                    game_row['victory_type'], excluded_flag,
                ))

                for m in moves:
                    if m['move_type'] is None or m['move_json'] is None or m['player'] is None:
                        raise sqlite3.IntegrityError(f"Null required move field in {game_id}")
                    output_conn.execute("""
                        INSERT INTO game_moves
                        (game_id, move_number, turn_number, player, phase, move_type, move_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (
                        new_game_id,
                        m['move_number'],
                        m['turn_number'] if m['turn_number'] is not None else 0,
                        m['player'],
                        m['phase'] if m['phase'] is not None else 'play',
                        m['move_type'],
                        m['move_json'],
                    ))

                if initial_state:
                    output_conn.execute("""
                        INSERT INTO game_initial_state (game_id, initial_state_json, compressed)
                        VALUES (?, ?, ?)
                    """, (new_game_id, *initial_state))

                output_conn.execute("RELEASE SAVEPOINT agg_game")
            except sqlite3.Error as game_err:
                output_conn.execute("ROLLBACK TO SAVEPOINT agg_game")
                output_conn.execute("RELEASE SAVEPOINT agg_game")
                logger.warning(f"    Skipping corrupt game {game_id} in {source_name}: {game_err}")
                skipped_invalid += 1
                continue

            seen_hashes.add(game_hash)
            added += 1

        output_conn.commit()

        stats["games_added"] += added
        stats["games_skipped_dup"] += skipped_dup
        stats["games_skipped_invalid"] += skipped_invalid
        stats["games_skipped_excluded"] += skipped_excluded
        stats["dbs_processed"] += 1

        logger.info(
            f"    Added: {added}, Dup: {skipped_dup}, Invalid: {skipped_invalid}, Excluded: {skipped_excluded}"
        )

    except sqlite3.Error as e:
        logger.warning(f"  Error processing {source_name}: {e}")
        stats["failed_dbs"] += 1

    finally:
        input_conn.close()

    return stats


_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
_SQLITE_HEADER_MAGIC = b"SQLite format 3\x00"


class OutputInstallError(RuntimeError):
    """Raised when the new aggregated DB cannot safely replace the existing output DB.

    The existing output DB (and its sidecars) are left untouched, and the newly built
    database stays on disk under its temporary path.
    """


def _has_open_handles_in_process(paths: list[Path]) -> tuple[bool, str]:
    """Return (True, reason) if any open fd in this process references ``paths``."""
    target_inodes: set[tuple[int, int]] = set()
    for path in paths:
        try:
            st = path.stat()
        except OSError as e:
            return True, f"cannot stat {path}: {e}"
        target_inodes.add((st.st_dev, st.st_ino))

    max_fd = 4096
    try:
        import resource

        soft_limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft_limit > 0:
            max_fd = min(soft_limit, 4096)
    except (ImportError, OSError, ValueError):
        pass

    for fd in range(3, max_fd):
        try:
            fd_st = os.fstat(fd)
        except OSError:
            continue
        if (fd_st.st_dev, fd_st.st_ino) in target_inodes:
            return True, f"open in current process (fd {fd})"
    return False, ""


def _acquire_exclusive_file_locks(paths: list[Path]) -> list[int]:
    """Acquire non-blocking exclusive POSIX lockf (plus flock on Linux) on ``paths``."""
    if fcntl is None:
        raise RuntimeError("fcntl locking unavailable on this platform")

    fds: list[int] = []
    try:
        for path in paths:
            fd = os.open(str(path), os.O_RDWR)
            fds.append(fd)
            fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if sys.platform.startswith("linux"):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fst = os.fstat(fd)
            pst = path.stat()
            if (fst.st_dev, fst.st_ino) != (pst.st_dev, pst.st_ino):
                raise OSError(f"{path} was replaced while locking")
        return fds
    except OSError as e:
        for fd in fds:
            with contextlib.suppress(OSError):
                os.close(fd)
        raise RuntimeError(f"file is open or locked by another program ({e})") from e


def _fold_existing_output_wal(output_path: Path) -> None:
    """Bring any -wal of ``output_path`` into the .db and verify it is idle and closed.

    Raises RuntimeError if checkpointing fails, another program has the database open,
    or -wal/-journal remains behind. Never unlinks -wal or -journal by hand.
    """
    wal_path = output_path.with_name(f"{output_path.name}-wal")
    shm_path = output_path.with_name(f"{output_path.name}-shm")
    journal_path = output_path.with_name(f"{output_path.name}-journal")
    write_lock_path = output_path.parent / f"{output_path.name}.writing"

    if write_lock_path.exists():
        raise RuntimeError(f"active write lock present: {write_lock_path}")
    if journal_path.exists():
        raise RuntimeError(f"rollback journal present: {journal_path}")

    existing_group = [p for p in (output_path, wal_path, shm_path) if p.exists()]
    is_open, open_reason = _has_open_handles_in_process(existing_group)
    if is_open:
        raise RuntimeError(f"existing output is in use ({open_reason})")

    # Probe exclusive locks before touching SQLite so a locked file is left byte-identical.
    probe_fds = _acquire_exclusive_file_locks(existing_group)
    for fd in probe_fds:
        with contextlib.suppress(OSError):
            os.close(fd)

    if wal_path.exists():
        try:
            with open(output_path, "rb") as f:
                header = f.read(20)
        except OSError as e:
            raise RuntimeError(f"cannot read header of {output_path}: {e}") from e
        if (
            len(header) < 20
            or header[:16] != _SQLITE_HEADER_MAGIC
            or header[18:20] != b"\x02\x02"
        ):
            raise RuntimeError(
                f"stray WAL file {wal_path} exists next to non-WAL or empty database {output_path}"
            )

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(output_path), timeout=0.0, isolation_level=None)
        ckpt_row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if not ckpt_row or len(ckpt_row) != 3:
            raise RuntimeError(f"WAL checkpoint returned unexpected result: {ckpt_row!r}")
        busy, log_frames, checkpointed = ckpt_row
        if busy != 0 or checkpointed != log_frames:
            raise RuntimeError(
                f"WAL checkpoint incomplete (busy={busy}, log={log_frames}, "
                f"checkpointed={checkpointed}); another program may have the database open"
            )
        if wal_path.exists() and wal_path.stat().st_size > 0:
            raise RuntimeError(
                f"WAL file {wal_path} still has uncheckpointed bytes after TRUNCATE checkpoint"
            )
        if wal_path.exists() or shm_path.exists():
            mode_row = conn.execute("PRAGMA journal_mode = DELETE").fetchone()
            if not mode_row or str(mode_row[0]).lower() != "delete":
                raise RuntimeError(
                    f"could not switch {output_path} out of WAL mode "
                    f"(journal_mode={mode_row!r})"
                )
    except sqlite3.Error as e:
        raise RuntimeError(f"WAL checkpoint failed: {e}") from e
    finally:
        if conn is not None:
            with contextlib.suppress(sqlite3.Error, OSError):
                conn.close()

    remaining_wal_or_journal = [
        p for p in (wal_path, journal_path) if p.exists()
    ]
    if remaining_wal_or_journal:
        names = ", ".join(str(p) for p in remaining_wal_or_journal)
        raise RuntimeError(
            f"SQLite sidecar file(s) still present after WAL checkpoint ({names}); "
            "another program may have the database open"
        )
    if write_lock_path.exists():
        raise RuntimeError(f"write lock appeared during checkpoint: {write_lock_path}")


def _install_output_database(tmp_output: Path, output_path: Path) -> Path | None:
    """Safely back up any existing ``output_path`` (folding its -wal first) and install ``tmp_output``.

    If folding -wal fails or another program has ``output_path`` open, leaves ``output_path``
    untouched, keeps ``tmp_output`` under its temporary path, and raises ``OutputInstallError``
    containing ``tmp_output``'s path.
    """
    wal_path = output_path.with_name(f"{output_path.name}-wal")
    shm_path = output_path.with_name(f"{output_path.name}-shm")
    journal_path = output_path.with_name(f"{output_path.name}-journal")

    existing_sidecars = [
        p for p in (wal_path, shm_path, journal_path) if p.exists()
    ]

    if not output_path.exists():
        if existing_sidecars:
            names = ", ".join(str(p) for p in existing_sidecars)
            raise OutputInstallError(
                f"Refusing to install {output_path}: orphaned SQLite sidecar(s) exist ({names}). "
                f"Existing files left untouched; new database kept at: {tmp_output}"
            )
        os.replace(tmp_output, output_path)
        return None

    try:
        _fold_existing_output_wal(output_path)
    except RuntimeError as e:
        raise OutputInstallError(
            f"Cannot safely replace existing output {output_path}: {e}. "
            f"Existing output left untouched; new database kept at: {tmp_output}"
        ) from e

    lock_targets = [output_path, shm_path] if shm_path.exists() else [output_path]
    is_open, open_reason = _has_open_handles_in_process(lock_targets)
    if is_open:
        raise OutputInstallError(
            f"Cannot safely replace existing output {output_path}: {open_reason}. "
            f"Existing output left untouched; new database kept at: {tmp_output}"
        )

    try:
        lock_fds = _acquire_exclusive_file_locks(lock_targets)
    except RuntimeError as e:
        raise OutputInstallError(
            f"Cannot safely replace existing output {output_path}: {e}. "
            f"Existing output left untouched; new database kept at: {tmp_output}"
        ) from e

    try:
        write_lock_path = output_path.parent / f"{output_path.name}.writing"
        active_sidecars = [
            p for p in (wal_path, journal_path, write_lock_path) if p.exists()
        ]
        if active_sidecars:
            found = ", ".join(str(p) for p in active_sidecars)
            raise OutputInstallError(
                f"Cannot safely replace existing output {output_path}: writer sidecar appeared ({found}). "
                f"Existing output left untouched; new database kept at: {tmp_output}"
            )

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = output_path.with_suffix(f".backup_{ts}.db")
        counter = 1
        while backup_path.exists():
            backup_path = output_path.with_suffix(f".backup_{ts}_{counter}.db")
            counter += 1

        logger.info(f"Backing up existing output to {backup_path}")
        try:
            os.link(str(output_path), str(backup_path))
        except OSError as e:
            raise OutputInstallError(
                f"Failed to back up existing output {output_path} to {backup_path}: {e}. "
                f"Existing output left untouched; new database kept at: {tmp_output}"
            ) from e
        try:
            output_path.unlink()
        except OSError as e:
            with contextlib.suppress(OSError):
                backup_path.unlink(missing_ok=True)
            raise OutputInstallError(
                f"Failed to move existing output {output_path} aside: {e}. "
                f"Existing output left untouched; new database kept at: {tmp_output}"
            ) from e

        if shm_path.exists():
            shm_path.unlink(missing_ok=True)

        try:
            os.replace(tmp_output, output_path)
        except OSError as e:
            if not output_path.exists():
                with contextlib.suppress(OSError):
                    os.replace(backup_path, output_path)
            raise OutputInstallError(
                f"Failed to install new output at {output_path}: {e}. "
                f"New database kept at: {tmp_output}"
            ) from e
        return backup_path
    finally:
        for fd in lock_fds:
            with contextlib.suppress(OSError):
                os.close(fd)


def main():
    parser = argparse.ArgumentParser(description="Aggregate cluster game databases")
    parser.add_argument("--input-dir", required=True,
                       help="Directory containing source DB files")
    parser.add_argument("--output", required=True,
                       help="Output aggregated database path")
    parser.add_argument("--pattern", default="*.db",
                       help="Glob pattern for input files (default: *.db)")
    parser.add_argument("--dry-run", action="store_true",
                       help="Show what would be done without writing")
    parser.add_argument("--include-excluded", action="store_true",
                       help="Include games marked excluded_from_training=1 (preserved with flag)")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_path = Path(args.output)

    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        sys.exit(1)

    # Find input databases
    input_dbs = sorted(input_dir.glob(args.pattern))
    if not input_dbs:
        logger.error(f"No databases found matching {args.pattern} in {input_dir}")
        sys.exit(1)

    logger.info(f"Found {len(input_dbs)} database files to aggregate")

    if args.dry_run:
        for db in input_dbs:
            try:
                with contextlib.closing(sqlite3.connect(str(db))) as conn:
                    games = get_game_count(conn)
                    moves = get_move_count(conn)
                logger.info(f"  {db.name}: {games} games, {moves} moves")
            except Exception as e:
                logger.warning(f"  {db.name}: error - {e}")
        logger.info("Dry run complete. Use without --dry-run to aggregate.")
        return

    # Create output database atomically via a temp sibling file so an existing
    # output DB is never lost or half-written if aggregation fails.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    os.close(fd)
    tmp_output = Path(tmp_name)
    tmp_output.unlink()  # SQLite makes it anew, readable like any other database

    # Track seen game hashes for deduplication
    seen_hashes: Set[str] = set()

    # Stats
    stats = {
        "dbs_processed": 0,
        "empty_dbs": 0,
        "failed_dbs": 0,
        "games_added": 0,
        "games_skipped_dup": 0,
        "games_skipped_invalid": 0,
        "games_skipped_excluded": 0,
    }

    try:
        with contextlib.closing(sqlite3.connect(str(tmp_output))) as output_conn:
            create_output_schema(output_conn)

            # Process each database
            logger.info("Starting aggregation...")
            for db_path in input_dbs:
                stats = aggregate_database(
                    db_path,
                    output_conn,
                    seen_hashes,
                    stats,
                    include_excluded=args.include_excluded,
                )

            # Add schema metadata (legacy compatibility marker).
            output_conn.execute("""
                INSERT OR REPLACE INTO schema_metadata (key, value) VALUES
                ('schema_version', ?),
                ('aggregator_version', '2.0'),
                ('created_at', ?),
                ('source_dir', ?),
                ('dbs_processed', ?),
                ('games_total', ?),
                ('games_deduped', ?)
            """, (
                str(OUTPUT_SCHEMA_VERSION),
                datetime.now().isoformat(),
                str(input_dir),
                str(stats["dbs_processed"]),
                str(stats["games_added"]),
                str(stats["games_skipped_dup"])
            ))
            output_conn.commit()
    except Exception:
        with contextlib.suppress(OSError):
            tmp_output.unlink(missing_ok=True)
        raise

    try:
        _install_output_database(tmp_output, output_path)
    except OutputInstallError as e:
        logger.error(str(e))
        sys.exit(1)

    # Summary
    logger.info("\n" + "="*60)
    logger.info("Aggregation Complete")
    logger.info("="*60)
    logger.info(f"Output: {output_path}")
    logger.info(f"DBs processed: {stats['dbs_processed']}")
    logger.info(f"Empty DBs skipped: {stats['empty_dbs']}")
    logger.info(f"Failed DBs: {stats['failed_dbs']}")
    logger.info(f"Games added: {stats['games_added']}")
    logger.info(f"Duplicates removed: {stats['games_skipped_dup']}")
    logger.info(f"Invalid games skipped: {stats['games_skipped_invalid']}")

    # Check output size
    if output_path.exists():
        size_mb = output_path.stat().st_size / (1024 * 1024)
        logger.info(f"Output size: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
