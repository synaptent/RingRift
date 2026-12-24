#!/usr/bin/env python3
"""Chunked JSONL to SQLite converter with parallel processing support.

This utility processes JSONL selfplay files in manageable chunks to avoid
memory issues with large files. It creates SQLite databases with both
game metadata AND move data (game_moves table) for training compatibility.

Output schema:
- games: Game metadata (game_id, board_type, num_players, winner, etc.)
- game_moves: Individual moves (game_id, move_number, player, move_type, move_json)

This utility supports:
- Chunked reading (configurable lines per batch)
- Parallel file processing with configurable workers
- Progress tracking and resumption
- Graceful handling of corrupted/incomplete files
- Integration with P2P orchestrator marker files

Files with games from the GPU simulator are refused, and nothing is written from
them. The other files are still converted, and the exit code is 1.

Usage:
    # Process all selfplay JSONL files with defaults
    python scripts/chunked_jsonl_converter.py

    # Process with custom settings
    python scripts/chunked_jsonl_converter.py \
        --input-dir data/selfplay \
        --output-dir data/games \
        --chunk-size 1000 \
        --workers 4 \
        --board-type square8 \
        --num-players 2

    # Dry run to see what would be processed
    python scripts/chunked_jsonl_converter.py --dry-run

    # Force reprocess all files (ignore marker)
    python scripts/chunked_jsonl_converter.py --force
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sqlite3
import sys
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# Ensure ai-service root on path for scripts/lib imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Unified logging and file format utilities
from scripts.lib.file_formats import open_jsonl_file
from scripts.lib.logging_config import setup_script_logging
from scripts.lib.simulator_games import SIMULATOR_ROUTE, SIMULATOR_SOURCES, is_simulator_game

logger = setup_script_logging("chunked_jsonl_converter")


class SimulatorFileError(ValueError):
    """The file holds games from the GPU simulator. Nothing was written from it."""


@dataclass
class ConversionStats:
    """Track conversion statistics."""
    files_processed: int = 0
    files_skipped: int = 0
    files_failed: int = 0
    games_added: int = 0
    games_skipped_duplicate: int = 0
    games_skipped_invalid: int = 0
    bytes_processed: int = 0
    start_time: float = field(default_factory=time.time)

    def summary(self) -> str:
        elapsed = time.time() - self.start_time
        rate = self.games_added / elapsed if elapsed > 0 else 0
        return (
            f"Files: {self.files_processed} processed, {self.files_skipped} skipped, "
            f"{self.files_failed} failed | "
            f"Games: {self.games_added:,} added, {self.games_skipped_duplicate:,} duplicates | "
            f"Rate: {rate:.1f} games/sec | "
            f"Time: {elapsed:.1f}s"
        )


def detect_board_type(path: Path) -> tuple[str, int]:
    """Detect board type and player count from file path.

    Checks the filename first (so parent directory names like ``/tmp/hex_test/``
    do not misclassify ``square8_2p.jsonl``), then falls back to the full path.

    Returns (board_type, num_players) tuple.
    """
    candidates = (path.name.lower(), str(path).lower())

    board_type: str | None = None
    for text in candidates:
        if "hex8" in text:
            board_type = "hex8"
            break
        if "hexagonal" in text:
            board_type = "hexagonal"
            break
        if "square19" in text or "sq19" in text:
            board_type = "square19"
            break
        if "square8" in text or "sq8" in text:
            board_type = "square8"
            break
        if "hex" in text:
            board_type = "hexagonal"
            break
    if board_type is None:
        board_type = "square8"

    num_players: int | None = None
    for text in candidates:
        if "4p" in text:
            num_players = 4
            break
        if "3p" in text:
            num_players = 3
            break
        if "2p" in text:
            num_players = 2
            break
    if num_players is None:
        num_players = 2

    return board_type, num_players


def read_jsonl_chunked(
    filepath: Path,
    chunk_size: int = 1000,
) -> Iterator[list[dict[str, Any] | None]]:
    """Read JSONL file in chunks to avoid memory issues.

    Yields lists of parsed records, each list up to chunk_size items.
    A damaged line or a read error is yielded as None, so that it counts as
    invalid and the file is read again on the next run.
    Automatically detects and handles gzip-compressed files.
    """
    chunk: list[dict[str, Any] | None] = []

    try:
        with open_jsonl_file(filepath) as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    record = None
                if isinstance(record, dict):
                    record["_source_line"] = line_num
                    chunk.append(record)
                else:
                    chunk.append(None)

                if len(chunk) >= chunk_size:
                    yield chunk
                    chunk = []

        # Yield remaining records
        if chunk:
            yield chunk

    except (OSError, IOError, PermissionError) as e:
        logger.warning(f"Error reading {filepath}: {e}")
        chunk.append(None)
        yield chunk


def get_db_connection(
    db_path: Path,
    create_if_missing: bool = True,
) -> sqlite3.Connection:
    """Get SQLite connection with proper schema."""
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")

    if create_if_missing:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT,
                num_players INTEGER,
                winner INTEGER,
                move_count INTEGER,
                total_moves INTEGER,
                game_status TEXT,
                victory_type TEXT,
                created_at TEXT,
                source TEXT,
                engine_mode TEXT,
                metadata_json TEXT
            )
        """)
        # Create index for engine_mode filtering
        conn.execute("CREATE INDEX IF NOT EXISTS idx_games_engine_mode ON games(engine_mode)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS game_moves (
                game_id TEXT NOT NULL,
                move_number INTEGER NOT NULL,
                turn_number INTEGER,
                player INTEGER,
                phase TEXT,
                move_type TEXT,
                move_json TEXT,
                PRIMARY KEY (game_id, move_number),
                FOREIGN KEY (game_id) REFERENCES games(game_id)
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_games_board_type ON games(board_type)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_games_status ON games(game_status)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_moves_game_id ON game_moves(game_id)")
        conn.commit()

    return conn


def process_chunk(
    records: list[dict[str, Any] | None],
    conn: sqlite3.Connection,
    source_file: str,
    file_stem: str,
    expected_board_type: str | None = None,
    expected_num_players: int | None = None,
) -> tuple[int, int, int]:
    """Process a chunk of records and insert into database.

    Inserts both game metadata (games table) and individual moves (game_moves table).

    Returns (added, duplicates, invalid) counts.
    """
    added = 0
    duplicates = 0
    invalid = 0

    for record in records:
        try:
            if not isinstance(record, dict):
                invalid += 1
                continue

            # Skip incomplete games
            status = record.get("status", record.get("game_status", ""))
            if status != "completed":
                invalid += 1
                continue

            # Generate unique game ID
            orig_id = record.get("game_id", record.get("_source_line", 0))
            game_id = f"{file_stem}_{orig_id}"

            # Extract moves from record (must be a non-empty list)
            moves = record.get("moves", [])
            if not isinstance(moves, list) or not moves:
                # Games without moves are not useful for training
                invalid += 1
                continue

            # Extract and validate fields
            board_type = record.get("board_type", expected_board_type or "square8")
            num_players = record.get("num_players", expected_num_players or 2)
            if not isinstance(board_type, str) or type(num_players) is not int or num_players < 2 or num_players > 4:
                invalid += 1
                continue
            if expected_board_type is not None and board_type != expected_board_type:
                invalid += 1
                continue
            if expected_num_players is not None and num_players != expected_num_players:
                invalid += 1
                continue

            winner = record.get("winner", 0)
            if winner is None:
                winner = 0
            elif type(winner) is not int or winner < 0 or winner > num_players:
                invalid += 1
                continue

            move_count = len(moves)
            victory_type = record.get("victory_type", "unknown")
            timestamp = record.get("timestamp", record.get("created_at", ""))
            # Extract engine_mode from record or nested metadata (guard metadata=None)
            raw_meta = record.get("metadata")
            meta_dict = raw_meta if isinstance(raw_meta, dict) else {}
            engine_mode = record.get("engine_mode") or meta_dict.get("engine_mode")

            # Pre-build and validate all move rows before touching SQLite so
            # unbindable move fields (e.g., player=[]) are rejected upfront.
            move_rows = []
            malformed_move = False
            for move_num, move in enumerate(moves):
                if isinstance(move, dict):
                    # Handle nested move format from Gumbel selfplay: {"move": {...}, "policy": {...}}
                    if "move" in move and isinstance(move["move"], dict):
                        inner_move = move["move"]
                    else:
                        inner_move = move
                    player = inner_move.get("player", 0)
                    move_type = inner_move.get("type", "unknown")
                    phase = inner_move.get("phase", "")
                    if (
                        type(player) is not int
                        or player < 0
                        or player > num_players
                        or not isinstance(move_type, str)
                        or not isinstance(phase, str)
                    ):
                        malformed_move = True
                        break
                    # Store only the inner move, not the wrapper with policy
                    move_json = json.dumps(inner_move)
                else:
                    # Move might be a string or other scalar format
                    player = 0
                    move_type = "unknown"
                    phase = ""
                    move_json = json.dumps({"raw": move})

                move_rows.append((
                    game_id,
                    move_num,
                    move_num // num_players,  # Approximate turn number
                    player,
                    phase,
                    move_type,
                    move_json,
                ))

            if malformed_move or not move_rows:
                invalid += 1
                continue

            # Wrap parent game + child move inserts in a per-game savepoint so
            # any mid-game database error rolls back both atomically (never
            # leaving a partial parent row that blocks a corrected retry).
            conn.execute("SAVEPOINT cjc_game")
            try:
                cursor = conn.execute("""
                    INSERT OR IGNORE INTO games
                    (game_id, board_type, num_players, winner, move_count, total_moves,
                     game_status, victory_type, created_at, source, engine_mode, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    game_id,
                    board_type,
                    num_players,
                    winner,
                    move_count,
                    move_count,
                    "completed",
                    victory_type,
                    timestamp,
                    f"jsonl:{source_file}",
                    engine_mode,
                    json.dumps(record),
                ))

                if cursor.rowcount == 1:
                    inserted_moves = 0
                    for row in move_rows:
                        mcur = conn.execute("""
                            INSERT INTO game_moves
                            (game_id, move_number, turn_number, player, phase, move_type, move_json)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                        """, row)
                        inserted_moves += mcur.rowcount
                    if inserted_moves != len(move_rows):
                        raise sqlite3.IntegrityError(
                            f"Partial move insert for {game_id}: {inserted_moves}/{len(move_rows)}"
                        )
                    conn.execute("RELEASE SAVEPOINT cjc_game")
                    added += 1
                else:
                    conn.execute("RELEASE SAVEPOINT cjc_game")
                    duplicates += 1
            except (sqlite3.Error, ValueError, KeyError, TypeError, json.JSONDecodeError):
                conn.execute("ROLLBACK TO SAVEPOINT cjc_game")
                conn.execute("RELEASE SAVEPOINT cjc_game")
                invalid += 1
                continue

        except (sqlite3.Error, ValueError, KeyError, TypeError, json.JSONDecodeError):
            invalid += 1

    conn.commit()
    return added, duplicates, invalid


def refuse_simulator_file(filepath: Path) -> None:
    """Raise SimulatorFileError if any line of the file is a GPU simulator game."""
    marks = [*SIMULATOR_SOURCES, '"move_type"']
    # A read error is left to the conversion, which counts it and reads the file again next time.
    with contextlib.suppress(OSError), open_jsonl_file(filepath) as f:
        for line_num, line in enumerate(f, 1):
            if not any(mark in line for mark in marks):
                continue
            with contextlib.suppress(json.JSONDecodeError):
                if is_simulator_game(json.loads(line)):
                    raise SimulatorFileError(f"line {line_num} is a GPU simulator game")


def process_file(
    filepath: Path,
    output_dir: Path,
    chunk_size: int,
    board_type_filter: str | None = None,
    num_players_filter: int | None = None,
) -> tuple[str, int, int, int]:
    """Process a single JSONL file.

    Returns (filepath, added, duplicates, invalid).
    Raises SimulatorFileError, before writing anything, for GPU simulator files.
    """
    # Detect board type from path
    detected_board, detected_players = detect_board_type(filepath)

    # Apply filters
    if board_type_filter and detected_board != board_type_filter:
        return str(filepath), 0, 0, 0
    if num_players_filter and detected_players != num_players_filter:
        return str(filepath), 0, 0, 0

    refuse_simulator_file(filepath)

    # Determine output database
    db_name = f"jsonl_converted_{detected_board}_{detected_players}p.db"
    db_path = output_dir / db_name

    # Process file in chunks
    total_added = 0
    total_duplicates = 0
    total_invalid = 0

    conn = get_db_connection(db_path)
    file_stem = filepath.stem
    source_file = filepath.name

    try:
        for chunk in read_jsonl_chunked(filepath, chunk_size):
            added, dups, invalid = process_chunk(
                chunk,
                conn,
                source_file,
                file_stem,
                expected_board_type=detected_board,
                expected_num_players=detected_players,
            )
            total_added += added
            total_duplicates += dups
            total_invalid += invalid
    finally:
        conn.close()

    return str(filepath), total_added, total_duplicates, total_invalid


def scan_jsonl_files(
    input_dir: Path,
    converted_files: set[str],
    min_size_bytes: int = 100,
) -> list[Path]:
    """Scan for unconverted JSONL files."""
    files = []

    for jsonl_file in input_dir.rglob("*.jsonl"):
        try:
            # Skip small/empty files
            if jsonl_file.stat().st_size < min_size_bytes:
                continue

            # Skip already converted
            rel_path = str(jsonl_file.relative_to(input_dir.parent))
            if rel_path in converted_files:
                continue

            files.append(jsonl_file)

        except (OSError, ValueError):
            continue

    return sorted(files, key=lambda f: f.stat().st_size, reverse=True)


def load_marker_file(marker_path: Path) -> set[str]:
    """Load set of already-converted file paths."""
    if not marker_path.exists():
        return set()

    try:
        content = marker_path.read_text().strip()
        return set(content.split("\n")) if content else set()
    except (OSError, IOError, PermissionError):
        return set()


def save_marker_file(marker_path: Path, converted: set[str]) -> None:
    """Save converted file paths to marker atomically."""
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(marker_path.parent),
        prefix=f".{marker_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("\n".join(sorted(converted)))
        os.replace(tmp_path, marker_path)
    except OSError as e:
        tmp_path.unlink(missing_ok=True)
        logger.warning(f"Failed to save marker file: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Chunked JSONL to SQLite converter with parallel processing"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="data/selfplay",
        help="Input directory containing JSONL files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/games",
        help="Output directory for SQLite databases",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="Number of records to process per batch (default: 500)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of parallel file processors (default: 2)",
    )
    parser.add_argument(
        "--board-type",
        type=str,
        choices=["square8", "square19", "hex8", "hexagonal"],
        help="Filter to specific board type",
    )
    parser.add_argument(
        "--num-players",
        type=int,
        choices=[2, 3, 4],
        help="Filter to specific player count",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be processed without actually processing",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force reprocess all files (ignore marker)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Resolve paths
    # Handle both relative and absolute paths
    if args.input_dir.startswith("/"):
        input_dir = Path(args.input_dir)
    else:
        input_dir = Path(__file__).parent.parent / args.input_dir

    if args.output_dir.startswith("/"):
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(__file__).parent.parent / args.output_dir

    marker_path = input_dir.parent / ".jsonl_converted"

    logger.info("=" * 60)
    logger.info("Chunked JSONL Converter")
    logger.info("=" * 60)
    logger.info(f"Input directory: {input_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Chunk size: {args.chunk_size}")
    logger.info(f"Workers: {args.workers}")
    if args.board_type:
        logger.info(f"Board type filter: {args.board_type}")
    if args.num_players:
        logger.info(f"Player count filter: {args.num_players}")
    logger.info("")

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load marker file
    converted_files = set() if args.force else load_marker_file(marker_path)
    logger.info(f"Already converted: {len(converted_files)} files")

    # Scan for files to process
    files_to_process = scan_jsonl_files(input_dir, converted_files)
    total_size = sum(f.stat().st_size for f in files_to_process)

    logger.info(f"Files to process: {len(files_to_process)}")
    logger.info(f"Total size: {total_size / (1024*1024):.1f} MB")
    logger.info("")

    if not files_to_process:
        logger.info("No files to process")
        return 0

    if args.dry_run:
        logger.info("DRY RUN - Files that would be processed:")
        for f in files_to_process[:20]:
            board, players = detect_board_type(f)
            logger.info(f"  {f.name} ({f.stat().st_size/1024:.1f}KB) -> {board}_{players}p")
        if len(files_to_process) > 20:
            logger.info(f"  ... and {len(files_to_process) - 20} more files")
        return 0

    # Process files
    stats = ConversionStats()
    newly_converted: set[str] = set()
    refused = 0

    logger.info("Starting conversion...")

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_file,
                f,
                output_dir,
                args.chunk_size,
                args.board_type,
                args.num_players,
            ): f
            for f in files_to_process
        }

        for future in as_completed(futures):
            filepath = futures[future]
            try:
                _path_str, added, dups, invalid = future.result()

                # Never mark filtered-out files as converted!
                detected_board, detected_players = detect_board_type(filepath)
                if (args.board_type and detected_board != args.board_type) or (
                    args.num_players and detected_players != args.num_players
                ):
                    stats.files_skipped += 1
                    continue

                stats.files_processed += 1
                stats.games_added += added
                stats.games_skipped_duplicate += dups
                stats.games_skipped_invalid += invalid
                stats.bytes_processed += filepath.stat().st_size

                # Mark file converted ONLY when zero invalid/rejected games occurred;
                # partial imports or transient write failures must stay eligible for
                # retry on the next default scan without requiring --force.
                if invalid == 0:
                    rel_path = str(filepath.relative_to(input_dir.parent))
                    newly_converted.add(rel_path)
                else:
                    logger.warning(
                        f"Leaving {filepath.name} unmarked ({invalid} invalid/rejected game(s)) "
                        "so corrected or retried runs re-scan it"
                    )

                # Progress logging
                if stats.files_processed % 50 == 0:
                    logger.info(f"Progress: {stats.summary()}")

            except SimulatorFileError as e:
                stats.files_failed += 1
                refused += 1
                logger.error(f"REFUSED {filepath}: {e}. Nothing was converted from this file")

            except Exception as e:
                stats.files_failed += 1
                logger.warning(f"Failed to process {filepath}: {e}")

    # Save marker file
    all_converted = converted_files | newly_converted
    save_marker_file(marker_path, all_converted)

    # Final summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("CONVERSION COMPLETE")
    logger.info("=" * 60)
    logger.info(stats.summary())
    logger.info(f"Marker file updated: {marker_path}")

    if refused:
        logger.error(f"REFUSED {refused} file(s). {SIMULATOR_ROUTE}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
