#!/usr/bin/env python
"""Merge multiple GameReplayDB SQLite databases into a single destination DB.

This utility is intended for consolidating per-run self-play / CMA-ES game
databases into a single corpus while preserving rich recording metadata.

Merging strategy
----------------

- For each source DB:
  - Require normalized game_moves storage. Legacy inline moves are replay-only.
  - Iterate over games via GameReplayDB.iterate_games(), which yields:
    (game_meta, initial_state, moves).
  - Reconstruct the final state using get_state_at_move(game_id, total_moves-1)
    when possible; fall back to replaying moves if needed.
  - Decode the existing metadata_json from the source games row (if present)
    and ensure:
      - metadata["source"] is set (falling back to the row's source column
        or "merged" if absent).
      - metadata["merged_from_db"] records the basename of the source DB.
  - Store the game into the destination DB via dest_db.store_game(...),
    recomputing history entries and snapshots using the current rules engine.

- Game ID conflicts:
  - By default (--on-conflict=skip), any game_id that already exists in the
    destination DB is skipped.
  - With --on-conflict=rename, conflicting game_ids are replaced with a new
    UUID4 while keeping all other metadata and state identical.

- Deduplication (--dedupe-by-game-id):
  - When enabled, tracks all game_ids seen across ALL source DBs and skips
    duplicates even if they don't exist in the destination yet. This is
    useful for incremental syncs where the same games may appear in multiple
    source databases.

- Canonical databases:
  - This program refuses to write to a canonical database (canonical_*.db), as it
    doesn't run the replay check. scripts/consolidate_selfplay.py and the consolidation
    daemons do.

Usage examples
--------------

From the ``ai-service`` root::

    # Merge several CMA-ES run DBs into a single corpus
    python scripts/merge_game_dbs.py \\
        --output data/games/cmaes_aggregate.db \\
        --db logs/cmaes/runs/run1/games.db \\
        --db logs/cmaes/runs/run2/games.db

    # Merge with explicit conflict handling and a source label
    python scripts/merge_game_dbs.py \\
        --output data/games/combined.db \\
        --db data/games/selfplay.square8.db \\
        --db data/games/selfplay.square19.db \\
        --on-conflict rename

    # Incremental merge with deduplication across sources
    python scripts/merge_game_dbs.py \\
        --output data/games/merged.db \\
        --db worker1/selfplay.db \\
        --db worker2/selfplay.db \\
        --dedupe-by-game-id
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sqlite3
import stat
import sys
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

# Allow imports from app/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.coordination.canonical_schema import is_canonical
from app.db import GameReplayDB
from app.db.move_data_validator import MoveDataValidator
from app.models import GameState, Move
from app.utils.sqlite_utils import sqlite_cantopen_error

# Merge state tracking file
MERGE_STATE_FILE = ".merge_state.json"

# Per-move training/telemetry columns not populated by GameReplayDB.store_game()
_MOVE_EXTRA_COLUMNS = (
    "time_remaining_ms",
    "engine_eval",
    "engine_eval_type",
    "engine_depth",
    "engine_nodes",
    "engine_pv",
    "engine_time_ms",
    "move_probs",
    "search_stats_json",
    "heuristic_features",
)


def _table_columns(db: GameReplayDB, table: str) -> set[str]:
    """Return column names for a table, or an empty set if the table is absent."""
    with db._get_conn() as conn:
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {row[1] for row in rows}


def _load_game_choices(
    src_db: GameReplayDB,
    game_id: str,
    has_choices_table: bool,
    move_number_map: dict[int, int],
) -> list[dict[str, Any]]:
    """Read all recorded game_choices rows for *game_id*, remapped to destination 0..n-1 positions."""
    if not has_choices_table:
        return []
    with src_db._get_conn() as conn:
        rows = conn.execute(
            """
            SELECT move_number, choice_type, player, options_json, selected_option_json, ai_reasoning
            FROM game_choices
            WHERE game_id = ?
            ORDER BY move_number, choice_type
            """,
            (game_id,),
        ).fetchall()
    choices: list[dict[str, Any]] = []
    for row in rows:
        raw_move_number = row["move_number"]
        if type(raw_move_number) is not int or raw_move_number not in move_number_map:
            raise ValueError(
                f"Choice for game {game_id} references unmapped move_number {raw_move_number!r}"
            )
        choices.append(
            {
                "move_number": move_number_map[raw_move_number],
                "choice_type": row["choice_type"],
                "player": row["player"],
                "options": json.loads(row["options_json"]) if row["options_json"] is not None else [],
                "selected": json.loads(row["selected_option_json"]) if row["selected_option_json"] is not None else {},
                "reasoning": row["ai_reasoning"],
            }
        )
    return choices


def _load_move_extras_and_mapping(
    src_db: GameReplayDB,
    game_id: str,
    columns: tuple[str, ...],
    expected_moves: int,
) -> tuple[dict[int, int], list[tuple[int, tuple[Any, ...]]]]:
    """Map source move_number -> destination 0..n-1 index and collect non-NULL per-move extras.

    Uses the exact same ``ORDER BY move_number`` ordering that ``get_moves_batch`` uses
    so non-zero-based or gapped source move numbers pair cleanly with ``store_game()``.
    """
    extra_sql = f", {', '.join(columns)}" if columns else ""
    with src_db._get_conn() as conn:
        rows = conn.execute(
            f"SELECT move_number{extra_sql} FROM game_moves WHERE game_id = ? ORDER BY move_number",
            (game_id,),
        ).fetchall()
    if len(rows) != expected_moves:
        raise ValueError(
            f"game_moves row count ({len(rows)}) does not match loaded moves ({expected_moves}) "
            f"for game {game_id}"
        )
    move_number_map: dict[int, int] = {}
    extras: list[tuple[int, tuple[Any, ...]]] = []
    num_cols = len(columns)
    for dest_idx, row in enumerate(rows):
        raw_move_number = row[0]
        if type(raw_move_number) is not int or raw_move_number in move_number_map:
            raise ValueError(
                f"Invalid or duplicate source move_number {raw_move_number!r} for game {game_id}"
            )
        move_number_map[raw_move_number] = dest_idx
        if num_cols:
            values = tuple(row[idx + 1] for idx in range(num_cols))
            if any(v is not None for v in values):
                extras.append((dest_idx, values))
    return move_number_map, extras


def _copy_move_extras(
    dest_db: GameReplayDB,
    game_id: str,
    columns: tuple[str, ...],
    rows: list[tuple[int, tuple[Any, ...]]],
) -> None:
    """Write preserved per-move columns onto destination game_moves rows in one transaction."""
    if not columns or not rows:
        return
    set_sql = ", ".join(f"{col} = ?" for col in columns)
    sql = f"UPDATE game_moves SET {set_sql} WHERE game_id = ? AND move_number = ?"
    with dest_db._get_conn() as conn:
        for move_number, values in rows:
            cursor = conn.execute(sql, (*values, game_id, move_number))
            if cursor.rowcount != 1:
                raise ValueError(
                    f"Expected to update 1 game_moves row for game {game_id} "
                    f"move_number={move_number}, updated {cursor.rowcount}"
                )


def _reject_empty_db_with_wal(db_path: Path) -> None:
    """Refuse to open a directory or 0-byte DB beside a -wal/-journal, which SQLite would delete."""
    try:
        db_stat = db_path.stat()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise sqlite_cantopen_error(f"{db_path} cannot be inspected: {exc}") from exc
    if stat.S_ISDIR(db_stat.st_mode):
        raise sqlite_cantopen_error(f"{db_path} is a directory, not a database file")
    if db_stat.st_size != 0:
        return

    bases = [db_path]
    if os.path.islink(db_path):
        resolved = Path(os.path.realpath(db_path))
        if resolved != db_path:
            bases.append(resolved)

    for base in bases:
        for suffix in ("-wal", "-journal"):
            sidecar = Path(f"{base}{suffix}")
            if not os.path.lexists(sidecar):
                continue
            try:
                sidecar_stat = sidecar.stat()
            except OSError as exc:
                raise sqlite_cantopen_error(
                    f"{db_path} is empty beside an unreadable {suffix} sidecar"
                ) from exc
            if not stat.S_ISREG(sidecar_stat.st_mode) or sidecar_stat.st_size > 0:
                raise sqlite_cantopen_error(
                    f"{db_path} is empty beside a non-empty {suffix} file"
                )


def _merge_state_path(output_path: str) -> Path:
    """Return a per-output merge state file path to avoid cross-output collisions."""
    out = Path(output_path)
    return out.parent / f".{out.name}{MERGE_STATE_FILE}"


def _enable_wal_mode(db_path: str) -> None:
    """Enable WAL mode for better concurrency and crash recovery."""
    try:
        with contextlib.closing(sqlite3.connect(db_path)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA cache_size=-64000")  # 64MB cache
    except (sqlite3.Error, OSError, PermissionError) as e:
        print(f"[merge_game_dbs] Warning: Could not enable WAL mode: {e}")


def _load_merge_state(output_path: str) -> dict[str, Any]:
    """Load merge state from previous run for crash recovery."""
    state_file = _merge_state_path(output_path)
    if state_file.exists():
        try:
            with open(state_file) as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    return loaded
        except (FileNotFoundError, OSError, PermissionError, json.JSONDecodeError):
            pass
    return {"processed_dbs": [], "seen_game_ids": []}


def _save_merge_state(output_path: str, state: dict[str, Any]) -> None:
    """Save merge state atomically for crash recovery."""
    state_file = _merge_state_path(output_path)
    state["updated_at"] = datetime.now().isoformat()
    tmp_path: Path | None = None
    try:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{state_file.name}.",
            suffix=".tmp",
            dir=str(state_file.parent),
        )
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, state_file)
    except Exception as e:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        print(f"[merge_game_dbs] Warning: Could not save merge state: {e}")


def _clear_merge_state(output_path: str) -> None:
    """Clear merge state after successful completion."""
    state_file = _merge_state_path(output_path)
    try:
        if state_file.exists():
            state_file.unlink()
    except (FileNotFoundError, OSError, PermissionError):
        pass


def _load_final_state(
    db: GameReplayDB,
    game_id: str,
    meta: dict[str, Any],
    initial_state: GameState,
    moves: list[Move],
) -> GameState:
    """Best-effort reconstruction of the final state for a game."""
    total_moves = meta.get("total_moves")

    if isinstance(total_moves, int) and total_moves > 0:
        try:
            state = db.get_state_at_move(game_id, total_moves - 1)
            if state is not None:
                return state
        except (sqlite3.Error, KeyError, ValueError, TypeError):
            # Fall back to replay below
            pass

    # Fallback: replay all moves from the initial state using the current engine
    from app.game_engine import GameEngine

    state = initial_state
    for move in moves:
        state = GameEngine.apply_move(state, move)
    return state


def _merge_single_db(
    dest_db: GameReplayDB,
    src_path: str,
    on_conflict: str = "skip",
    seen_game_ids: set[str] | None = None,
    *,
    store_history_entries: bool,
    compress_states: bool,
) -> dict[str, int]:
    """Merge all games from a single source DB into the destination DB.

    Args:
        dest_db: Destination database to merge into.
        src_path: Path to source database.
        on_conflict: Policy for game_id conflicts ("skip" or "rename").
        seen_game_ids: Optional set of game_ids already seen across sources.
            If provided, games with IDs in this set will be skipped (dedupe).
            New game_ids will be added to this set.
    """
    src_resolved = Path(src_path).resolve()
    dest_db_path = getattr(dest_db, "_db_path", None)
    if dest_db_path is not None and src_resolved == Path(dest_db_path).resolve():
        raise ValueError(f"Output database {dest_db_path} must not alias source database {src_path}")

    _reject_empty_db_with_wal(Path(src_path))
    MoveDataValidator.require_normalized_moves(src_path)
    stats = {"total": 0, "merged": 0, "skipped_conflict": 0, "skipped_dedupe": 0, "errors": 0}
    src_label = os.path.basename(src_path)
    dest_move_cols = _table_columns(dest_db, "game_moves")

    with GameReplayDB(src_path) as src_db:
        src_move_cols = _table_columns(src_db, "game_moves")
        shared_extra_cols = tuple(
            col for col in _MOVE_EXTRA_COLUMNS if col in src_move_cols and col in dest_move_cols
        )
        has_choices_table = bool(_table_columns(src_db, "game_choices"))
        if "moves" in (src_db._schema_columns or set()):
            with src_db._get_conn() as conn:
                omitted = conn.execute("""
                    SELECT COUNT(*) FROM games WHERE moves IS NOT NULL
                      AND NOT EXISTS (SELECT 1 FROM game_moves m WHERE m.game_id = games.game_id)
                """).fetchone()[0]
            if omitted:
                print(
                    f"[merge_game_dbs] WARNING: Skipped {omitted} game(s) with inline moves only in {src_label}",
                    file=sys.stderr,
                )
        # Even in a mixed database the batch reader can fall back to inline
        # moves per game. Keep only normalized rows and lift the 10,000 limit.
        for game_meta, initial_state, moves in src_db.iterate_games(limit=sys.maxsize, require_moves=True):
            stats["total"] += 1
            original_game_id = game_meta.get("game_id")
            if not original_game_id:
                stats["errors"] += 1
                print(f"[merge_game_dbs] WARNING: Game without game_id in {src_path}, skipping")
                continue

            game_id = original_game_id

            # Cross-source deduplication (do not record until store_game succeeds,
            # so a corrupt copy in src1 does not block a valid copy in src2)
            if seen_game_ids is not None and original_game_id in seen_game_ids:
                stats["skipped_dedupe"] += 1
                continue

            # Conflict handling (game already in destination)
            existing = dest_db.get_game_metadata(game_id)
            if existing is not None:
                if on_conflict == "skip":
                    stats["skipped_conflict"] += 1
                    if seen_game_ids is not None:
                        seen_game_ids.add(original_game_id)
                    continue
                elif on_conflict == "rename":
                    new_game_id = str(uuid.uuid4())
                    print(
                        f"[merge_game_dbs] INFO: Renaming conflicting game_id "
                        f"{game_id} -> {new_game_id} from {src_label}"
                    )
                    game_id = new_game_id
                else:
                    stats["errors"] += 1
                    print(
                        f"[merge_game_dbs] ERROR: Unknown on_conflict policy {on_conflict!r}, "
                        f"skipping game {game_id} from {src_label}"
                    )
                    continue

            # Decode existing metadata_json if present (guard non-dict JSON values)
            raw_meta_json = game_meta.get("metadata_json")
            metadata: dict[str, Any] = {}
            if raw_meta_json:
                try:
                    parsed = json.loads(raw_meta_json)
                    if isinstance(parsed, dict):
                        metadata = parsed
                except (json.JSONDecodeError, TypeError):
                    metadata = {}

            # Ensure source and provenance tagging
            if "source" not in metadata:
                metadata["source"] = game_meta.get("source") or "merged"
            # Track origin DB for later analysis
            if "merged_from_db" not in metadata:
                metadata["merged_from_db"] = src_label

            try:
                final_state = _load_final_state(
                    src_db,
                    original_game_id,
                    game_meta,
                    initial_state,
                    moves,
                )
                move_number_map, move_extras = _load_move_extras_and_mapping(
                    src_db,
                    original_game_id,
                    shared_extra_cols,
                    len(moves),
                )
                choices = _load_game_choices(
                    src_db,
                    original_game_id,
                    has_choices_table,
                    move_number_map,
                )
                dest_db.store_game(
                    game_id=game_id,
                    initial_state=initial_state,
                    final_state=final_state,
                    moves=moves,
                    choices=choices or None,
                    metadata=metadata,
                    store_history_entries=bool(store_history_entries),
                    compress_states=bool(compress_states),
                )
                if move_extras:
                    try:
                        _copy_move_extras(dest_db, game_id, shared_extra_cols, move_extras)
                    except Exception:
                        with contextlib.suppress(Exception):
                            dest_db._delete_game(game_id)
                        raise
                if seen_game_ids is not None:
                    seen_game_ids.add(original_game_id)
                    seen_game_ids.add(game_id)
                stats["merged"] += 1
            except Exception as e:
                stats["errors"] += 1
                print(
                    f"[merge_game_dbs] ERROR: Failed to merge game {original_game_id} "
                    f"from {src_label}: {e}"
                )
        if src_db.unreadable_games:
            stats["errors"] += len(src_db.unreadable_games)
            print(
                f"[merge_game_dbs] ERROR: Left out {len(src_db.unreadable_games)} games "
                f"whose moves can't be read from {src_label}"
            )

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge multiple GameReplayDB SQLite databases into one.")
    parser.add_argument(
        "--db",
        type=str,
        action="append",
        required=True,
        help="Path to a source SQLite database file. Can be specified multiple times.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Destination SQLite database path (created if it does not exist).",
    )
    parser.add_argument(
        "--on-conflict",
        type=str,
        choices=["skip", "rename"],
        default="skip",
        help=(
            "Policy when a game_id already exists in the destination DB: "
            "'skip' (default) or 'rename' to assign a new UUID."
        ),
    )
    parser.add_argument(
        "--dedupe-by-game-id",
        action="store_true",
        help=(
            "Enable cross-source deduplication: track all game_ids seen across "
            "source DBs and skip duplicates even if not in destination. "
            "Useful for incremental syncs where games may appear in multiple sources."
        ),
    )
    parser.add_argument(
        "--store-history-entries",
        action="store_true",
        help=(
            "Store full per-move state history entries (state_before/state_after) in the output DB. "
            "This can make databases ~100x larger; default is disabled (lean merge)."
        ),
    )
    parser.add_argument(
        "--compress-states",
        action="store_true",
        default=True,
        help="Compress state JSON blobs in the output DB (default: enabled).",
    )
    parser.add_argument(
        "--no-compress-states",
        action="store_true",
        help="Disable state compression in the output DB.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from previous interrupted merge (uses state file).",
    )
    parser.add_argument(
        "--wal-mode",
        action="store_true",
        default=True,
        help="Enable WAL mode for better crash recovery (default: enabled).",
    )

    args = parser.parse_args()

    if not args.db:
        print("[merge_game_dbs] ERROR: At least one --db source must be provided.")
        sys.exit(1)

    if is_canonical(args.output):
        parser.error(
            f"{args.output} is a canonical database. Games only get in there through the replay check, "
            "which this program doesn't run. Use scripts/consolidate_selfplay.py or the consolidation daemons"
        )

    output_path = Path(args.output)
    output_resolved = output_path.resolve()
    for src in args.db:
        src_path = Path(src)
        if src_path.resolve() == output_resolved or (
            src_path.exists() and output_path.exists() and os.path.samefile(src_path, output_path)
        ):
            parser.error(
                f"Output database {args.output} must not alias source database {src}."
            )

    # Check the whole batch before creating an output or copying the first game.
    try:
        _reject_empty_db_with_wal(output_path)
        for src in args.db:
            if os.path.exists(src):
                _reject_empty_db_with_wal(Path(src))
                MoveDataValidator.require_normalized_moves(src)
    except (ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))

    # Ensure output directory exists
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Enable WAL mode for crash recovery
    if args.wal_mode:
        _enable_wal_mode(args.output)

    dest_db = GameReplayDB(args.output)
    try:
        total_stats = {"total": 0, "merged": 0, "skipped_conflict": 0, "skipped_dedupe": 0, "errors": 0}

        # Load previous state for crash recovery
        merge_state = _load_merge_state(args.output) if args.resume else {"processed_dbs": [], "seen_game_ids": []}
        processed_dbs = set(merge_state.get("processed_dbs", []))

        # Initialize cross-source deduplication set if enabled
        seen_game_ids: set[str] | None = None
        if args.dedupe_by_game_id:
            seen_game_ids = set(merge_state.get("seen_game_ids", []))

        print(f"[merge_game_dbs] Merging {len(args.db)} database(s) into {args.output}")
        if args.resume and processed_dbs:
            print(f"[merge_game_dbs] Resuming: {len(processed_dbs)} DBs already processed")
        if args.dedupe_by_game_id:
            print("[merge_game_dbs] Cross-source deduplication enabled")
        if args.wal_mode:
            print("[merge_game_dbs] WAL mode enabled for crash recovery")
        if args.store_history_entries:
            print(
                "[merge_game_dbs] WARNING: --store-history-entries enabled; output DBs can grow very large.",
                file=sys.stderr,
            )

        compress_states = bool(args.compress_states) and not bool(args.no_compress_states)

        for src in args.db:
            # Skip already processed DBs when resuming
            src_norm = os.path.normpath(os.path.abspath(src))
            if src_norm in processed_dbs:
                print(f"[merge_game_dbs] Skipping (already processed): {src}")
                continue
            if not os.path.exists(src):
                print(f"[merge_game_dbs] WARNING: Source DB not found: {src}, skipping")
                continue

            print(f"[merge_game_dbs] Processing source DB: {src}")
            stats = _merge_single_db(
                dest_db,
                src,
                on_conflict=args.on_conflict,
                seen_game_ids=seen_game_ids,
                store_history_entries=bool(args.store_history_entries),
                compress_states=compress_states,
            )
            for key in total_stats:
                total_stats[key] += stats.get(key, 0)

            # Save state after each DB for crash recovery
            processed_dbs.add(src_norm)
            _save_merge_state(args.output, {
                "processed_dbs": list(processed_dbs),
                "seen_game_ids": list(seen_game_ids) if seen_game_ids else [],
                "total_stats": total_stats,
            })

        # Clear state file on successful completion
        _clear_merge_state(args.output)
    finally:
        with contextlib.suppress(Exception):
            if hasattr(dest_db, "close"):
                dest_db.close()

    print("\n[merge_game_dbs] Merge complete.")
    print(f"  Total games seen:     {total_stats['total']}")
    print(f"  Games merged:         {total_stats['merged']}")
    print(f"  Conflicts skipped:    {total_stats['skipped_conflict']}")
    if args.dedupe_by_game_id:
        print(f"  Duplicates skipped:   {total_stats['skipped_dedupe']}")
    print(f"  Errors during merge:  {total_stats['errors']}")


if __name__ == "__main__":
    main()
