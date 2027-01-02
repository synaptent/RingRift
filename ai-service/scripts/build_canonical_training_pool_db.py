#!/usr/bin/env python3
"""Build a canonical training-pool GameReplayDB from many sources.

Policy:
  - Enforce *per-game* canonical-history + TS↔Python replay parity gates.
  - Exclude holdout sources (tournament/eval) from the training pool.
  - Optionally copy holdout games to a separate holdout DB.
  - Optionally quarantine failing games to a separate DB.
  - Stop before copying from any source if a parity check is incomplete.

This is intended to be the single ingestion point for training data: any
generator (selfplay, CMA-ES, soaks, hybrids) can write to a staging DB, and
only games that pass strict gates are merged into the training pool.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AI_SERVICE_ROOT.parent

if str(AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_ROOT))

import contextlib

from app.db.game_replay import GameReplayDB
from app.training.export_source_policy import _is_truthy_db_value
from app.training.training_exclusions import has_reserved_id, is_reserved_id, source_is_reserved
from app.utils.sqlite_utils import open_readonly_sqlite
from app.rules.history_validation import (
    validate_canonical_config_for_game,
    validate_canonical_history_for_game,
)

DEFAULT_HOLDOUT_SOURCE_SUBSTRINGS = (
    "tournament",
    "elo_tournament",
    "gauntlet",
    "soak_test",
    "self_play_soak",
    "selfplay_soak",
    "evaluation",
    "eval",
)

@dataclass(frozen=True)
class GateFailure:
    kind: str  # structural | semantic | config | history | holdout | filtered_out
    reason: str
    details: dict[str, Any]


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH", "")
    parts = [p for p in pythonpath.split(os.pathsep) if p]
    if str(AI_SERVICE_ROOT) not in parts:
        parts.insert(0, str(AI_SERVICE_ROOT))
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def _connect_sqlite(db_path: Path, *, readonly: bool) -> sqlite3.Connection:
    if readonly:
        return open_readonly_sqlite(db_path, timeout=60.0, recover_hot_journal=True)
    return sqlite3.connect(str(db_path), timeout=60.0)


def _normalize_source(value: str | None) -> str:
    return (value or "").strip().lower()


def _is_holdout_source(source: str | None, substrings: Sequence[str]) -> bool:
    norm = _normalize_source(source)
    if not norm:
        return False
    return any(token in norm for token in substrings)


def _list_games(
    db_path: Path,
    *,
    board_type: str | None,
    num_players: int | None,
    require_completed: bool,
    include_excluded: bool = False,
) -> dict[str, dict[str, Any]]:
    conn = _connect_sqlite(db_path, readonly=True)
    try:
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(games)").fetchall()}
        metadata = "metadata_json" if "metadata_json" in cols else "NULL"
        excluded = "excluded_from_training" if "excluded_from_training" in cols else "NULL"
        query = (
            f"SELECT game_id, board_type, num_players, game_status, source, {metadata}, {excluded} "
            "FROM games WHERE 1=1"
        )
        params: list[Any] = []
        if not include_excluded and "excluded_from_training" in cols:
            query += " AND COALESCE(excluded_from_training, 0) = 0"
        if board_type:
            query += " AND board_type = ?"
            params.append(board_type)
        if num_players is not None:
            query += " AND num_players = ?"
            params.append(int(num_players))
        if require_completed:
            query += " AND game_status = 'completed'"
        rows = conn.execute(query, params).fetchall()
        result: dict[str, dict[str, Any]] = {}
        for game_id, bt, np, status, source, raw, flag in rows:
            extra = json.loads(raw) if raw else {}
            if not isinstance(extra, dict):
                raise ValueError(f"Invalid metadata for game {game_id}")
            result[str(game_id)] = {
                "game_id": str(game_id),
                "board_type": bt,
                "num_players": int(np),
                "game_status": status,
                "source": source,
                "embedded_source": extra.get("source"),
                "reserved_alias": has_reserved_id(extra),
                "excluded": _is_truthy_db_value(flag) or _is_truthy_db_value(extra.get("excluded_from_training")),
            }
        return result
    finally:
        conn.close()


def _looks_like_game_replay_db(db_path: Path) -> bool:
    """Heuristic filter so --scan-dir doesn't ingest non-GameReplayDB sqlite files."""
    try:
        conn = _connect_sqlite(db_path, readonly=True)
    except (sqlite3.Error, OSError):
        return False

    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        tables = {str(r[0]) for r in rows}
        required = {"games", "game_moves", "game_initial_state"}
        return required.issubset(tables)
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def _run_parity_summary(
    db_path: Path,
    *,
    work_dir: Path,
    game_ids: Sequence[str],
) -> dict[str, Any]:
    # JSON preserves embedded newlines and leading '#'. The harness still
    # trims each value and ignores blanks, so those IDs cannot be sent safely.
    if not game_ids or any(not gid or gid.strip() != gid for gid in game_ids):
        raise ValueError("Every parity game ID must be nonempty without surrounding whitespace")
    include_path = work_dir / f"include_game_ids.{uuid.uuid4().hex}.json"
    include_path.write_text(json.dumps(list(game_ids)), encoding="utf-8")
    summary_path = work_dir / f"parity_summary.{db_path.stem}.{uuid.uuid4().hex}.json"
    cmd = [
        sys.executable,
        str((AI_SERVICE_ROOT / "scripts" / "check_ts_python_replay_parity.py").resolve()),
        "--db",
        str(db_path),
        "--compact",
        "--mode",
        "legacy",
        "--view",
        "post_move",
        "--summary-json",
        str(summary_path),
        "--include-game-ids-file",
        str(include_path),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(AI_SERVICE_ROOT),
        env=_build_env(),
        text=True,
        capture_output=True,
    )
    # Legacy mode reports individual failures in JSON and exits zero. A
    # nonzero exit here means the invocation itself did not complete.
    if proc.returncode:
        raise RuntimeError(f"Replay parity check for {db_path} exited with status {proc.returncode}")
    if not summary_path.exists():
        raise RuntimeError(
            "Parity harness did not produce a summary JSON.\n"
            f"cmd={' '.join(cmd)}\n"
            f"rc={proc.returncode}\n"
            f"stdout={proc.stdout[-2000:]}\n"
            f"stderr={proc.stderr[-2000:]}"
        )
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise RuntimeError(f"Failed to parse parity summary JSON: {summary_path}: {e}") from e
    _require_parity_coverage(db_path, summary, len(game_ids))
    _require_failure_details(db_path, summary, set(game_ids))
    return summary


def _require_parity_coverage(db_path: Path, summary: dict[str, Any], count: int) -> None:
    """The parity query can omit requested IDs before applying its filter."""
    if not isinstance(summary, dict):
        raise RuntimeError(f"Incomplete parity coverage for {db_path}: expected summary for {count} games")
    expected = {
        "total_databases": 1,
        "total_games_checked": count,
        "filtered_game_ids_count": count,
        "filtered_game_ids_found_count": count,
        "filtered_game_ids_missing_count": 0,
    }
    for field, required in expected.items():
        value = summary.get(field)
        if type(value) is not int or value != required:
            reported = str(value) if type(value) is int else type(value).__name__
            raise RuntimeError(
                f"Incomplete parity coverage for {db_path}: {field} expected {required}, reported {reported}"
            )
    if summary.get("filtered_game_ids_missing_sample") != []:
        raise RuntimeError(f"Incomplete parity coverage for {db_path}: expected empty filtered_game_ids_missing_sample")


def _require_failure_details(db_path: Path, summary: dict[str, Any], pending: set[str]) -> None:
    """The parity producer reports each failed game in exactly one category."""
    seen: set[str] = set()
    for count_key, details_key in (
        ("games_with_structural_issues", "structural_issues"),
        ("games_with_semantic_divergence", "semantic_divergences"),
    ):
        count = summary.get(count_key)
        entries = summary.get(details_key)
        if type(count) is not int or count < 0:
            raise RuntimeError(f"Invalid parity summary for {db_path}: {count_key} must be a nonnegative integer")
        if not isinstance(entries, list) or len(entries) != count:
            raise RuntimeError(f"Invalid parity summary for {db_path}: {details_key} does not match {count_key}")
        for entry in entries:
            game_id = entry.get("game_id") if isinstance(entry, dict) else None
            if not isinstance(game_id, str) or not game_id or game_id not in pending or game_id in seen:
                raise RuntimeError(f"Invalid parity summary for {db_path}: invalid or repeated ID in {details_key}")
            seen.add(game_id)


def _extract_gate_failures(parity_summary: dict[str, Any]) -> dict[str, GateFailure]:
    failures: dict[str, GateFailure] = {}

    for entry in parity_summary.get("structural_issues", []) or []:
        game_id = str(entry.get("game_id", ""))
        if not game_id:
            continue
        failures[game_id] = GateFailure(
            kind="structural",
            reason=str(entry.get("structure", "structural_issue")),
            details={
                "structure": entry.get("structure"),
                "structure_reason": entry.get("structure_reason"),
                "db_path": entry.get("db_path"),
            },
        )

    for entry in parity_summary.get("semantic_divergences", []) or []:
        game_id = str(entry.get("game_id", ""))
        if not game_id:
            continue
        failures[game_id] = GateFailure(
            kind="semantic",
            reason="semantic_divergence",
            details={
                "diverged_at": entry.get("diverged_at"),
                "mismatch_kinds": entry.get("mismatch_kinds"),
                "mismatch_context": entry.get("mismatch_context"),
                "db_path": entry.get("db_path"),
            },
        )

    # NOTE: end_of_game_only divergences are acceptable for training and are
    # intentionally not treated as failures.
    return failures


def _validate_single_config(
    db_path: Path,
    game_id: str,
) -> tuple[str, GateFailure | None]:
    """Validate a single game's config. Thread-safe - opens its own DB connection."""
    try:
        with contextlib.closing(GameReplayDB(str(db_path))) as db:
            report = validate_canonical_config_for_game(db, game_id)
            if not getattr(report, "is_canonical", False):
                return game_id, GateFailure(
                    kind="config",
                    reason="non_canonical_config",
                    details={"issues": [asdict(issue) for issue in (report.issues or [])], "db_path": str(db_path)},
                )
            return game_id, None
    except Exception as exc:
        return game_id, GateFailure(
            kind="config",
            reason="config_validation_error",
            details={"error": f"{type(exc).__name__}: {exc}", "db_path": str(db_path)},
        )


def _extract_noncanonical_config_failures(
    db_path: Path,
    game_ids: Iterable[str],
    parallel_workers: int = 1,
) -> dict[str, GateFailure]:
    failures: dict[str, GateFailure] = {}
    game_id_list = list(game_ids)

    if not game_id_list:
        return failures

    if parallel_workers <= 1:
        # Sequential path (original behavior)
        try:
            db = GameReplayDB(str(db_path))
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            for gid in game_id_list:
                failures[str(gid)] = GateFailure(
                    kind="config",
                    reason="config_validation_error",
                    details={"error": msg, "db_path": str(db_path)},
                )
            return failures

        with contextlib.closing(db):
            for gid in game_id_list:
                game_id = str(gid)
                try:
                    report = validate_canonical_config_for_game(db, game_id)
                except Exception as exc:
                    failures[game_id] = GateFailure(
                        kind="config",
                        reason="config_validation_error",
                        details={"error": f"{type(exc).__name__}: {exc}", "db_path": str(db_path)},
                    )
                    continue
                if not getattr(report, "is_canonical", False):
                    failures[game_id] = GateFailure(
                        kind="config",
                        reason="non_canonical_config",
                        details={"issues": [asdict(issue) for issue in (report.issues or [])], "db_path": str(db_path)},
                    )
        return failures

    # Parallel path - each worker opens its own DB connection
    with ThreadPoolExecutor(max_workers=parallel_workers) as executor:
        futures = {
            executor.submit(_validate_single_config, db_path, str(gid)): str(gid)
            for gid in game_id_list
        }
        for future in as_completed(futures):
            try:
                game_id, failure = future.result()
                if failure is not None:
                    failures[game_id] = failure
            except Exception as exc:
                game_id = futures[future]
                failures[game_id] = GateFailure(
                    kind="config",
                    reason="config_validation_error",
                    details={"error": f"ThreadPool error: {exc}", "db_path": str(db_path)},
                )

    return failures


def _validate_single_history(
    db_path: Path,
    game_id: str,
) -> tuple[str, GateFailure | None]:
    """Validate a single game's history. Thread-safe - opens its own DB connection."""
    try:
        with contextlib.closing(GameReplayDB(str(db_path))) as db:
            report = validate_canonical_history_for_game(db, game_id)
            if not getattr(report, "is_canonical", False):
                return game_id, GateFailure(
                    kind="history",
                    reason="non_canonical_history",
                    details={
                        "issues": [asdict(issue) for issue in (report.issues or [])],
                        "db_path": str(db_path),
                    },
                )
            return game_id, None
    except Exception as exc:
        return game_id, GateFailure(
            kind="history",
            reason="history_validation_error",
            details={"error": f"{type(exc).__name__}: {exc}", "db_path": str(db_path)},
        )


def _extract_noncanonical_history_failures(
    db_path: Path,
    game_ids: Iterable[str],
    parallel_workers: int = 1,
) -> dict[str, GateFailure]:
    failures: dict[str, GateFailure] = {}
    game_id_list = list(game_ids)

    if not game_id_list:
        return failures

    if parallel_workers <= 1:
        # Sequential path (original behavior)
        try:
            db = GameReplayDB(str(db_path))
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            for gid in game_id_list:
                failures[str(gid)] = GateFailure(
                    kind="history",
                    reason="history_validation_error",
                    details={"error": msg, "db_path": str(db_path)},
                )
            return failures

        with contextlib.closing(db):
            for gid in game_id_list:
                game_id = str(gid)
                try:
                    report = validate_canonical_history_for_game(db, game_id)
                except Exception as exc:
                    failures[game_id] = GateFailure(
                        kind="history",
                        reason="history_validation_error",
                        details={"error": f"{type(exc).__name__}: {exc}", "db_path": str(db_path)},
                    )
                    continue

                if not getattr(report, "is_canonical", False):
                    failures[game_id] = GateFailure(
                        kind="history",
                        reason="non_canonical_history",
                        details={
                            "issues": [asdict(issue) for issue in (report.issues or [])],
                            "db_path": str(db_path),
                        },
                    )
        return failures

    # Parallel path - each worker opens its own DB connection
    with ThreadPoolExecutor(max_workers=parallel_workers) as executor:
        futures = {
            executor.submit(_validate_single_history, db_path, str(gid)): str(gid)
            for gid in game_id_list
        }
        for future in as_completed(futures):
            try:
                game_id, failure = future.result()
                if failure is not None:
                    failures[game_id] = failure
            except Exception as exc:
                game_id = futures[future]
                failures[game_id] = GateFailure(
                    kind="history",
                    reason="history_validation_error",
                    details={"error": f"ThreadPool error: {exc}", "db_path": str(db_path)},
                )

    return failures


def _select_existing_game_ids(db_path: Path, game_ids: Sequence[str]) -> set[str]:
    """Return the subset of `game_ids` already present in `db_path`."""
    if not game_ids:
        return set()
    try:
        if not db_path.exists() or db_path.stat().st_size <= 0:
            return set()
    except OSError:
        return set()

    conn = _connect_sqlite(db_path, readonly=True)
    try:
        found: set[str] = set()
        batch_size = 500
        for i in range(0, len(game_ids), batch_size):
            batch = list(game_ids[i : i + batch_size])
            placeholders = ", ".join(["?"] * len(batch))
            rows = conn.execute(
                f"SELECT game_id FROM games WHERE game_id IN ({placeholders})",
                batch,
            ).fetchall()
            for (gid,) in rows:
                found.add(str(gid))
        return found
    finally:
        conn.close()


def _ensure_db_initialized(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists() and db_path.stat().st_size > 0:
        return
    with contextlib.closing(GameReplayDB(str(db_path))):
        pass


def _table_exists(conn: sqlite3.Connection, db_name: str, table: str) -> bool:
    row = conn.execute(
        f"SELECT 1 FROM {db_name}.sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, db_name: str, table: str) -> list[str]:
    rows = conn.execute(f"PRAGMA {db_name}.table_info({table})").fetchall()
    # rows: (cid, name, type, notnull, dflt_value, pk)
    return [str(r[1]) for r in rows]


GAME_TABLES = (
    "games", "game_players", "game_initial_state", "game_moves",
    "game_state_snapshots", "game_choices", "game_history_entries",
)


def _require_same_game(left: Path, right: Path, game_id: str) -> None:
    """Two passing sources may disagree. Never splice records from them."""
    def rows(conn: sqlite3.Connection, table: str):
        if not _table_exists(conn, "main", table):
            return None
        fields = _table_columns(conn, "main", table)
        records = conn.execute(f"SELECT * FROM {table} WHERE game_id = ?", (game_id,))
        return fields, Counter(records)

    with contextlib.closing(_connect_sqlite(left, readonly=True)) as a, \
            contextlib.closing(_connect_sqlite(right, readonly=True)) as b:
        for table in GAME_TABLES:
            if rows(a, table) != rows(b, table):
                raise ValueError(f"Conflicting duplicate game in {table}")


def _copy_game_rows(
    *,
    dest_conn: sqlite3.Connection,
    src_alias: str,
    game_ids: Sequence[str],
) -> dict[str, int]:
    """Copy rows for the given game_ids from src_alias into main DB.

    Returns per-table inserted row counts (best-effort).
    """
    tables = [(name, "game_id") for name in GAME_TABLES]

    inserted: dict[str, int] = {}
    dest_conn.execute("PRAGMA foreign_keys=OFF")
    try:
        for table, key_col in tables:
            if not _table_exists(dest_conn, "main", table) or not _table_exists(dest_conn, src_alias, table):
                continue

            dest_cols = _table_columns(dest_conn, "main", table)
            src_cols = _table_columns(dest_conn, src_alias, table)
            common_cols = [c for c in dest_cols if c in set(src_cols)]
            if not common_cols or key_col not in common_cols:
                continue

            cols_sql = ", ".join(common_cols)

            total = 0
            batch_size = 250
            for i in range(0, len(game_ids), batch_size):
                batch = list(game_ids[i : i + batch_size])
                placeholders = ", ".join(["?"] * len(batch))
                sql = (
                    f"INSERT OR ABORT INTO {table} ({cols_sql}) "
                    f"SELECT {cols_sql} FROM {src_alias}.{table} "
                    f"WHERE {key_col} IN ({placeholders})"
                )
                cur = dest_conn.execute(sql, batch)
                # sqlite3 cursor rowcount is best-effort; OK for reporting.
                with contextlib.suppress(Exception):
                    total += int(cur.rowcount or 0)

            inserted[table] = total
    finally:
        dest_conn.execute("PRAGMA foreign_keys=ON")

    return inserted


def _attach_copy_detach(
    *,
    dest_db: Path,
    src_db: Path,
    game_ids: Sequence[str],
) -> dict[str, int]:
    if not game_ids:
        return {}

    conn = _connect_sqlite(dest_db, readonly=False)
    try:
        alias = f"src_{uuid.uuid4().hex}"
        conn.execute("ATTACH DATABASE ? AS " + alias, (str(src_db),))
        try:
            stats = _copy_game_rows(dest_conn=conn, src_alias=alias, game_ids=game_ids)
            conn.commit()
            return stats
        except Exception:
            with contextlib.suppress(sqlite3.Error):
                conn.rollback()
            raise
        finally:
            conn.execute("DETACH DATABASE " + alias)
    finally:
        conn.close()


def build_pool(
    *,
    input_dbs: Sequence[Path],
    output_db: Path,
    holdout_db: Path | None,
    quarantine_db: Path | None,
    board_type: str | None,
    num_players: int | None,
    require_completed: bool,
    holdout_source_substrings: Sequence[str],
    report_json: Path | None,
    recheck_existing: bool,
    parallel_workers: int = 1,
) -> int:
    if type(parallel_workers) is not int or parallel_workers < 1:
        raise ValueError(f"parallel_workers must be a positive integer, got {parallel_workers!r}")

    for label, candidate in (
        ("--output-db", output_db),
        ("--holdout-db", holdout_db),
        ("--quarantine-db", quarantine_db),
        ("--report-json", report_json),
    ):
        if candidate is not None and candidate.exists() and candidate.is_dir():
            raise SystemExit(f"{label} must be a file path, not a directory: {candidate}")
    for db_path in input_dbs:
        if db_path.exists() and db_path.is_dir():
            raise SystemExit(f"Input DB must be a file path, not a directory: {db_path}")

    resolved_output = output_db.resolve()
    resolved_holdout = holdout_db.resolve() if holdout_db is not None else None
    resolved_quarantine = quarantine_db.resolve() if quarantine_db is not None else None
    if resolved_holdout is not None and resolved_holdout == resolved_output:
        raise SystemExit("--holdout-db must be different from --output-db")
    if resolved_quarantine is not None and resolved_quarantine == resolved_output:
        raise SystemExit("--quarantine-db must be different from --output-db")
    if (
        resolved_holdout is not None
        and resolved_quarantine is not None
        and resolved_holdout == resolved_quarantine
    ):
        raise SystemExit("--quarantine-db must be different from --holdout-db")
    if report_json is not None:
        resolved_report = report_json.resolve()
        db_targets = {resolved_output, *(p.resolve() for p in input_dbs)}
        if resolved_holdout is not None:
            db_targets.add(resolved_holdout)
        if resolved_quarantine is not None:
            db_targets.add(resolved_quarantine)
        if resolved_report in db_targets:
            raise SystemExit(
                f"--report-json must not point to an input or output database: {report_json}"
            )

    _ensure_db_initialized(output_db)
    if holdout_db is not None:
        _ensure_db_initialized(holdout_db)
    if quarantine_db is not None:
        _ensure_db_initialized(quarantine_db)

    # Collect reservations across all inputs before copying the first row.
    # A self-play copy can otherwise win simply by appearing first.
    holdout_source_substrings = tuple(dict.fromkeys((*DEFAULT_HOLDOUT_SOURCE_SUBSTRINGS, *holdout_source_substrings)))

    def reserved(meta: dict[str, Any]) -> bool:
        return meta["excluded"] or meta["reserved_alias"] or is_reserved_id(meta["game_id"]) or any(
            source_is_reserved(meta.get(field)) or _is_holdout_source(meta.get(field), holdout_source_substrings)
            for field in ("source", "embedded_source")
        )

    def existing_members(path: Path | None) -> set[str]:
        if path is None:
            return set()
        with contextlib.closing(_connect_sqlite(path, readonly=True)) as conn:
            return {str(row[0]) for row in conn.execute("SELECT game_id FROM games")}

    held = existing_members(holdout_db)
    quarantined = existing_members(quarantine_db)
    for db_path in [*input_dbs, output_db]:
        # Split membership survives a changed status, filter or exclusion flag.
        for game_id, meta in _list_games(
            db_path, board_type=None, num_players=None, require_completed=False, include_excluded=True
        ).items():
            if reserved(meta):
                held.add(game_id)
    prospective_training = existing_members(output_db)
    if prospective_training.intersection(held | quarantined):
        raise ValueError("Existing training pool overlaps held or quarantined games. Build a new pool.")

    report: dict[str, Any] = {
        "timestamp": time.time(),
        "board_type": board_type,
        "num_players": num_players,
        "require_completed": bool(require_completed),
        "holdout_source_substrings": list(holdout_source_substrings),
        "inputs": [],
        "totals": {
            "games_seen": 0,
            "games_skipped_existing": 0,
            "games_gated": 0,
            "training_candidates": 0,
            "holdout_candidates": 0,
            "training_passed": 0,
            "training_failed": 0,
            "holdout_passed": 0,
            "holdout_failed": 0,
        },
    }

    # Validate the entire proposed split before writing any database. A
    # later source may contradict an earlier pass for the same game.
    plan: list[tuple[Path, Path, list[str]]] = []
    rejected: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="ringrift_pool_gate_") as td:
        work_dir = Path(td)

        for db_path in input_dbs:
            games = _list_games(
                db_path,
                board_type=board_type,
                num_players=num_players,
                require_completed=require_completed,
            )
            if not games:
                continue

            candidate_ids = sorted(games.keys())
            skipped_existing: set[str] = set()
            pending_ids = candidate_ids
            if recheck_existing:
                # A new validation does not release an existing quarantine.
                skipped_existing = quarantined.intersection(candidate_ids)
                pending_ids = [gid for gid in candidate_ids if gid not in skipped_existing]
            else:
                already_seen: set[str] = set()
                already_seen.update(_select_existing_game_ids(output_db, candidate_ids))
                if holdout_db is not None:
                    already_seen.update(_select_existing_game_ids(holdout_db, candidate_ids))
                if quarantine_db is not None:
                    already_seen.update(_select_existing_game_ids(quarantine_db, candidate_ids))
                skipped_existing = already_seen
                if skipped_existing:
                    pending_ids = [gid for gid in candidate_ids if gid not in skipped_existing]

            if not pending_ids:
                report["inputs"].append(
                    {
                        "db_path": str(db_path),
                        "games_considered": len(games),
                        "games_skipped_existing": len(skipped_existing),
                        "games_gated": 0,
                        "training_candidates": 0,
                        "holdout_candidates": 0,
                        "training_passed": 0,
                        "training_failed": 0,
                        "holdout_passed": 0,
                        "holdout_failed": 0,
                        "parity_summary": None,
                    }
                )
                totals = report["totals"]
                totals["games_seen"] += len(games)
                totals["games_skipped_existing"] += len(skipped_existing)
                continue

            parity_summary = _run_parity_summary(
                db_path,
                work_dir=work_dir,
                game_ids=pending_ids,
            )
            failures = _extract_gate_failures(parity_summary)
            config_failures = _extract_noncanonical_config_failures(
                db_path, pending_ids, parallel_workers=parallel_workers
            )
            for game_id, failure in config_failures.items():
                failures.setdefault(game_id, failure)
            history_failures = _extract_noncanonical_history_failures(
                db_path, pending_ids, parallel_workers=parallel_workers
            )
            for game_id, failure in history_failures.items():
                failures.setdefault(game_id, failure)

            training_ids: list[str] = []
            holdout_ids: list[str] = []
            failed_training_ids: list[str] = []
            failed_holdout_ids: list[str] = []

            pending_set = set(pending_ids)
            for game_id, meta in games.items():
                if game_id not in pending_set:
                    continue
                is_holdout = game_id in held
                if not is_holdout and reserved(meta):
                    raise ValueError("Source membership changed during pool construction")

                failure = failures.get(game_id)
                if failure is not None:
                    if is_holdout:
                        failed_holdout_ids.append(game_id)
                    else:
                        failed_training_ids.append(game_id)
                    continue

                if is_holdout:
                    holdout_ids.append(game_id)
                else:
                    training_ids.append(game_id)

            report["inputs"].append(
                {
                    "db_path": str(db_path),
                    "games_considered": len(games),
                    "games_skipped_existing": len(skipped_existing),
                    "games_gated": len(pending_ids),
                    "training_candidates": len(training_ids) + len(failed_training_ids),
                    "holdout_candidates": len(holdout_ids) + len(failed_holdout_ids),
                    "training_passed": len(training_ids),
                    "training_failed": len(failed_training_ids),
                    "holdout_passed": len(holdout_ids),
                    "holdout_failed": len(failed_holdout_ids),
                    "parity_summary": {
                        "games_with_semantic_divergence": parity_summary.get("games_with_semantic_divergence"),
                        "games_with_structural_issues": parity_summary.get("games_with_structural_issues"),
                        "games_with_non_canonical_history": parity_summary.get("games_with_non_canonical_history"),
                        "games_with_non_canonical_config": len(config_failures),
                        "games_with_non_canonical_history_gate": len(history_failures),
                        "passed_canonical_parity_gate": parity_summary.get("passed_canonical_parity_gate"),
                        "total_games_checked": parity_summary.get("total_games_checked"),
                    },
                }
            )

            totals = report["totals"]
            totals["games_seen"] += len(games)
            totals["games_skipped_existing"] += len(skipped_existing)
            totals["games_gated"] += len(pending_ids)
            totals["training_candidates"] += len(training_ids) + len(failed_training_ids)
            totals["holdout_candidates"] += len(holdout_ids) + len(failed_holdout_ids)
            totals["training_passed"] += len(training_ids)
            totals["training_failed"] += len(failed_training_ids)
            totals["holdout_passed"] += len(holdout_ids)
            totals["holdout_failed"] += len(failed_holdout_ids)

            failed_ids = sorted(set(failed_training_ids + failed_holdout_ids))
            rejected.update(failed_ids)
            prospective_training.update(training_ids)
            plan.append((output_db, db_path, training_ids))
            if holdout_db is not None:
                plan.append((holdout_db, db_path, holdout_ids))
            if quarantine_db is not None:
                plan.append((quarantine_db, db_path, failed_ids))

    if prospective_training.intersection(rejected | held | quarantined):
        raise ValueError("Conflicting training and exclusion decisions for the same game")
    owner: dict[tuple[Path, str], Path] = {}
    unique = []
    for destination, source, ids in plan:
        present = _select_existing_game_ids(destination, ids)
        selected = []
        for game_id in ids:
            key = destination, game_id
            prior = destination if game_id in present else owner.get(key)
            if prior is not None:
                _require_same_game(prior, source, game_id)
                continue
            owner[key] = source
            selected.append(game_id)
        if selected:
            unique.append((destination, source, selected))
    for destination, source, ids in unique:
        _attach_copy_detach(dest_db=destination, src_db=source, game_ids=ids)

    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(dir=report_json.parent, prefix=f".{report_json.name}.", suffix=".tmp")
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(report, indent=2, sort_keys=True))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, report_json)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise

    print(json.dumps(report["totals"], indent=2, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-db",
        action="append",
        default=[],
        help="Path to an input GameReplayDB (repeatable).",
    )
    parser.add_argument(
        "--scan-dir",
        action="append",
        default=[],
        help=(
            "Recursively scan a directory for *.db / games.db files to ingest "
            "(repeatable)."
        ),
    )
    parser.add_argument(
        "--output-db",
        required=True,
        help="Path to the output training-pool GameReplayDB.",
    )
    parser.add_argument(
        "--holdout-db",
        default=None,
        help="Optional path to write holdout (tournament/eval) games into a separate DB.",
    )
    parser.add_argument(
        "--quarantine-db",
        default=None,
        help="Optional path to copy failing games into a separate DB for debugging.",
    )
    parser.add_argument(
        "--board-type",
        default=None,
        choices=["square8", "square19", "hexagonal", "hex8"],
        help="Optional board_type filter applied before merging.",
    )
    parser.add_argument(
        "--num-players",
        type=int,
        default=None,
        choices=[2, 3, 4],
        help="Optional num_players filter applied before merging.",
    )
    parser.add_argument(
        "--require-completed",
        action="store_true",
        help="Only ingest games with game_status='completed'.",
    )
    parser.add_argument(
        "--holdout-source-substring",
        action="append",
        default=[],
        help=(
            "Treat any game whose games.source contains this substring (case-insensitive) as holdout. "
            "Repeatable. Default includes: "
            + ", ".join(DEFAULT_HOLDOUT_SOURCE_SUBSTRINGS)
        ),
    )
    parser.add_argument(
        "--report-json",
        default=None,
        help="Optional path to write a JSON ingestion report (counts + parity summaries).",
    )
    parser.add_argument(
        "--recheck-existing",
        action="store_true",
        help=(
            "Re-run gates for games already present in the output/holdout/quarantine DBs. "
            "Default behavior skips previously ingested/quarantined games."
        ),
    )
    parser.add_argument(
        "--parallel-workers",
        type=int,
        default=1,
        help=(
            "Number of parallel workers for config/history validation. "
            "Set to 8+ to reduce validation time from ~30min to ~5min. "
            "(default: 1 = sequential)"
        ),
    )
    parser.add_argument(
        "--include-tournament",
        action="store_true",
        help="Unsupported. Canonical training pools must exclude evaluation games.",
    )

    args = parser.parse_args(argv)
    if args.include_tournament:
        parser.error("--include-tournament cannot admit evaluation games to a training pool")
    if args.parallel_workers < 1:
        parser.error("--parallel-workers must be at least 1")

    input_dbs: list[Path] = []
    for raw in args.input_db or []:
        input_dbs.append(_resolve_path(raw))

    for raw in args.scan_dir or []:
        base = _resolve_path(raw)
        if not base.exists() or not base.is_dir():
            raise SystemExit(f"--scan-dir is not a directory: {base}")
        for candidate in sorted(base.rglob("*.db")):
            if candidate.is_dir():
                continue
            candidate = candidate.resolve()
            if _looks_like_game_replay_db(candidate):
                input_dbs.append(candidate)

    if not input_dbs:
        raise SystemExit("No inputs provided. Use --input-db and/or --scan-dir.")

    output_db = _resolve_path(args.output_db)
    holdout_db = _resolve_path(args.holdout_db) if args.holdout_db else None
    quarantine_db = _resolve_path(args.quarantine_db) if args.quarantine_db else None
    report_json = _resolve_path(args.report_json) if args.report_json else None

    for label, target in (
        ("--output-db", output_db),
        ("--holdout-db", holdout_db),
        ("--quarantine-db", quarantine_db),
        ("--report-json", report_json),
    ):
        if target is not None and target.exists() and target.is_dir():
            parser.error(f"{label} must be a file path, not a directory: {target}")

    # De-dupe and avoid ingesting the output/holdout/quarantine DBs as inputs.
    excluded: set[Path] = {output_db.resolve()}
    if holdout_db is not None:
        excluded.add(holdout_db.resolve())
    if quarantine_db is not None:
        excluded.add(quarantine_db.resolve())

    uniq_inputs: list[Path] = []
    seen_paths: set[Path] = set()
    for path in input_dbs:
        resolved = path.resolve()
        if resolved in excluded or resolved in seen_paths:
            continue
        if not resolved.exists():
            raise SystemExit(f"Input DB not found: {resolved}")
        if resolved.is_dir():
            parser.error(f"--input-db must be a file path, not a directory: {resolved}")
        seen_paths.add(resolved)
        uniq_inputs.append(resolved)

    input_dbs = uniq_inputs

    substrings = list(DEFAULT_HOLDOUT_SOURCE_SUBSTRINGS)
    for token in args.holdout_source_substring or []:
        token_norm = (token or "").strip().lower()
        if token_norm:
            substrings.append(token_norm)

    # De-duplicate while preserving order.
    seen: set[str] = set()
    holdout_source_substrings: list[str] = []
    for s in substrings:
        if s in seen:
            continue
        seen.add(s)
        holdout_source_substrings.append(s)

    return build_pool(
        input_dbs=input_dbs,
        output_db=output_db,
        holdout_db=holdout_db,
        quarantine_db=quarantine_db,
        board_type=args.board_type,
        num_players=args.num_players,
        require_completed=bool(args.require_completed),
        holdout_source_substrings=holdout_source_substrings,
        report_json=report_json,
        recheck_existing=bool(args.recheck_existing),
        parallel_workers=int(args.parallel_workers),
    )


if __name__ == "__main__":
    raise SystemExit(main())
