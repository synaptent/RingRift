#!/usr/bin/env python
from __future__ import annotations

"""
End-to-end canonical self-play generator and gate.

This script ties together three pieces for a single board type:

  1. Run a small canonical self-play soak to populate a GameReplayDB.
  2. Run the TS↔Python replay parity harness on that DB.
  3. Run the lightweight canonical history validator over every game.

A database is considered "canonical" for training only if:
  - The parity gate passes (no structural issues, no semantic divergence),
  - The canonical history validator reports zero issues for all games,
  - At least one game was recorded, and
  - The FE/territory fixture tests pass for this board type.

Current implementation:
- Uses scripts/run_canonical_selfplay_parity_gate.py for step (1) + (2).
- Uses a strict trace replay validation (GameEngine.apply_move(trace_mode=True))
    over GameReplayDB moves for step (3).
- Validates the initial-state rules parameters match canonical defaults
    (rings per player, victory thresholds, LPS rounds required) so that
    non-canonical per-game overrides are not accidentally promoted.

Typical usage (from ai-service/):

  PYTHONPATH=. python scripts/generate_canonical_selfplay.py \\
    --board-type square19 \\
    --num-games 50 \\
    --db data/games/canonical_square19.db \\
    --summary db_health.canonical_square19.json

The summary JSON includes:
  - board_type, db_path
  - db_stats (games/moves totals, swap_sides counts)
  - parity_gate (raw summary from run_canonical_selfplay_parity_gate)
  - canonical_history (games_checked, non_canonical_games, sample_issues)
  - fe_territory_fixtures_ok (boolean)
  - canonical_ok (boolean)
"""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing, suppress
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]
# Ensure `app.*` imports resolve when invoked from repo root.
if str(AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_ROOT))

from app.coordination.canonical_replay_check import NO_LIMIT, ReplayRound
from app.coordination.pulled_databases import merge_pulled
from app.db.game_replay import GameReplayDB
from app.db.replay_batch_queries import validate_replay_limit
from app.db.replay_serialization import UnreadableInitialStateError, UnreadableMovesError
from app.game_engine import GameEngine
from app.rules.history_validation import validate_canonical_config_for_game
from app.utils.file_utils import atomic_write
from app.utils.sqlite_utils import open_readonly_sqlite

try:
    from app.utils.resource_guard import can_proceed, wait_for_resources
    HAS_RESOURCE_GUARD = True
except ImportError:  # pragma: no cover - optional guard for minimal envs
    HAS_RESOURCE_GUARD = False

    def can_proceed(*_args, **_kwargs) -> bool:  # type: ignore[override]
        return True

    def wait_for_resources(*_args, **_kwargs) -> bool:  # type: ignore[override]
        return True


def _build_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    # Ensure PYTHONPATH includes ai-service root when invoked from repo root.
    # Prepend absolute AI_SERVICE_ROOT if missing so relative PYTHONPATH values
    # (e.g. "ai-service") don't break when cwd is ai-service/.
    pythonpath = env.get("PYTHONPATH", "")
    parts = [p for p in pythonpath.split(os.pathsep) if p]
    if str(AI_SERVICE_ROOT) not in parts:
        parts.insert(0, str(AI_SERVICE_ROOT))
    env["PYTHONPATH"] = os.pathsep.join(parts)

    # Keep OpenMP usage conservative by default.
    env.setdefault("OMP_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "1"))
    env.setdefault("MKL_NUM_THREADS", os.environ.get("MKL_NUM_THREADS", "1"))
    # Ensure progress output from long-running child scripts is not buffered.
    env.setdefault("PYTHONUNBUFFERED", os.environ.get("PYTHONUNBUFFERED", "1"))
    if extra_env:
        env.update(extra_env)
    return env


SOAK_ENGINE_MODES: tuple[str, ...] = (
    "descent-only",
    "mixed",
    "random-only",
    "heuristic-only",
    "minimax-only",
    "mcts-only",
    "nn-only",
    "best-vs-pool",
    "diverse",
    "diverse-cpu",
    "gpu-minimax-only",
    "maxn-only",
    "brs-only",
    "policy-only",
    "gumbel-mcts-only",
    "neural-demo-only",
)


def _normalize_board_type(board_type: str) -> str:
    """Normalize board-type aliases (e.g. 'hex' -> 'hexagonal')."""
    normalized = board_type.strip().lower()
    return "hexagonal" if normalized == "hex" else normalized


def _validate_engine_mode(engine_mode: str | None) -> str | None:
    """Validate an optional engine mode against run_self_play_soak.py's exact spelling."""
    if engine_mode is None:
        return None
    if not isinstance(engine_mode, str) or engine_mode not in SOAK_ENGINE_MODES:
        allowed = ", ".join(SOAK_ENGINE_MODES)
        raise ValueError(f"Unsupported engine_mode {engine_mode!r}; expected one of: {allowed}")
    return engine_mode


def _canonical_gate_env(board_type: str) -> dict[str, str]:
    env_overrides: dict[str, str] = {}
    if board_type in {"square19", "hex", "hexagonal"}:
        if "RINGRIFT_USE_FAST_TERRITORY" not in os.environ:
            env_overrides["RINGRIFT_USE_FAST_TERRITORY"] = "false"
        if "RINGRIFT_USE_MAKE_UNMAKE" not in os.environ:
            env_overrides["RINGRIFT_USE_MAKE_UNMAKE"] = "true"
    return env_overrides


def _run_cmd(
    cmd: list[str],
    cwd: Path | None = None,
    *,
    env_overrides: dict[str, str] | None = None,
    capture_output: bool = True,
    stream_to_stderr: bool = False,
    timeout_seconds: int | None = None,
) -> subprocess.CompletedProcess:
    env = _build_env(env_overrides)
    stdout = None
    stderr = None
    if stream_to_stderr:
        # Keep stdout clean for the final JSON gate summary while still
        # providing progress output during long runs.
        stdout = sys.stderr
        stderr = sys.stderr
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd or AI_SERVICE_ROOT),
            env=env,
            text=True,
            capture_output=capture_output and not stream_to_stderr,
            stdout=stdout,
            stderr=stderr,
            timeout=timeout_seconds,
        )
        return proc
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(
            cmd,
            returncode=124,
            stdout=exc.stdout or "",
            stderr=exc.stderr or "",
        )


def _run_cmd_tee(
    cmd: list[str],
    cwd: Path | None = None,
    *,
    env_overrides: dict[str, str] | None = None,
    max_output_lines: int = 5000,
) -> subprocess.CompletedProcess:
    """Run a command while streaming output to stderr and capturing it."""
    env = _build_env(env_overrides)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd or AI_SERVICE_ROOT),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert proc.stdout is not None

    lines: list[str] = []
    try:
        for line in proc.stdout:
            print(line, end="", file=sys.stderr, flush=True)
            lines.append(line)
            if len(lines) > max_output_lines:
                lines.pop(0)

        rc = proc.wait()
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            with suppress(OSError, subprocess.TimeoutExpired):
                proc.wait(timeout=5)
        raise
    finally:
        with suppress(OSError):
            proc.stdout.close()
    stdout = "".join(lines)
    return subprocess.CompletedProcess(cmd, rc, stdout=stdout, stderr="")


def _count_games_in_db_ro(db_path: Path) -> int | None:
    """Best-effort count of games without triggering schema migrations.

    Parity-only mode should never silently run large migrations (or block on
    write locks) just to print a helpful progress message. Use a direct
    read-only SQLite connection instead of GameReplayDB.
    """
    try:
        conn = open_readonly_sqlite(db_path, timeout=1.0)
    except (sqlite3.Error, OSError):
        return None

    try:
        row = conn.execute("SELECT COUNT(*) AS n FROM games").fetchone()
        if row is None:
            return 0
        # sqlite3 row may be a tuple; prefer index access.
        return int(row[0])
    except (sqlite3.Error, ValueError, TypeError, IndexError):
        return None
    finally:
        conn.close()


def collect_db_stats(db_path: Path) -> dict[str, Any]:
    """Collect lightweight aggregate stats from a GameReplayDB.

    This intentionally uses direct SQLite queries (not GameReplayDB replay) so
    it stays fast even for large databases.
    """

    def _row_int(row: object | None, default: int = 0) -> int:
        if row is None:
            return default
        try:
            return int(row[0])  # type: ignore[index]
        except (ValueError, TypeError, IndexError, KeyError):
            return default

    if not db_path.exists():
        return {"error": "db_missing", "db_path": str(db_path)}

    try:
        conn = open_readonly_sqlite(db_path, timeout=1.0)
    except Exception as exc:
        return {"error": "failed_to_open_db", "db_path": str(db_path), "message": str(exc)}

    try:
        cur = conn.cursor()
        games_total = _row_int(cur.execute("SELECT COUNT(*) FROM games").fetchone())
        games_completed = _row_int(
            cur.execute("SELECT COUNT(*) FROM games WHERE game_status = 'completed'").fetchone()
        )
        moves_total = _row_int(cur.execute("SELECT COUNT(*) FROM game_moves").fetchone())

        swap_moves = _row_int(
            cur.execute(
                "SELECT COUNT(*) FROM game_moves WHERE move_type = ?",
                ("swap_sides",),
            ).fetchone()
        )
        swap_games = _row_int(
            cur.execute(
                "SELECT COUNT(DISTINCT game_id) FROM game_moves WHERE move_type = ?",
                ("swap_sides",),
            ).fetchone()
        )

        return {
            "games_total": games_total,
            "games_completed": games_completed,
            "moves_total": moves_total,
            "swap_sides": {"moves": swap_moves, "games": swap_games},
        }
    except Exception as exc:
        return {"error": "failed_to_query_db", "db_path": str(db_path), "message": str(exc)}
    finally:
        conn.close()


def _parity_gate_passed(summary: dict[str, Any], *, require_soak: bool = False) -> bool:
    soak_rc = summary.get("soak_returncode", None if require_soak else 0)
    return (
        summary.get("passed_canonical_parity_gate") is True
        and summary.get("returncode") == 0
        and type(soak_rc) is int
        and soak_rc == 0
    )


def run_selfplay_and_parity(
    board_type: str,
    num_games: int,
    db_path: Path,
    num_players: int,
    hosts: str | None = None,
    difficulty_band: str = "light",
    parity_limit_games_per_db: int = 0,
    parity_timeout_seconds: int | None = None,
    include_training_data_jsonl: bool = False,
    distributed_job_timeout_seconds: int = 0,
    distributed_fetch_timeout_seconds: int = 0,
    engine_mode: str | None = None,
) -> dict[str, Any]:
    """
    Delegate to run_canonical_selfplay_parity_gate.py to:
      - run a small canonical self-play soak, and
      - run TS↔Python parity on the resulting DB.
    """
    validate_replay_limit(parity_limit_games_per_db, "parity_limit_games_per_db")
    board_type = _normalize_board_type(board_type)
    engine_mode = _validate_engine_mode(engine_mode)
    summary_path = db_path.with_suffix(db_path.suffix + ".parity_gate.json")
    gate_env = _canonical_gate_env(board_type)

    # If num_games == 0, assume the DB already exists and skip running
    # a new soak. We still run parity on the provided DB path.
    if num_games <= 0:
        if not db_path.exists():
            return {
                "error": "db_missing_for_parity_only_mode",
                "db_path": str(db_path),
                "num_games": num_games,
                "returncode": 1,
            }

        print(
            f"[generate_canonical_selfplay] Skipping soak (num_games={num_games}); running parity on existing DB...",
            file=sys.stderr,
            flush=True,
        )
        num_existing_games = _count_games_in_db_ro(db_path)
        if num_existing_games is not None:
            print(
                f"[generate_canonical_selfplay] Existing DB contains {num_existing_games} game(s): {db_path}",
                file=sys.stderr,
                flush=True,
            )
            if num_existing_games <= 0:
                return {
                    "error": "db_has_no_games_for_parity_only_mode",
                    "db_path": str(db_path),
                    "num_games": num_games,
                    "returncode": 1,
                }
            if num_existing_games > 5000 and parity_limit_games_per_db == 0:
                print(
                    "[generate_canonical_selfplay] WARNING: parity-only mode will check ALL games "
                    "in this DB; consider setting --parity-limit-games-per-db for a quick smoke pass.",
                    file=sys.stderr,
                    flush=True,
                )
        cmd = [
            sys.executable,
            "scripts/check_ts_python_replay_parity.py",
            "--db",
            str(db_path),
            "--mode",
            "canonical",
            "--view",
            "post_move",
            "--progress-every",
            "25",
        ]
        if parity_limit_games_per_db > 0:
            cmd += ["--limit-games-per-db", str(parity_limit_games_per_db)]
    else:
        print(
            f"[generate_canonical_selfplay] Running canonical soak ({num_games} games) + parity gate...",
            file=sys.stderr,
            flush=True,
        )
        cmd = [
            sys.executable,
            "scripts/run_canonical_selfplay_parity_gate.py",
            "--board-type",
            board_type,
            "--num-games",
            str(num_games),
            "--num-players",
            str(num_players),
            "--db",
            str(db_path),
            "--difficulty-band",
            difficulty_band,
        ]
        if engine_mode:
            cmd += ["--engine-mode", engine_mode]
        if include_training_data_jsonl:
            cmd.append("--include-training-data-jsonl")
        if hosts:
            cmd += ["--hosts", hosts]
            if distributed_job_timeout_seconds and distributed_job_timeout_seconds > 0:
                cmd += [
                    "--distributed-job-timeout-seconds",
                    str(int(distributed_job_timeout_seconds)),
                ]
            if distributed_fetch_timeout_seconds and distributed_fetch_timeout_seconds > 0:
                cmd += [
                    "--distributed-fetch-timeout-seconds",
                    str(int(distributed_fetch_timeout_seconds)),
                ]

    # Never read a previous run's report, even if this child times out before
    # writing anything. Keep the final rename on the same filesystem.
    if num_games > 0:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=summary_path.parent, prefix=".parity-") as tmp:
        attempt_path = Path(tmp).resolve() / summary_path.name
        cmd += ["--summary-json" if num_games <= 0 else "--summary", str(attempt_path)]
        proc = _run_cmd(
            cmd,
            cwd=AI_SERVICE_ROOT,
            env_overrides=gate_env if num_games <= 0 else None,
            capture_output=False,
            stream_to_stderr=True,
            timeout_seconds=parity_timeout_seconds,
        )
        try:
            report = json.loads(attempt_path.read_text(encoding="utf-8"))
            if not isinstance(report, dict):
                raise ValueError("Expected a parity summary object")
        except (OSError, ValueError) as exc:
            return {
                "error": (
                    "parity_summary_file_missing"
                    if isinstance(exc, FileNotFoundError)
                    else "failed_to_load_parity_summary_file"
                ),
                "summary_path": str(summary_path),
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "returncode": proc.returncode,
                "passed_canonical_parity_gate": False,
            }

        result = {**report, "returncode": proc.returncode}
        if not _parity_gate_passed(result, require_soak=num_games > 0):
            result["passed_canonical_parity_gate"] = False
            attempt_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        attempt_path.replace(summary_path)
        return result


def merge_distributed_dbs(
    source_dbs: list[Path],
    dest_db: Path,
    reset_db: bool,
) -> dict[str, Any]:
    """Merge per-host distributed self-play DBs into *dest_db*.

    When reset_db is True and dest_db exists, we archive the existing DB
    alongside it before merging, rather than deleting it silently.

    Only games that pass the replay check get in. The return code is 1 if a source has a
    game that isn't in *dest_db* in full, with the reasons under "problems".
    """
    if not source_dbs:
        return {"error": "no_source_dbs", "returncode": 1}

    archived_path: str | None = None
    if reset_db:
        if dest_db.exists():
            archived = archive_db_in_place(dest_db)
            archived_path = str(archived)
        else:
            _refuse_orphaned_db_sidecars(dest_db)

    replay = ReplayRound(dest_db, NO_LIMIT)
    merged = 0
    problems: dict[str, str] = {}
    for source in source_dbs:
        count, problem = merge_pulled(source, dest_db, replay)
        merged += count
        if problem:
            problems[str(source)] = problem
            print(f"[generate_canonical_selfplay] Not everything of {source} was merged: {problem}", file=sys.stderr)

    return {
        "returncode": int(bool(problems)),
        "games_merged": merged,
        "problems": problems,
        "sources": [str(p) for p in source_dbs],
        "dest_db": str(dest_db),
        "archived_previous_db": archived_path,
    }


def run_canonical_history_check(db_path: Path) -> dict[str, Any]:
    """Run strict trace-mode replay validation over all games in the DB.

    This is a stronger gate than checking stored (phase, move_type) pairs,
    because it catches silent phase transitions and missing bookkeeping moves
    by replaying the recorded move list through GameEngine.apply_move with the
    strict per-phase move invariant enabled.
    """
    return _run_canonical_history_check(
        db_path=db_path,
        max_games=None,
        stop_after_first_failure=False,
    )


def _run_canonical_history_check(
    *,
    db_path: Path,
    max_games: int | None,
    stop_after_first_failure: bool,
) -> dict[str, Any]:
    """Inner implementation of canonical history check with optional limits."""
    with closing(GameReplayDB(str(db_path))) as db:
        with db._get_conn() as conn:  # type: ignore[attr-defined]
            rows = conn.execute("SELECT game_id FROM games").fetchall()
            game_ids = [row["game_id"] for row in rows]

        if max_games is not None and max_games >= 0:
            game_ids = game_ids[:max_games]

        issues_by_game: dict[str, list[dict[str, Any]]] = {}

        if game_ids:
            print(
                f"[generate_canonical_selfplay] Canonical history (trace replay) check: {len(game_ids)} game(s)",
                file=sys.stderr,
                flush=True,
            )

        games_checked = 0
        for gid in game_ids:
            # Missing states and unreadable moves also end a diagnostic sample.
            if stop_after_first_failure and issues_by_game:
                break
            if games_checked and games_checked % 25 == 0:
                print(
                    f"[generate_canonical_selfplay] Canonical history progress: {games_checked}/{len(game_ids)}",
                    file=sys.stderr,
                    flush=True,
                )
            games_checked += 1
            try:
                state = db.get_initial_state(gid)
            except UnreadableInitialStateError as exc:
                issues_by_game[gid] = [
                    {
                        "move_number": -1,
                        "phase_before": None,
                        "move_type": None,
                        "player": None,
                        "reason": f"unreadable_initial_state: {exc}",
                    }
                ]
                continue
            if state is None:
                issues_by_game[gid] = [
                    {
                        "move_number": -1,
                        "phase_before": None,
                        "move_type": None,
                        "player": None,
                        "reason": "missing_initial_state",
                    }
                ]
                continue

            try:
                moves = db.get_moves(gid)
            except UnreadableMovesError as exc:
                issues_by_game[gid] = [
                    {
                        "move_number": -1,
                        "phase_before": None,
                        "move_type": None,
                        "player": None,
                        "reason": f"unreadable_moves: {exc}",
                    }
                ]
                continue
            for move_idx, mv in enumerate(moves):
                try:
                    state = GameEngine.apply_move(state, mv, trace_mode=True, recorded_replay=True)
                except Exception as exc:
                    issues_by_game[gid] = [
                        {
                            "move_number": move_idx,
                            "phase_before": getattr(getattr(state, "current_phase", None), "value", None),
                            "move_type": getattr(getattr(mv, "type", None), "value", str(getattr(mv, "type", ""))),
                            "player": getattr(mv, "player", None),
                            "reason": f"{type(exc).__name__}: {exc}",
                        }
                    ]
                    break

    non_canonical_games = len(issues_by_game)

    # For brevity, surface at most a few sample issues.
    sample_issues: dict[str, Any] = {}
    for gid, issues in list(issues_by_game.items())[:5]:
        sample_issues[gid] = issues[:5]

    return {
        "games_checked": games_checked,
        "non_canonical_games": non_canonical_games,
        "sample_issues": sample_issues,
    }


def run_canonical_config_check(db_path: Path) -> dict[str, Any]:
    """Validate initial-state canonical configuration for every game."""
    return _run_canonical_config_check(
        db_path=db_path,
        max_games=None,
        stop_after_first_failure=False,
    )


def _run_canonical_config_check(
    *,
    db_path: Path,
    max_games: int | None,
    stop_after_first_failure: bool,
) -> dict[str, Any]:
    """Inner implementation of canonical config check with optional limits."""
    with closing(GameReplayDB(str(db_path))) as db:
        with db._get_conn() as conn:  # type: ignore[attr-defined]
            rows = conn.execute("SELECT game_id FROM games").fetchall()
            game_ids = [row["game_id"] for row in rows]

        if max_games is not None and max_games >= 0:
            game_ids = game_ids[:max_games]

        issues_by_game: dict[str, list[dict[str, Any]]] = {}

        if game_ids:
            print(
                f"[generate_canonical_selfplay] Canonical config check: {len(game_ids)} game(s)",
                file=sys.stderr,
                flush=True,
            )

        games_checked = 0
        for gid in game_ids:
            if stop_after_first_failure and issues_by_game:
                break
            if games_checked and games_checked % 100 == 0:
                print(
                    f"[generate_canonical_selfplay] Canonical config progress: {games_checked}/{len(game_ids)}",
                    file=sys.stderr,
                    flush=True,
                )

            games_checked += 1
            try:
                report = validate_canonical_config_for_game(db, gid)
            except UnreadableInitialStateError as exc:
                issues_by_game[gid] = [
                    {
                        "reason": f"unreadable_initial_state: {exc}",
                        "observed": None,
                        "expected": "valid initial state",
                    }
                ]
                continue
            if report.is_canonical:
                continue

            issues_by_game[gid] = [
                {
                    "reason": issue.reason,
                    "observed": issue.observed,
                    "expected": issue.expected,
                }
                for issue in report.issues[:25]
            ]

    non_canonical_games = len(issues_by_game)

    sample_issues: dict[str, Any] = {}
    for gid, issues in list(issues_by_game.items())[:5]:
        sample_issues[gid] = issues[:5]

    return {
        "games_checked": games_checked,
        "non_canonical_games": non_canonical_games,
        "sample_issues": sample_issues,
    }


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


def _acquire_exclusive_archive_locks(paths: list[Path]) -> list[int]:
    """Acquire non-blocking exclusive POSIX lockf (plus flock on Linux) on ``paths``."""
    if fcntl is None:
        raise RuntimeError("Cannot verify exclusive database lock: fcntl unavailable")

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
                raise RuntimeError(f"Database file changed while locking: {path}")
        return fds
    except (OSError, RuntimeError) as e:
        for fd in fds:
            with suppress(OSError):
                os.close(fd)
        raise RuntimeError(
            f"Cannot archive database while another program has it open or locked: {e}"
        ) from e


def _refuse_orphaned_db_sidecars(db_path: Path) -> None:
    """Refuse to reset into a missing DB path when orphaned WAL/journal/lock sidecars exist."""
    write_lock_path = db_path.parent / f"{db_path.name}.writing"
    wal_path = db_path.parent / f"{db_path.name}-wal"
    journal_path = db_path.parent / f"{db_path.name}-journal"

    if write_lock_path.exists():
        raise RuntimeError(
            f"Refusing to reset {db_path}: active write lock {write_lock_path} exists"
        )
    if journal_path.exists():
        raise RuntimeError(
            f"Refusing to reset {db_path}: orphaned rollback journal {journal_path} exists"
        )
    if wal_path.exists() and wal_path.stat().st_size > 0:
        raise RuntimeError(
            f"Refusing to reset {db_path}: orphaned non-empty WAL sidecar {wal_path} exists"
        )


def archive_db_in_place(db_path: Path) -> Path:
    """Checkpoint any WAL into *db_path* and archive it to a new unused name.

    Stops with an error and moves nothing if:
    - another program has the database or its sidecars open or locked,
    - a ``.writing`` lock or ``-journal`` file is present,
    - ``PRAGMA wal_checkpoint(TRUNCATE)`` fails, reports ``busy != 0``, or leaves
      uncheckpointed frames or remaining ``-wal``/``-shm`` sidecars behind, or
    - the chosen destination path already exists.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"Database to archive does not exist: {db_path}")
    if not db_path.is_file():
        raise ValueError(f"Path to archive is not a file: {db_path}")

    write_lock_path = db_path.parent / f"{db_path.name}.writing"
    wal_path = db_path.parent / f"{db_path.name}-wal"
    shm_path = db_path.parent / f"{db_path.name}-shm"
    journal_path = db_path.parent / f"{db_path.name}-journal"

    if write_lock_path.exists():
        raise RuntimeError(
            f"Refusing to archive {db_path}: active write lock {write_lock_path} exists"
        )
    if journal_path.exists():
        raise RuntimeError(
            f"Refusing to archive {db_path}: rollback journal {journal_path} exists"
        )

    existing_group = [p for p in (db_path, wal_path, shm_path) if p.exists()]
    is_open, open_reason = _has_open_handles_in_process(existing_group)
    if is_open:
        raise RuntimeError(
            f"Refusing to archive {db_path}: database is open ({open_reason})"
        )

    # Probe cross-process locks before opening SQLite, then release immediately
    # so SQLite itself can checkpoint cleanly.
    probe_fds = _acquire_exclusive_archive_locks(existing_group)
    for fd in probe_fds:
        with suppress(OSError):
            os.close(fd)

    # If a -wal file exists next to a non-WAL database, refuse BEFORE opening
    # read-write (SQLite deletes a stray -wal on read-write open/checkpoint).
    # In the SQLite format 3 header, bytes 18..19 are (2, 2) iff WAL mode is active.
    if wal_path.exists():
        try:
            with open(db_path, "rb") as f:
                header = f.read(20)
        except OSError as e:
            raise RuntimeError(f"Cannot read database header before archiving {db_path}: {e}") from e
        if len(header) < 20 or header[:16] != b"SQLite format 3\x00" or header[18:20] != b"\x02\x02":
            raise RuntimeError(
                f"Refusing to archive {db_path}: stray WAL sidecar {wal_path} exists "
                "next to non-WAL database"
            )

    # Bring all -wal frames into .db and verify the checkpoint answer.
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(db_path), timeout=0.0, isolation_level=None)
        row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if not row or len(row) != 3:
            raise RuntimeError(
                f"WAL checkpoint returned unexpected result {row!r} for {db_path}"
            )
        busy, log_frames, checkpointed = row
        if busy != 0 or checkpointed != log_frames:
            raise RuntimeError(
                f"WAL checkpoint incomplete for {db_path} "
                f"(busy={busy}, log={log_frames}, checkpointed={checkpointed}); "
                "another program may have the database open"
            )
        if wal_path.exists() and wal_path.stat().st_size > 0:
            raise RuntimeError(
                f"WAL file {wal_path} still has uncheckpointed bytes after TRUNCATE checkpoint"
            )
        if wal_path.exists() or shm_path.exists():
            # Switching an idle WAL DB to DELETE mode requires an exclusive SQLite
            # lock (fails if another connection is open) and cleanly removes -wal/-shm.
            mode_row = conn.execute("PRAGMA journal_mode = DELETE").fetchone()
            if not mode_row or str(mode_row[0]).lower() != "delete":
                raise RuntimeError(
                    f"Could not switch {db_path} out of WAL mode before archiving "
                    f"(journal_mode={mode_row!r})"
                )
    except sqlite3.Error as e:
        raise RuntimeError(f"WAL checkpoint failed for {db_path}: {e}") from e
    finally:
        if conn is not None:
            with suppress(sqlite3.Error, OSError):
                conn.close()

    # After a clean TRUNCATE checkpoint and switch to DELETE mode, -wal and
    # -journal must be gone. If either remains, another program still has the
    # DB open or a stray -wal sits next to a non-WAL DB: move nothing.
    if wal_path.exists() or journal_path.exists():
        remaining = [str(p) for p in (wal_path, journal_path) if p.exists()]
        raise RuntimeError(
            f"Refusing to archive {db_path}: sidecar file(s) still present after "
            f"WAL checkpoint ({', '.join(remaining)}); another program may have the database open"
        )
    if write_lock_path.exists():
        raise RuntimeError(
            f"Refusing to archive {db_path}: write lock {write_lock_path} appeared"
        )

    # Hold exclusive lock across the non-overwriting rename (and any leftover
    # -shm index file left after DELETE-mode switch) so nobody opens or writes
    # while we archive.
    lock_targets = [db_path, shm_path] if shm_path.exists() else [db_path]
    is_open_post, open_reason_post = _has_open_handles_in_process(lock_targets)
    if is_open_post:
        raise RuntimeError(
            f"Refusing to archive {db_path}: database became open ({open_reason_post})"
        )
    lock_fds = _acquire_exclusive_archive_locks(lock_targets)
    try:
        if wal_path.exists() or journal_path.exists() or write_lock_path.exists():
            raise RuntimeError(
                f"Refusing to archive {db_path}: writer sidecar appeared while locking"
            )

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        archived = db_path.with_suffix(db_path.suffix + f".archived_{ts}")
        counter = 1
        while archived.exists():
            archived = db_path.with_suffix(db_path.suffix + f".archived_{ts}_{counter}")
            counter += 1

        # Non-overwriting atomic move: os.link refuses if archived was created
        # concurrently, unlike Path.replace() which silently overwrites.
        os.link(str(db_path), str(archived))
        try:
            db_path.unlink()
        except OSError:
            with suppress(OSError):
                archived.unlink(missing_ok=True)
            raise
        if shm_path.exists():
            shm_path.unlink(missing_ok=True)
        return archived
    finally:
        for fd in lock_fds:
            with suppress(OSError):
                os.close(fd)


def run_fe_territory_fixtures(board_type: str) -> bool:
    """
    Run a small pytest subset that validates FE/territory fixtures for the
    given board_type. Returns True if tests pass, False otherwise.

    For board types without dedicated FE/territory fixtures, this is a no-op
    gate that returns True.
    """
    if board_type == "square8":
        test_args = ["tests/test_territory_fe_edge_fixture.py", "-q"]
    elif board_type in {"hex", "hexagonal"}:
        test_args = ["tests/test_hex_territory_fe_fixtures.py", "-q"]
    else:
        # No additional FE/territory fixtures defined yet for this board type.
        msg = (
            "[generate_canonical_selfplay] No FE/territory fixture tests "
            "defined for "
            f"board_type={board_type!r}; "
            "treating as fe_territory_fixtures_ok=True."
        )
        print(msg, file=sys.stderr, flush=True)
        return True

    cmd = [sys.executable, "-m", "pytest", *test_args]
    print(
        f"[generate_canonical_selfplay] Running FE/territory fixtures: {board_type}",
        file=sys.stderr,
        flush=True,
    )
    env_overrides = _canonical_gate_env(board_type)
    proc = _run_cmd_tee(cmd, cwd=AI_SERVICE_ROOT, env_overrides=env_overrides)

    if proc.returncode != 0:
        joined_cmd = " ".join(cmd)
        print(
            "[generate_canonical_selfplay] FE/territory fixture tests FAILED "
            f"for board_type={board_type!r} using command: {joined_cmd}",
            file=sys.stderr,
            flush=True,
        )

        output = (proc.stdout or "") + (proc.stderr or "")
        lines = output.strip().splitlines()
        if lines:
            preview = "\n".join(lines[:20])
            print(
                "[generate_canonical_selfplay] Pytest output (truncated):\n"
                f"{preview}",
                file=sys.stderr,
                flush=True,
            )

        return False

    return True


def run_anm_invariants(board_type: str) -> dict[str, Any]:
    """
    Run the ANM parity + invariant tests for the given board_type.

    This wires the existing ANM-focused pytest suites into the canonical
    self-play gate:

      - tests/parity/test_anm_global_actions_parity.py
      - tests/invariants/test_anm_and_termination_invariants.py

    The implementation is intentionally small and conservative: it reports a
    boolean pass/fail flag and, when possible, a best-effort estimate of the
    total test count and failures by parsing pytest's summary line.
    """
    test_args = [
        "tests/parity/test_anm_global_actions_parity.py",
        "tests/invariants/test_anm_and_termination_invariants.py",
        "-q",
    ]
    cmd = [sys.executable, "-m", "pytest", *test_args]
    print(
        f"[generate_canonical_selfplay] Running ANM invariants: {board_type}",
        file=sys.stderr,
        flush=True,
    )
    env_overrides = _canonical_gate_env(board_type)
    proc = _run_cmd_tee(cmd, cwd=AI_SERVICE_ROOT, env_overrides=env_overrides)

    output = (proc.stdout or "") + (proc.stderr or "")
    num_tests: int | None = None
    num_failed: int | None = None

    # Best-effort parse of pytest's final summary line, e.g.:
    #   "6 passed in 0.03s"
    #   "5 passed, 1 failed in 0.10s"
    for line in output.splitlines():
        text = line.strip()
        if not text:
            continue
        if "passed" in text and " in " in text:
            tokens = text.replace(",", " ").split()
            passed_count: int | None = None
            failed_count: int | None = None
            for idx, token in enumerate(tokens):
                if token == "passed":
                    try:
                        passed_count = int(tokens[idx - 1])
                    except (ValueError, IndexError):
                        passed_count = None
                elif token == "failed":
                    try:
                        failed_count = int(tokens[idx - 1])
                    except (ValueError, IndexError):
                        failed_count = None
            if passed_count is not None:
                if failed_count is None:
                    failed_count = 0
                num_tests = passed_count + failed_count
                num_failed = failed_count
            break

    passed_flag = proc.returncode == 0

    result: dict[str, Any] = {
        "board_type": board_type,
        "passed": bool(passed_flag),
        "returncode": int(proc.returncode),
    }
    if num_tests is not None:
        result["num_tests"] = int(num_tests)
    if num_failed is not None:
        result["num_failed"] = int(num_failed)

    # On failure, include a small, truncated preview of pytest output to make
    # debugging easier without bloating the canonical gate summary.
    if not passed_flag and output:
        lines = output.strip().splitlines()
        if lines:
            preview = "\n".join(lines[:20])
            result["output_preview"] = preview

    return result


def main(argv: list[str] | None = None) -> int:
    # Parity-only callers import this module without starting a self-play
    # worker. Load CLI dependencies here so they do not initialize training.
    selfplay_cli = None
    if os.getenv("RINGRIFT_SKIP_SELFPLAY_CONFIG", "").strip().lower() not in ("1", "true", "yes", "on"):
        try:
            from app.training import selfplay_config as selfplay_cli
        except ImportError:  # Optional in minimal parity environments.
            pass
    if selfplay_cli is not None:
        parser = selfplay_cli.create_argument_parser(
            description=(
                "Generate a canonical self-play GameReplayDB for a board type and "
                "gate it on TS↔Python parity plus canonical history constraints."
            ),
            include_gpu=False,
            include_ramdrive=False,
        )
        # Keep run_self_play_soak.py's exact engine-mode choices and preserve the
        # parity-gate default when --engine-mode is not explicitly passed.
        for action in parser._actions:
            if action.dest == "engine_mode":
                action.choices = list(SOAK_ENGINE_MODES)
                action.default = None
                action.help = (
                    "Optional selfplay engine mode supported by run_self_play_soak.py "
                    "(defaults to parity gate default: mixed)."
                )
    else:
        parser = argparse.ArgumentParser(
            description=(
                "Generate a canonical self-play GameReplayDB for a board type and "
                "gate it on TS↔Python parity plus canonical history constraints."
            )
        )
        parser.add_argument(
            "--board",
            "--board-type",
            type=str,
            default=None,
            choices=["square8", "square19", "hex8", "hex", "hexagonal"],
            help="Board type (required).",
        )
        parser.add_argument(
            "--num-players",
            type=int,
            default=2,
            choices=[2, 3, 4],
            help="Number of players (default: 2).",
        )
        parser.add_argument(
            "--num-games",
            type=int,
            default=100,
            help="Number of games to generate (default: 100).",
        )
        parser.add_argument(
            "--difficulty-band",
            type=str,
            choices=["canonical", "light", "full"],
            default="light",
            help="Difficulty band for self-play (default: light).",
        )
        parser.add_argument(
            "--engine-mode",
            type=str,
            choices=list(SOAK_ENGINE_MODES),
            default=None,
            help=(
                "Optional selfplay engine mode supported by run_self_play_soak.py "
                "(defaults to parity gate default: mixed)."
            ),
        )
        parser.add_argument(
            "--hosts",
            type=str,
            default=None,
            help="Optional comma-separated list of SSH hosts for distributed self-play.",
        )

    # Add canonical selfplay-specific arguments
    # Note: --board is provided by base parser, but we need it to be required
    # We'll handle this in validation below
    parser.add_argument(
        "--parity-limit-games-per-db",
        type=int,
        default=0,
        help="Optional cap on number of games to check in parity-only mode. Default: 0 (check all).",
    )
    parser.add_argument(
        "--parity-timeout-seconds",
        type=int,
        default=0,
        help="Optional timeout (seconds) for parity/soak subprocess. Default: 0 (no timeout).",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Path to the GameReplayDB SQLite file. Defaults to data/games/canonical_<board>.db.",
    )
    parser.add_argument(
        "--summary",
        type=str,
        default=None,
        help="Optional path to write the combined canonical summary JSON.",
    )
    parser.add_argument(
        "--analysis-dir",
        type=str,
        default=None,
        help="Optional directory to write analysis artifacts.",
    )
    parser.add_argument(
        "--skip-analyses",
        action="store_true",
        help="Skip running post-soak analysis scripts on the JSONL logs.",
    )
    parser.add_argument(
        "--distributed-job-timeout-seconds",
        type=int,
        default=0,
        help="Per-job timeout for distributed selfplay. Use 0 for script default.",
    )
    parser.add_argument(
        "--distributed-fetch-timeout-seconds",
        type=int,
        default=0,
        help="scp fetch timeout for distributed selfplay. Use 0 for script default.",
    )
    parser.add_argument(
        "--reset-db",
        action="store_true",
        help="Archive existing destination DB before generating new games.",
    )
    parser.add_argument(
        "--min-recorded-games",
        type=int,
        default=0,
        help=(
            "Optional minimum total games required in the destination DB. "
            "When set (>0), the script will rerun soaks until the DB reaches "
            "this count or --max-soak-attempts is exhausted."
        ),
    )
    parser.add_argument(
        "--max-soak-attempts",
        type=int,
        default=1,
        help="Maximum soak attempts when --min-recorded-games is set (default: 1).",
    )

    parsed = parser.parse_args(argv)
    try:
        validate_replay_limit(parsed.parity_limit_games_per_db, "--parity-limit-games-per-db")
    except ValueError as exc:
        parser.error(str(exc))

    # Validate required --board argument
    if not parsed.board:
        parser.error("--board is required (e.g., --board square8)")

    extra_options = {
        "db": parsed.db,
        "summary": parsed.summary,
        "analysis_dir": parsed.analysis_dir,
        "skip_analyses": parsed.skip_analyses,
        "parity_limit_games_per_db": parsed.parity_limit_games_per_db,
        "parity_timeout_seconds": parsed.parity_timeout_seconds,
        "distributed_job_timeout_seconds": parsed.distributed_job_timeout_seconds,
        "distributed_fetch_timeout_seconds": parsed.distributed_fetch_timeout_seconds,
        "reset_db": parsed.reset_db,
        "min_recorded_games": parsed.min_recorded_games,
        "max_soak_attempts": parsed.max_soak_attempts,
    }
    normalized_board = _normalize_board_type(parsed.board)
    try:
        effective_engine_mode = _validate_engine_mode(getattr(parsed, "engine_mode", None))
    except ValueError as exc:
        parser.error(str(exc))
    if selfplay_cli is not None:
        # Keep run_self_play_soak.py's exact spelling out of SelfplayConfig,
        # which renames aliases (e.g. mcts-only -> mcts) and lacks soak-only modes.
        selfplay_config = selfplay_cli.SelfplayConfig(
            board_type=normalized_board,
            num_players=parsed.num_players,
            num_games=parsed.num_games,
            difficulty_band=parsed.difficulty_band,
            hosts=parsed.hosts,
            source="generate_canonical_selfplay.py",
            extra_options=extra_options,
        )
    else:
        selfplay_config = SimpleNamespace(
            board_type=normalized_board,
            num_players=parsed.num_players,
            num_games=parsed.num_games,
            difficulty_band=parsed.difficulty_band,
            hosts=parsed.hosts,
            extra_options=extra_options,
        )

    # Create backward-compatible args object (uses board_type for legacy code)
    args = type("Args", (), {
        "board_type": _normalize_board_type(selfplay_config.board_type),  # Map from --board to board_type
        "num_games": selfplay_config.num_games,
        "num_players": selfplay_config.num_players,
        "difficulty_band": selfplay_config.difficulty_band,
        "engine_mode": effective_engine_mode,
        "hosts": selfplay_config.hosts,
        "db": selfplay_config.extra_options["db"],
        "summary": selfplay_config.extra_options["summary"],
        "analysis_dir": selfplay_config.extra_options["analysis_dir"],
        "skip_analyses": selfplay_config.extra_options["skip_analyses"],
        "parity_limit_games_per_db": selfplay_config.extra_options["parity_limit_games_per_db"],
        "parity_timeout_seconds": selfplay_config.extra_options["parity_timeout_seconds"],
        "distributed_job_timeout_seconds": selfplay_config.extra_options["distributed_job_timeout_seconds"],
        "distributed_fetch_timeout_seconds": selfplay_config.extra_options["distributed_fetch_timeout_seconds"],
        "reset_db": selfplay_config.extra_options["reset_db"],
        "min_recorded_games": selfplay_config.extra_options["min_recorded_games"],
        "max_soak_attempts": selfplay_config.extra_options["max_soak_attempts"],
    })()

    board_type: str = args.board_type
    num_games: int = args.num_games
    num_players: int = args.num_players
    hosts: str | None = args.hosts
    difficulty_band: str = args.difficulty_band
    parity_limit_games_per_db: int = args.parity_limit_games_per_db
    skip_resource_guard = os.environ.get("RINGRIFT_SKIP_RESOURCE_GUARD", "").lower() in (
        "1",
        "true",
        "yes",
    )
    min_recorded_games: int = int(args.min_recorded_games or 0)
    max_soak_attempts: int = max(1, int(args.max_soak_attempts or 1))
    parity_timeout_seconds: int | None = (
        int(args.parity_timeout_seconds)
        if int(args.parity_timeout_seconds) > 0
        else None
    )
    distributed_job_timeout_seconds: int = int(args.distributed_job_timeout_seconds or 0)
    distributed_fetch_timeout_seconds: int = int(args.distributed_fetch_timeout_seconds or 0)
    run_analyses = bool(not args.skip_analyses)
    engine_mode: str | None = getattr(args, "engine_mode", None)

    if args.db:
        db_path = Path(args.db).resolve()
    else:
        db_name = f"canonical_{board_type}_{num_players}p.db"
        db_path = (AI_SERVICE_ROOT / "data" / "games" / db_name).resolve()

    db_path.parent.mkdir(parents=True, exist_ok=True)

    archived_dest_db: str | None = None
    if bool(args.reset_db) and num_games > 0 and not hosts:
        if db_path.exists():
            archived = archive_db_in_place(db_path)
            archived_dest_db = str(archived)
        else:
            _refuse_orphaned_db_sidecars(db_path)

    soak_attempts_used = 0
    parity_summary: dict[str, Any] | None = None

    try:
        attempt_limit = max_soak_attempts if min_recorded_games > 0 and num_games > 0 else 1
        while soak_attempts_used < attempt_limit:
            if HAS_RESOURCE_GUARD and not skip_resource_guard and not can_proceed(disk_required_gb=2.0, mem_required_gb=2.0):
                print(
                    "[generate_canonical_selfplay] Waiting for resources to free up "
                    "(disk/memory thresholds exceeded).",
                    file=sys.stderr,
                    flush=True,
                )
                if not wait_for_resources(timeout=300.0, disk_required_gb=2.0, mem_required_gb=2.0):
                    raise RuntimeError(
                        "Resource guard timeout: disk/memory limits exceeded. "
                        "Set RINGRIFT_SKIP_RESOURCE_GUARD=1 to override."
                    )

            games_before = _count_games_in_db_ro(db_path) or 0
            if min_recorded_games > 0 and games_before >= min_recorded_games:
                if parity_summary is None:
                    parity_summary = run_selfplay_and_parity(
                        board_type,
                        0,
                        db_path,
                        num_players,
                        hosts,
                        difficulty_band=difficulty_band,
                        parity_limit_games_per_db=parity_limit_games_per_db,
                        parity_timeout_seconds=parity_timeout_seconds,
                        include_training_data_jsonl=False,
                        distributed_job_timeout_seconds=distributed_job_timeout_seconds,
                        distributed_fetch_timeout_seconds=distributed_fetch_timeout_seconds,
                        engine_mode=engine_mode,
                    )
                break

            games_to_play = num_games
            if min_recorded_games > 0:
                remaining = max(0, min_recorded_games - games_before)
                games_to_play = min(num_games, remaining)
                if games_to_play <= 0:
                    if parity_summary is None:
                        parity_summary = run_selfplay_and_parity(
                            board_type,
                            0,
                            db_path,
                            num_players,
                            hosts,
                            difficulty_band=difficulty_band,
                            parity_limit_games_per_db=parity_limit_games_per_db,
                            parity_timeout_seconds=parity_timeout_seconds,
                            include_training_data_jsonl=False,
                            distributed_job_timeout_seconds=distributed_job_timeout_seconds,
                            distributed_fetch_timeout_seconds=distributed_fetch_timeout_seconds,
                            engine_mode=engine_mode,
                        )
                    break

                print(
                    f"[generate_canonical_selfplay] Soak attempt {soak_attempts_used + 1}/{attempt_limit} "
                    f"(games before={games_before}, target={min_recorded_games}, batch={games_to_play})",
                    file=sys.stderr,
                    flush=True,
                )

            parity_summary = run_selfplay_and_parity(
                board_type,
                games_to_play,
                db_path,
                num_players,
                hosts,
                difficulty_band=difficulty_band,
                parity_limit_games_per_db=parity_limit_games_per_db,
                parity_timeout_seconds=parity_timeout_seconds,
                include_training_data_jsonl=run_analyses and games_to_play > 0,
                distributed_job_timeout_seconds=distributed_job_timeout_seconds,
                distributed_fetch_timeout_seconds=distributed_fetch_timeout_seconds,
                engine_mode=engine_mode,
            )
            if games_to_play > 0:
                soak_attempts_used += 1

            if parity_summary is None:
                break

            if not _parity_gate_passed(parity_summary):
                break

            if min_recorded_games <= 0:
                break

            games_after = _count_games_in_db_ro(db_path) or 0
            if games_after >= min_recorded_games:
                break
    except Exception as e:  # pragma: no cover - debug hook
        payload = {
            "board_type": board_type,
            "num_players": num_players,
            "db_path": str(db_path),
            "num_games_requested": num_games,
            "error": str(e),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        raise

    if parity_summary is None:
        raise RuntimeError("No parity summary produced; soak did not run or failed to emit summary.")

    # Determine if the parity gate itself passed.
    passed_gate = _parity_gate_passed(parity_summary)

    merge_result: dict[str, Any] | None = None
    if hosts:
        checked_paths = [
            Path(p)
            for p in (parity_summary.get("db_paths_checked") or [])
            if isinstance(p, str) and p
        ]
        source_dbs = [p for p in checked_paths if p.exists() and p != db_path]
        merge_result = merge_distributed_dbs(
            source_dbs=source_dbs,
            dest_db=db_path,
            reset_db=bool(args.reset_db),
        )

    merge_ok = True
    if hosts:
        merge_ok = (
            merge_result is not None
            and int(merge_result.get("returncode", 1)) == 0
            and db_path.exists()
        )

    base_ok = passed_gate and db_path.exists() and merge_ok

    canonical_history: dict[str, Any] = {}
    canonical_config: dict[str, Any] = {}
    games_checked = 0
    non_canonical = 0
    config_non_canonical = 0

    # Postchecks (config + canonical history) are still useful when parity
    # fails: they often point directly at the first invalid move/phase pair or
    # a mis-set non-canonical rules override. To keep failure cases debuggable
    # without making worst-case runs prohibitively slow, we run a small sample
    # and stop on the first failure when base_ok is false.
    if db_path.exists():
        postcheck_max_games = None
        stop_after_first_failure = False
        if not base_ok:
            num_games_in_db = _count_games_in_db_ro(db_path)
            if isinstance(num_games_in_db, int) and num_games_in_db > 0:
                postcheck_max_games = min(5, num_games_in_db)
            else:
                postcheck_max_games = 5
            stop_after_first_failure = True

        canonical_config = _run_canonical_config_check(
            db_path=db_path,
            max_games=postcheck_max_games,
            stop_after_first_failure=stop_after_first_failure,
        )
        config_non_canonical = int(canonical_config.get("non_canonical_games", 0) or 0)

        canonical_history = _run_canonical_history_check(
            db_path=db_path,
            max_games=postcheck_max_games,
            stop_after_first_failure=stop_after_first_failure,
        )
        games_checked = int(canonical_history.get("games_checked", 0) or 0)
        non_canonical = int(canonical_history.get("non_canonical_games", 0) or 0)

    fe_territory_fixtures_ok = run_fe_territory_fixtures(board_type)
    anm_invariants = run_anm_invariants(board_type)
    anm_ok = bool(anm_invariants.get("passed"))

    db_stats = collect_db_stats(db_path)
    games_total = int(db_stats.get("games_total", 0) or 0)
    meets_min_recorded_games = (
        min_recorded_games <= 0 or games_total >= min_recorded_games
    )
    from app.training.canonical_sources import stable_database_digest
    db_digest = stable_database_digest(db_path) if base_ok else None
    replay_summary = parity_summary.get("parity_summary", parity_summary)
    canonical_ok = (
        base_ok
        and bool(db_digest)
        and games_total == games_checked == canonical_config.get("games_checked")
        and games_total == replay_summary.get("total_games_checked")
        and games_total == db_stats.get("games_completed")
        and config_non_canonical == 0
        and games_checked > 0
        and non_canonical == 0
        and fe_territory_fixtures_ok
        and anm_ok
        and meets_min_recorded_games
    )

    summary: dict[str, Any] = {
        "board_type": board_type,
        "num_players": num_players,
        "db_path": str(db_path),
        "num_games_requested": num_games,
        "min_recorded_games": min_recorded_games,
        "max_soak_attempts": max_soak_attempts,
        "soak_attempts_used": soak_attempts_used,
        "db_stats": db_stats,
        "parity_gate": parity_summary,
        "archived_dest_db": archived_dest_db,
        "merge_result": merge_result,
        "canonical_config": canonical_config,
        "canonical_history": canonical_history,
        "meets_min_recorded_games": bool(meets_min_recorded_games),
        "fe_territory_fixtures_ok": bool(fe_territory_fixtures_ok),
        "anm_invariants": anm_invariants,
        "anm_ok": bool(anm_ok),
        "db_sha256": db_digest,
        "canonical_ok": bool(canonical_ok),
    }

    # Optional post-soak analysis (requires JSONL logs with move history).
    analysis_payload: dict[str, Any] | None = None
    if run_analyses and num_games > 0:
        jsonl_path_str = parity_summary.get("soak_log_jsonl_path")
        jsonl_path = (
            Path(jsonl_path_str).resolve()
            if isinstance(jsonl_path_str, str) and jsonl_path_str
            else None
        )
        if jsonl_path is not None and jsonl_path.exists():
            if args.analysis_dir:
                analysis_dir = Path(args.analysis_dir).resolve()
            elif args.summary:
                s = Path(args.summary).resolve()
                analysis_dir = s.parent / f"{s.stem}.analysis"
            else:
                ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                analysis_dir = (
                    AI_SERVICE_ROOT
                    / "logs"
                    / "selfplay"
                    / "analysis"
                    / f"{board_type}_{num_players}p_{ts}"
                )
            analysis_dir.mkdir(parents=True, exist_ok=True)

            analysis_payload = {
                "analysis_dir": str(analysis_dir),
                "log_jsonl": str(jsonl_path),
                "artifacts": {},
            }

            # 1) Overall game statistics (victory types, win rates, lengths).
            stats_base = analysis_dir / "game_statistics"
            cmd = [
                sys.executable,
                "scripts/analyze_game_statistics.py",
                "--jsonl",
                str(jsonl_path),
                "--format",
                "both",
                "--output",
                str(stats_base),
                "--quiet",
            ]
            proc = _run_cmd(cmd, cwd=AI_SERVICE_ROOT)
            analysis_payload["artifacts"]["game_statistics"] = {
                "returncode": int(proc.returncode),
                "markdown": str(stats_base.with_suffix(".md")),
                "json": str(stats_base.with_suffix(".json")),
            }

            # 2) Recovery eligibility replay analysis (CPU oracle).
            recovery_out = analysis_dir / "recovery_across_games.json"
            cmd = [
                sys.executable,
                "scripts/analyze_recovery_across_games.py",
                "--input-dir",
                str(jsonl_path.parent),
                "--pattern",
                str(jsonl_path.name),
                "--output",
                str(recovery_out),
            ]
            proc = _run_cmd(cmd, cwd=AI_SERVICE_ROOT)
            analysis_payload["artifacts"]["recovery_across_games"] = {
                "returncode": int(proc.returncode),
                "json": str(recovery_out),
            }

            # 3) Recovery opportunity windows (lightweight replay).
            recovery_opp_out = analysis_dir / "recovery_opportunities.txt"
            cmd = [
                sys.executable,
                "scripts/analyze_recovery_opportunities.py",
                "--dir",
                str(jsonl_path.parent),
            ]
            proc = _run_cmd(cmd, cwd=AI_SERVICE_ROOT)
            output = (proc.stdout or "") + (proc.stderr or "")
            recovery_opp_out.write_text(output, encoding="utf-8")
            analysis_payload["artifacts"]["recovery_opportunities"] = {
                "returncode": int(proc.returncode),
                "text": str(recovery_opp_out),
            }
        else:
            analysis_payload = {
                "skipped": True,
                "reason": "soak_log_jsonl_path_missing_or_not_found",
            }

    if analysis_payload is not None:
        summary["analysis"] = analysis_payload

    if args.summary:
        summary_path = Path(args.summary).resolve()
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_write(summary_path) as f:
            json.dump(summary, f, indent=2, sort_keys=True)
        print(
            f"[generate_canonical_selfplay] Wrote summary: {summary_path}",
            file=sys.stderr,
            flush=True,
        )

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if canonical_ok else 1


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(main())
