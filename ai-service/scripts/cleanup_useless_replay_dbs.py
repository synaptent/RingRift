"""Report GameReplayDB files with no structurally 'good' games; delete empty ones.

We treat a game as "useful for debugging" when:
  - initial_state has empty move_history and an empty board (no stacks/markers/
    collapsedSpaces), and
  - the first move can be read if the game claims to have moves.

Any game whose initial_state already contains history or board content, or
whose first claimed move cannot be read, has a structural anomaly for
parity/replay debugging.

This script scans the same locations as the parity checker:
  - data/games
  - ai-service/data/games
  - ai-service/logs/cmaes

Use only on closed archives with no concurrent writers. Inspection does not
initialize or migrate files. The final identity check narrows the interval
for a path to change before removal, but cannot make the two operations atomic.
Linked paths and files with SQLite sidecars are never cleanup targets.
Incomplete scans, unreadable records and unknown databases are retained.
A verified replay DB is reported as useless for replay/parity debugging:
  - If it contains zero games, or
  - If every game is confirmed mid-snapshot, or claims moves with no play
    recorded at all.
Only a DB with zero games is ever deleted, and only with --delete. A DB that
holds games is always kept: its results or positions may be the only copy.
Write-protected, locked and damaged files are kept too. The integrity check
reads the whole file, so large databases take a while.

Usage (from ai-service/):

  PYTHONPATH=. python scripts/cleanup_useless_replay_dbs.py        # dry-run
  PYTHONPATH=. python scripts/cleanup_useless_replay_dbs.py --delete
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import stat
from collections import Counter
from contextlib import closing
from pathlib import Path

from app.db.game_replay import GameReplayDB
from app.db.replay_validation import closed_snapshot_path
from scripts.lib.paths import REPO_ROOT


def find_dbs() -> list[Path]:
    root = REPO_ROOT.resolve()
    search_paths = [
        root / "data" / "games",
        root / "ai-service" / "logs" / "cmaes",
        root / "ai-service" / "data" / "games",
    ]

    results: list[Path] = []
    visited = set()

    def walk(dir_path: Path, depth: int) -> None:
        if depth <= 0:
            return
        try:
            if dir_path.is_symlink() or dir_path.resolve() != dir_path:
                print(f"[cleanup-useless-replay-dbs] Skipping linked directory {dir_path}")
                return
            if dir_path in visited or not dir_path.exists():
                return
            visited.add(dir_path)
            entries = list(dir_path.iterdir())
        except (OSError, RuntimeError) as exc:
            print(f"[cleanup-useless-replay-dbs] Skipping {dir_path}: {exc}")
            return
        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_dir():
                walk(entry, depth - 1)
            elif entry.is_file() and (entry.name == "games.db" or entry.name.endswith(".db")):
                results.append(entry)

    for base in search_paths:
        walk(base, 7)

    return results


def classify_game_structure(db: GameReplayDB, game_id: str) -> tuple[str, str]:
    """Classify a game's recording structure; mirrors parity checker logic."""
    initial = db.get_initial_state(game_id)
    if initial is None:
        return "invalid", "no initial_state record"

    move_hist_len = len(initial.move_history or [])
    board = initial.board
    stacks = getattr(board, "stacks", {}) or {}
    markers = getattr(board, "markers", {}) or {}
    collapsed = getattr(board, "collapsed_spaces", {}) or {}

    stack_count = len(stacks)
    marker_count = len(markers)
    collapsed_count = len(collapsed)

    if move_hist_len > 0 or stack_count > 0 or marker_count > 0 or collapsed_count > 0:
        reason = (
            "initial_state contains history/board: "
            f"move_history={move_hist_len}, stacks={stack_count}, "
            f"markers={marker_count}, collapsed={collapsed_count}"
        )
        return "mid_snapshot", reason

    # NOTE: get_state_at_move(0) returns state AFTER move 0 is applied, not the
    # initial state. Comparing initial vs post-move-0 will always show differences
    # (phase/player/status change after the first move). This is expected and not
    # a sign of corruption.
    #
    # A better consistency check: verify we can replay from initial and the game
    # has at least one recorded move if it claims to have moves.
    total_moves = db.get_game_metadata(game_id)
    if total_moves is None:
        return "invalid", "no game metadata found"

    move_count = total_moves.get("total_moves", 0)
    if move_count > 0:
        # Verify we can fetch at least the first move
        moves = db.get_moves(game_id, start=0, end=1)
        if not moves:
            return "internal_inconsistent", f"game claims {move_count} moves but get_moves(0,1) is empty"

    return "good", ""


def _archive_identity(path: Path) -> tuple[int, ...]:
    """Require an unaliased closed file, including at the final decision."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or path.resolve(strict=True) != path:
        raise ValueError("not a standalone replay file")
    for suffix in ("-wal", "-shm", "-journal"):
        # Even an empty file or dangling link means this path is not standalone.
        try:
            path.with_name(path.name + suffix).lstat()
        except FileNotFoundError:
            continue
        raise ValueError(f"possible pending writes ({suffix} present)")
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _require_unlocked(path: Path) -> None:
    """Fail if another process holds a lock, which the inspection does not see."""
    with path.open("rb") as f:
        if f.read(19)[18:] == b"\x02":
            return  # In WAL mode an open database has a -shm file, which is refused anyway.
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, isolation_level=None, timeout=1)) as conn:
        conn.execute("BEGIN EXCLUSIVE")


def _replay_inventory(path: Path) -> tuple[int, str | None]:
    """Check the unfiltered population before trusting a sample or an empty result."""
    snapshot = closed_snapshot_path(path)
    with closing(sqlite3.connect(snapshot.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "games" not in tables:
            return 0, "no replay games table"
        total = conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
        if not {"game_moves", "game_initial_state"} <= tables:
            return total, "incomplete replay schema"
        check = conn.execute("PRAGMA integrity_check(1)").fetchone()[0]
        if check != "ok":
            return total, f"damaged database ({check})"
        if total == 0:
            # A previous writable open could have added empty replay tables to
            # an unrelated database. Also preserve any orphaned replay rows.
            for table in tables - {"games", "schema_metadata"}:
                if table.startswith("sqlite_"):
                    continue
                quoted = table.replace('"', '""')
                if conn.execute(f'SELECT 1 FROM "{quoted}" LIMIT 1').fetchone():
                    return total, "empty games table but other data remains"
        return total, None


def _has_recorded_play(db: GameReplayDB, game_id: str) -> bool:
    """A missing first move does not prove that the rest of the game is gone."""
    with db._get_conn() as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        return any(
            conn.execute(f"SELECT 1 FROM {table} WHERE game_id = ? LIMIT 1", (game_id,)).fetchone()
            for table in (
                "game_moves",
                "game_history_entries",
                "game_choices",
                "game_state_snapshots",
                "game_nnue_features",
            )
            if table in tables
        )


def _inspect_db(path: Path, limit: int, row: dict[str, object]) -> str | None:
    """Return a retention reason for inconclusive inputs. Only complete negatives qualify."""
    try:
        total, reason = _replay_inventory(path)
        row["total_games"] = total
        if reason:
            return reason
        if not total:
            row["marked_useless"] = True
            return None
        db = GameReplayDB(str(path), read_only_snapshot=True)
    except (OSError, sqlite3.Error, ValueError) as exc:
        return f"inspection failed ({exc})"

    with db:
        # Training eligibility has no bearing on an archive's value for replay.
        # Keep the existing memory bound and detect truncation using the raw count.
        if total > 1_000_000:
            return "archive exceeds the inspection limit of 1000000 games"
        games = db.query_games(
            limit=total + 1,
            exclude_training_excluded=False,
            exclude_non_canonical=False,
        )
        if len(games) != total:
            return f"incomplete query ({len(games)} returned, {total} stored)"

        counts: Counter[str] = Counter()
        row.update(
            board_type_counts=Counter(str(game.get("board_type") or "") for game in games),
            num_players_counts=Counter(int(game.get("num_players") or 0) for game in games),
            source_counts=Counter(str(game.get("source") or "") for game in games),
            termination_reason_counts=Counter(str(game.get("termination_reason") or "") for game in games),
            structure_counts=counts,
        )
        for index, game in enumerate(games):
            if limit and index >= limit:
                return f"incomplete scan ({index} inspected, {total} stored)"
            game_id = game["game_id"]
            row["games_inspected"] = index + 1
            try:
                structure, _ = classify_game_structure(db, game_id)
                partial = structure == "internal_inconsistent" and _has_recorded_play(db, game_id)
            except Exception as exc:  # noqa: BLE001 - never discard data on a classifier failure
                return f"classification error for {game_id} ({exc})"
            counts[structure] += 1
            if structure == "good":
                return None
            if partial:
                return f"part of {game_id} is still recorded"
            if structure not in {"mid_snapshot", "internal_inconsistent"}:
                # Legacy archives can lack initial states. The read-only reader
                # deliberately does not generate replacements during inspection.
                return f"unverified replay information for {game_id}"

    row["marked_useless"] = True
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report GameReplayDBs with no structurally 'good' games, and delete those without any games."
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Actually delete DBs that hold no games. Without this flag, runs in dry-run mode.",
    )
    parser.add_argument(
        "--limit-games-per-db",
        type=int,
        default=0,
        help="Inspect at most this many games per DB (0 = all). A partial scan never justifies deletion.",
    )
    parser.add_argument(
        "--summary-json",
        type=str,
        default=None,
        help=(
            "Optional path to write a JSON summary of DB health metrics "
            "(per-DB structure counts and basic metadata distributions)."
        ),
    )
    args = parser.parse_args()

    if args.limit_games_per_db < 0:
        parser.error("--limit-games-per-db must be non-negative")

    db_paths = find_dbs()
    if not db_paths:
        print("No GameReplayDB databases found.")
        return

    candidates: list[tuple[Path, tuple[int, ...], dict[str, object]]] = []
    per_db_summaries: list[dict[str, object]] = []

    for db_path in db_paths:
        row: dict[str, object] = {
            "db_path": str(db_path),
            "total_games": 0,
            "games_inspected": 0,
            "structure_counts": {},
            "board_type_counts": {},
            "num_players_counts": {},
            "source_counts": {},
            "termination_reason_counts": {},
            "marked_useless": False,
        }
        per_db_summaries.append(row)
        try:
            identity = _archive_identity(db_path)
        except (OSError, ValueError, RuntimeError) as exc:
            reason = str(exc)
        else:
            reason = _inspect_db(db_path, args.limit_games_per_db, row)
            if row["marked_useless"]:
                candidates.append((db_path, identity, row))
        if reason:
            row["retained_reason"] = reason
            print(f"[cleanup-useless-replay-dbs] Retaining {db_path}: {reason}")

    # A later scan can take a long time. Never transfer the original decision
    # to a new file or to a database that has since acquired a journal.
    for path, identity, row in candidates:
        try:
            if not path.lstat().st_mode & stat.S_IWUSR:
                raise ValueError("file is write-protected")
            if args.delete and not row["total_games"]:
                _require_unlocked(path)
            if _archive_identity(path) != identity:
                raise ValueError("file changed after inspection")
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
            row["marked_useless"] = False
            row["retained_reason"] = str(exc)
            print(f"[cleanup-useless-replay-dbs] Retaining {path}: {exc}")
            continue

        if row["total_games"]:
            row["retained_reason"] = "it holds games"
            print(f"[cleanup-useless-replay-dbs] No structurally good games, but keeping {path}: it holds games")
            continue
        if not args.delete:
            print(f"[cleanup-useless-replay-dbs] Dry run: would delete {path} (no games)")
            continue
        try:
            os.remove(path)
        except OSError as exc:
            row["retained_reason"] = f"removal failed ({exc})"
            print(f"[cleanup-useless-replay-dbs] Failed to delete {path}: {exc}")
        else:
            print(f"[cleanup-useless-replay-dbs] Deleted {path}")

    if not any(entry["marked_useless"] for entry in per_db_summaries):
        print("[cleanup-useless-replay-dbs] No DBs proven useless.")

    if args.summary_json:
        summary = {
            "total_databases": len(db_paths),
            "databases": per_db_summaries,
        }
        with open(args.summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
