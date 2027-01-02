"""Validate training inputs against the registry and full canonical gate evidence.

Pending data, missing evidence and changes since validation fail closed.
Legacy options are retained for callers that explicitly run diagnostics.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import stat
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path

from app.utils.sqlite_utils import open_readonly_sqlite

logger = logging.getLogger(__name__)

AI_SERVICE_ROOT = Path(__file__).resolve().parents[2]

def stable_database_digest(path: Path) -> str | None:
    """Fingerprint a closed SQLite snapshot, rejecting uncheckpointed writes."""
    try:
        bases = [path]
        if os.path.islink(path):
            resolved = path.resolve(strict=True)
            if resolved != path:
                bases.append(resolved)
        sidecars = [
            base.with_name(base.name + suffix)
            for base in bases
            for suffix in ("-wal", "-journal")
        ]

        def pending() -> bool:
            for sidecar in sidecars:
                if not os.path.lexists(sidecar):
                    continue
                sidecar_stat = sidecar.stat()
                if not stat.S_ISREG(sidecar_stat.st_mode) or sidecar_stat.st_size > 0:
                    return True
            return False

        if pending() or not path.is_file():
            return None
        before = path.stat()
        with path.open("rb") as stream:
            if stream.read(16) != b"SQLite format 3\x00":
                return None
            stream.seek(0)
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
            digest = checksum.hexdigest()
        after = path.stat()
        if not pending() and before.st_ino == after.st_ino and before.st_mtime_ns == after.st_mtime_ns:
            return digest
    except (OSError, RuntimeError):
        pass
    return None


def resolve_registry_path(registry_path: Path | None = None) -> Path:
    """Resolve TRAINING_DATA_REGISTRY.md path with a repo-local default."""
    return registry_path or (AI_SERVICE_ROOT / "TRAINING_DATA_REGISTRY.md")


def parse_registry(registry_path: Path) -> dict[str, dict[str, str]]:
    """Parse TRAINING_DATA_REGISTRY.md and return DB info keyed by filename."""
    try:
        if not registry_path.is_file():
            return {}
        content = registry_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}
    result: dict[str, dict[str, str]] = {}

    table_row_pattern = re.compile(
        r"^\s*\|\s*`?([^`|]+\.db)`?\s*\|"
        r"\s*([^|]*)\|"
        r"\s*([^|]*)\|"
        r"\s*\*?\*?([^|*]+)\*?\*?\s*\|"
        r"\s*([^|]*)\|"
        r"\s*([^|]*)\|",
        re.MULTILINE,
    )

    for match in table_row_pattern.finditer(content):
        db_name = match.group(1).strip()
        status = match.group(4).strip().lower()
        gate_summary = match.group(5).strip()

        if db_name.lower() == "database" or status == "status":
            continue

        result[db_name] = {
            "board_type": match.group(2).strip(),
            "num_players": match.group(3).strip(),
            "status": status,
            "gate_summary": gate_summary,
        }

    return result


def load_gate_summary(registry_dir: Path, gate_summary_name: str) -> dict | None:
    """Load a gate summary JSON file relative to the registry directory."""
    if not gate_summary_name or gate_summary_name == "-":
        return None

    summary_path = registry_dir / gate_summary_name
    if not summary_path.exists():
        candidate = Path(gate_summary_name)
        if candidate.parent == Path("."):
            summary_path = registry_dir / "data" / "games" / gate_summary_name
        if not summary_path.exists():
            return None

    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return None


def check_database_parity_status(db_path: Path) -> tuple[bool, str]:
    """Check if database has parity_status column and all games passed.

    This is a fallback for when gate summary files aren't available
    (e.g., on cluster nodes without npx).

    Args:
        db_path: Path to database file

    Returns:
        (passed, reason) tuple
    """
    try:
        with closing(open_readonly_sqlite(db_path)) as conn:
            cursor = conn.cursor()

            # Check if parity_status column exists
            cursor.execute("PRAGMA table_info(games)")
            columns = [row[1] for row in cursor.fetchall()]
            if "parity_status" not in columns:
                return False, "parity_status column not found"

            # Check game counts by parity status
            where = "WHERE COALESCE(excluded_from_training, 0) = 0" if "excluded_from_training" in columns else ""
            cursor.execute(f"SELECT parity_status, COUNT(*) FROM games {where} GROUP BY parity_status")
            status_counts = dict(cursor.fetchall())

        total = sum(status_counts.values())
        passed = status_counts.get("passed", 0)
        failed = status_counts.get("failed", 0)
        pending = sum(status_counts.get(status, 0) for status in ("pending", "pending_gate", None))

        if total == 0:
            return False, "no games in database"

        if passed == total:
            return True, f"all {total} games passed parity"

        if failed > 0:
            return False, f"{failed}/{total} games failed parity"

        if pending > 0:
            return False, f"{pending}/{total} games pending parity validation"

        return False, f"unknown parity status distribution: {status_counts}"

    except Exception as e:
        return False, f"error checking parity: {e}"


def validate_canonical_sources(
    registry_path: Path,
    db_paths: Iterable[Path],
    *,
    allowed_statuses: list[str] | None = None,
    allow_pending_gate: bool = False,
    check_database_parity: bool = True,
) -> dict:
    """Only full, current canonical evidence admits a database."""
    allowed_statuses = [s.lower() for s in (allowed_statuses or ["canonical"])]
    problems: list[str] = []
    checked: list[str] = []

    registry_info = parse_registry(registry_path)
    registry_dir = registry_path.parent

    # Convert db_paths to list and keep original paths for fallback checks
    db_paths_list = list(db_paths)

    if not db_paths_list:
        problems.append("No training databases supplied")
    for db_path in db_paths_list:
        db_path = Path(db_path)
        db_name = db_path.name

        if db_name not in registry_info:
            problems.append(
                f"Database '{db_name}' not found in registry {registry_path}"
            )
            continue

        info = registry_info[db_name]
        status = info.get("status", "").lower()

        if status != "canonical" or status not in allowed_statuses:
            problems.append(
                f"Database '{db_name}' has status '{status}' "
                f"(allowed: {allowed_statuses})"
            )
            continue

        gate_summary_name = info.get("gate_summary", "")
        data = load_gate_summary(registry_dir, gate_summary_name)
        if not isinstance(data, dict) or not data:
            problems.append(f"Database '{db_name}' missing canonical gate evidence")
            continue
        parity = data.get("parity_gate")
        if not isinstance(parity, dict) or parity.get("passed_canonical_parity_gate") is not True:
            problems.append(f"Database '{db_name}' failed parity gate")
            continue
        summary = parity.get("parity_summary", parity)
        count = summary.get("total_games_checked") if isinstance(summary, dict) else None
        if (data.get("canonical_ok") is not True or type(count) is not int or count <= 0
                or data.get("board_type") != info["board_type"]
                or str(data.get("num_players")) != info["num_players"]
                or not all(isinstance(data.get(key), dict)
                           and data[key].get("games_checked") == count
                           and data[key].get("non_canonical_games") == 0
                           for key in ("canonical_config", "canonical_history"))):
            problems.append(f"Database '{db_name}' failed canonical gate")
            continue
        if any(summary.get(key, 0) != 0 for key in (
            "games_with_semantic_divergence", "games_with_structural_issues",
            "games_with_non_canonical_history", "games_with_end_of_game_only_divergence",
        )):
            problems.append(f"Database '{db_name}' reports unresolved replay issues")
            continue
        try:
            from contextlib import closing
            with closing(open_readonly_sqlite(db_path)) as db:
                if db.execute("SELECT COUNT(*) FROM games").fetchone()[0] != count:
                    problems.append(f"Database '{db_name}' was only partially checked")
                    continue
        except sqlite3.Error:
            problems.append(f"Database '{db_name}' could not be counted")
            continue
        digest = stable_database_digest(db_path)
        if not digest or digest != data.get("db_sha256"):
            problems.append(f"Database '{db_name}' changed or lacks a stable, verified digest")
            continue

        checked.append(db_name)

    return {
        "ok": len(problems) == 0,
        "problems": problems,
        "checked": checked,
    }


def enforce_canonical_sources(
    db_paths: Iterable[Path],
    *,
    registry_path: Path | None = None,
    allowed_statuses: list[str] | None = None,
    allow_noncanonical: bool = False,
    allow_pending_gate: bool = False,
    check_database_parity: bool = True,
    error_prefix: str = "canonical-source",
) -> None:
    """Raise SystemExit if any DBs are not canonical by registry policy.

    Args:
        db_paths: Database paths to validate
        registry_path: Path to TRAINING_DATA_REGISTRY.md
        allowed_statuses: List of allowed status values
        allow_noncanonical: Skip all validation if True
        allow_pending_gate: Deprecated, pending sources are never training-approved
        check_database_parity: Deprecated, per-row status cannot replace full evidence
        error_prefix: Prefix for error messages
    """
    if allow_noncanonical:
        return

    registry = resolve_registry_path(registry_path)
    result = validate_canonical_sources(
        registry_path=registry,
        db_paths=list(db_paths),
        allowed_statuses=allowed_statuses,
        allow_pending_gate=allow_pending_gate,
        check_database_parity=check_database_parity,
    )
    if result.get("ok"):
        return

    issues = result.get("problems", [])
    details = "\n".join(f"- {issue}" for issue in issues) if issues else "Unknown issue"
    raise SystemExit(f"[{error_prefix}] Canonical source validation failed:\n{details}")
