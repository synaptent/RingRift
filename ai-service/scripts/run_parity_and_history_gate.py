#!/usr/bin/env python3
"""
Wrapper script to run both TS↔Python replay parity and canonical phase history
checks for a given replay DB. This packages the common gate used when adding or
modifying DBs so callers do not have to remember both commands.

Canonical vs legacy modes
-------------------------

This wrapper primarily targets **canonical gating** runs:

  - Parity is executed via ``check_ts_python_replay_parity.py`` in
    ``--mode canonical --view post_move``.
  - Canonical history is enforced via
    ``check_canonical_phase_history.py``.

For canonical runs, a DB is considered to have passed the combined gate only
when:

  - The parity script reports ``passed_canonical_parity_gate = true`` in its
    JSON summary, and
  - The canonical history checker exits with code 0.

For diagnostic or legacy-analysis runs, you can select ``--parity-mode legacy``
to run the parity harness in non-gating mode while still invoking the history
checker. In legacy mode, structural issues and non-canonical histories are
reported by the parity script but do not by themselves force a non-zero exit
code from this wrapper (unless the underlying tools fail).

Usage:
  python -m scripts.run_parity_and_history_gate --db /path/to/db.sqlite \
      --emit-state-bundles-dir /tmp/state_bundles \
      --summary-json /tmp/db_health.parity_history.json

Notes:
- This script is a convenience wrapper; it delegates to:
    - check_ts_python_replay_parity.py
    - check_canonical_phase_history.py
- Any extra args are forwarded to both underlying scripts.
- For square19/hex DBs, the wrapper defaults
  RINGRIFT_USE_MAKE_UNMAKE=true and RINGRIFT_USE_FAST_TERRITORY=false
  unless those environment variables are already set.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

if __package__:
    from .replay_summary import check_summary_path
else:
    from replay_summary import check_summary_path

_AI_SERVICE_ROOT = str(Path(__file__).resolve().parents[1])
if _AI_SERVICE_ROOT not in sys.path:
    sys.path.insert(0, _AI_SERVICE_ROOT)

from app.utils.file_utils import atomic_write
from app.utils.sqlite_utils import open_readonly_sqlite


def run_cmd(
    cmd: Sequence[str],
    cwd: Path,
    *,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    """Run a subprocess and return the completed process."""
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    # PYTHONPATH=. points at a different directory after changing cwd.
    service_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (service_root, env.get("PYTHONPATH"))))
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, env=env)
    return proc


def infer_board_type(db_path: Path) -> str | None:
    """Best-effort board_type inference from the replay DB."""
    try:
        with contextlib.closing(open_readonly_sqlite(db_path, timeout=1.0)) as conn:
            row = conn.execute("SELECT board_type FROM games LIMIT 1").fetchone()
    except (sqlite3.Error, OSError, PermissionError):
        return None
    if not row or row[0] is None:
        return None
    board_type = str(row[0]).strip().lower()
    return board_type or None


def canonical_gate_env(board_type: str | None) -> dict[str, str]:
    env_overrides: dict[str, str] = {}
    if board_type in {"square19", "hex", "hexagonal"}:
        if "RINGRIFT_USE_FAST_TERRITORY" not in os.environ:
            env_overrides["RINGRIFT_USE_FAST_TERRITORY"] = "false"
        if "RINGRIFT_USE_MAKE_UNMAKE" not in os.environ:
            env_overrides["RINGRIFT_USE_MAKE_UNMAKE"] = "true"
    return env_overrides


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Run both TS↔Python replay parity and canonical phase-history gates for a replay DB."
    )
    parser.add_argument(
        "--db",
        required=True,
        help="Path to the SQLite replay DB to validate.",
    )
    parser.add_argument(
        "--emit-state-bundles-dir",
        help="Optional directory to emit state bundles from parity script.",
    )
    parser.add_argument(
        "--summary-json",
        help=(
            "Optional path to write a combined JSON summary containing the parity "
            "summary, canonical history result, and a top-level canonical_ok flag."
        ),
    )
    parser.add_argument(
        "--parity-mode",
        choices=["canonical", "legacy"],
        default="canonical",
        help=(
            "Parity mode to use when invoking check_ts_python_replay_parity.py. "
            "'canonical' (default) enforces the canonical parity gate using "
            "post_move semantics only. 'legacy' runs the harness in diagnostic "
            "mode without treating structural issues as a hard gate."
        ),
    )
    parser.add_argument(
        "extra_args",
        nargs="*",
        help="Optional extra args forwarded to both scripts.",
    )

    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    scripts_dir = Path(__file__).resolve().parent
    # Both children run from repo_root, which may differ from the caller's cwd.
    db_path = Path(args.db).absolute()
    # Both children must check the named database. A forwarded input could
    # also be overwritten by our report. argparse accepts option prefixes.
    for arg in args.extra_args:
        option = arg.partition("=")[0]
        if not option.startswith("--") or option in {"--", "--include-game-id"}:
            continue
        if any(flag.startswith(option) for flag in ("--db", "--json", "--include-game-ids-file")):
            parser.error(f"cannot forward input option {option} to the combined gate")
    check_summary_path(parser, args.summary_json, [db_path])

    # Parity command: always thread through an explicit --mode, and when acting
    # as a canonical gate we also force --view post_move regardless of any view
    # passed via extra_args (our arguments are appended last so they win).
    parity_cmd: list[str] = [
        sys.executable,
        str(scripts_dir / "check_ts_python_replay_parity.py"),
        "--db",
        str(db_path),
    ]
    if args.emit_state_bundles_dir:
        parity_cmd += ["--emit-state-bundles-dir", str(Path(args.emit_state_bundles_dir).absolute())]
    # Forward caller-supplied extras first so our enforced flags take precedence.
    parity_cmd += list(args.extra_args or [])
    parity_cmd += ["--mode", args.parity_mode]
    if args.parity_mode == "canonical":
        parity_cmd += ["--view", "post_move"]

    history_cmd: list[str] = [
        sys.executable,
        str(scripts_dir / "check_canonical_phase_history.py"),
        "--db",
        str(db_path),
    ]
    history_cmd += list(args.extra_args or [])

    board_type = infer_board_type(db_path)
    env_overrides = canonical_gate_env(board_type)
    if env_overrides:
        print(f"Canonical gate env overrides: {env_overrides}")

    # The CLI also prints human-readable status lines. Read its machine report
    # from a fresh path so no stale result can qualify a subsequent run.
    with tempfile.TemporaryDirectory() as temp_dir:
        parity_path = Path(temp_dir) / "parity.json"
        parity_cmd += ["--summary-json", str(parity_path)]
        print(f"Running parity gate: {' '.join(parity_cmd)}")
        parity_proc = run_cmd(parity_cmd, cwd=repo_root, env_overrides=env_overrides)
        try:
            parity_summary = json.loads(parity_path.read_text(encoding="utf-8"))
            if not isinstance(parity_summary, dict):
                raise ValueError("Expected a parity summary object")
        except (OSError, ValueError):
            parity_summary = {
                "error": "failed_to_parse_parity_summary",
                "stdout": parity_proc.stdout,
                "stderr": parity_proc.stderr,
            }
    parity_summary["returncode"] = parity_proc.returncode

    if parity_proc.returncode != 0:
        print("Parity gate failed.")
    else:
        print("Parity gate passed.")

    print(f"Running canonical history gate: {' '.join(history_cmd)}")
    history_proc = run_cmd(history_cmd, cwd=repo_root, env_overrides=env_overrides)
    history_rc = history_proc.returncode
    canonical_history_ok = history_rc == 0

    if history_rc != 0:
        print("Canonical history gate failed.")
    else:
        print("Canonical history gate passed.")

    # Determine overall canonical_ok status. We only consider the canonical
    # parity gate when parity_mode == 'canonical'.
    passed_canonical_parity_gate = (
        args.parity_mode == "canonical"
        and parity_proc.returncode == 0
        and parity_summary.get("passed_canonical_parity_gate") is True
    )
    canonical_ok = bool(passed_canonical_parity_gate and canonical_history_ok)

    gate_summary = {
        "db_path": args.db,
        "board_type": board_type,
        "parity_mode": args.parity_mode,
        "env_overrides": env_overrides,
        "parity_summary": parity_summary,
        "canonical_history": {
            "returncode": history_rc,
        },
        "canonical_ok": canonical_ok,
    }

    if args.summary_json:
        summary_path = Path(args.summary_json).resolve()
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_write(summary_path, mode="w", encoding="utf-8") as f:
            json.dump(gate_summary, f, indent=2, sort_keys=True)

    if not canonical_ok and args.parity_mode == "canonical":
        # Prefer the parity return code when it failed; otherwise fall back to
        # the history return code or a generic failure code.
        if parity_proc.returncode != 0:
            return parity_proc.returncode
        if history_rc != 0:
            return history_rc
        return 1

    # In legacy mode we simply propagate tool failures but do not treat the
    # parity summary itself as a canonical gate.
    if parity_proc.returncode != 0:
        return parity_proc.returncode
    if history_rc != 0:
        return history_rc

    print("Parity + canonical history gates passed.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
