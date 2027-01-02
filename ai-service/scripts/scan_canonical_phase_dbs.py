from __future__ import annotations

"""
Scan all replay databases for canonical phase-history compliance and report
results (optionally deleting models trained on non-canonical DBs).

Deleting databases (--delete-bad-dbs) is disabled and refused because failing
or unreadable databases may still hold recoverable games.

This is a thin orchestrator over scripts.check_canonical_phase_history
and a simple JSON model registry.

Unrecognized files are reported in input_errors. The scan continues, but exits
with code 2 and leaves all models untouched if any input could not be checked.

Model registry format (models/registry.json example):

{
  "models": [
    {
      "id": "ringrift_from_replays_square8_v1",
      "path": "models/ringrift_from_replays_square8.pth",
      "training_sources": [
        "data/games/canonical_square8_2p.db",
        "data/games/selfplay_square8.db"
      ]
    }
  ]
}

Usage:

  PYTHONPATH=. python -m scripts.scan_canonical_phase_dbs \\
      --root data/games \\
      --pattern \"*.db\" \\
      --model-registry models/registry.json

To delete models trained on non-canonical DBs (databases are never deleted):

  PYTHONPATH=. python -m scripts.scan_canonical_phase_dbs \\
      --root data/games \\
      --pattern \"*.db\" \\
      --model-registry models/registry.json \\
      --delete-bad-models
"""

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any

_AI_SERVICE_ROOT = str(Path(__file__).resolve().parents[1])
if _AI_SERVICE_ROOT not in sys.path:
    sys.path.insert(0, _AI_SERVICE_ROOT)

from scripts.check_canonical_phase_history import ReplayInputError, check_db

_DELETE_BAD_DBS_REFUSAL_MSG = (
    "Refused: --delete-bad-dbs is disabled because databases failing canonical "
    "phase-history checks or read errors (including those missing move_json) may "
    "still hold recoverable games. Omit --delete-bad-dbs to scan and report."
)


def _path_keys(path_str: str) -> set[str]:
    """Return raw, absolute-normalized, and resolved forms for reliable DB path matching."""
    keys = {path_str, os.path.normpath(os.path.abspath(path_str))}
    with contextlib.suppress(OSError, RuntimeError):
        keys.add(str(Path(path_str).resolve()))
    return keys


def load_model_registry(path: Path) -> dict[str, Any]:
    try:
        path.lstat()
    except FileNotFoundError:
        return {"models": []}
    except OSError as exc:
        raise ValueError(f"Cannot access model registry {path}: {exc}") from exc

    try:
        is_file = path.is_file()
    except OSError as exc:
        raise ValueError(f"Cannot access model registry {path}: {exc}") from exc
    if not is_file:
        raise ValueError(f"Model registry is not a readable file: {path}")

    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read model registry {path}: {exc}") from exc

    # Normalise to {"models": [...]} shape and validate entries before any deletion.
    if isinstance(data, list):
        models = data
    elif isinstance(data, dict) and "models" in data:
        models = data["models"]
    else:
        raise ValueError(
            f"Invalid model registry {path}: expected a JSON list or an object with a 'models' list"
        )

    if not isinstance(models, list):
        raise ValueError(
            f"Invalid model registry {path}: 'models' must be a list, got {type(models).__name__}"
        )

    for idx, entry in enumerate(models):
        if not isinstance(entry, dict):
            raise ValueError(
                f"Invalid model registry {path}: entry {idx} must be a JSON object, got {type(entry).__name__}"
            )
        sources = entry.get("training_sources")
        if sources is not None and not isinstance(sources, (list, tuple, str)):
            raise ValueError(
                f"Invalid model registry {path}: entry {idx} training_sources must be a list or string"
            )

    return {"models": models}


def scan_databases(
    root: Path,
    pattern: str,
    delete_bad_dbs: bool,
) -> dict[str, Any]:
    if delete_bad_dbs:
        raise ValueError(_DELETE_BAD_DBS_REFUSAL_MSG)

    try:
        is_dir = root.is_dir()
    except OSError as exc:
        raise ValueError(f"Cannot access root directory {root}: {exc}") from exc
    if not is_dir:
        raise ValueError(f"Root directory does not exist or is not a directory: {root}")
    try:
        os.listdir(root)
    except OSError as exc:
        raise ValueError(f"Cannot read root directory {root}: {exc}") from exc

    db_paths = sorted(root.glob(pattern))
    report: dict[str, Any] = {
        "root": str(root),
        "pattern": pattern,
        "databases": [],
        "bad_databases": [],
        "ok_databases": [],
        "input_errors": [],
    }
    bad_db_set: set[str] = set()

    for db_path in db_paths:
        db_str = str(db_path)
        try:
            code = check_db(db_str)
        except ReplayInputError as exc:
            report["databases"].append({"path": db_str, "status": "error", "error": str(exc)})
            report["input_errors"].append(db_str)
            continue
        status = "ok" if code == 0 else "invalid"
        report["databases"].append({"path": db_str, "status": status})
        if status == "ok":
            report["ok_databases"].append(db_str)
        else:
            report["bad_databases"].append(db_str)
            bad_db_set.add(db_str)

    report["bad_database_count"] = len(report["bad_databases"])
    report["ok_database_count"] = len(report["ok_databases"])
    return {"report": report, "bad_db_set": bad_db_set}


def scan_models(
    registry_path: Path,
    bad_db_set: set[str],
    delete_bad_models: bool,
) -> dict[str, Any]:
    registry = load_model_registry(registry_path)
    models = registry.get("models", [])
    bad_db_keys: set[str] = set()
    for bad_db in bad_db_set:
        bad_db_keys.update(_path_keys(bad_db))

    bad_models: list[dict[str, Any]] = []
    for entry in models:
        # Accept either "path" or "model_path"
        model_path = entry.get("path") or entry.get("model_path")
        if not model_path:
            continue
        raw_sources = entry.get("training_sources", []) or []
        is_str_source = isinstance(raw_sources, str)
        sources = [raw_sources] if is_str_source else raw_sources
        # Normalise DB paths to strings for reporting and match normalized/resolved forms
        source_set = {str(s) for s in sources if s is not None and str(s)}
        source_keys: set[str] = set()
        for src in source_set:
            source_keys.update(_path_keys(src))
        if not source_keys & bad_db_keys:
            continue
        exact_match = (not is_str_source) and bool(source_set & bad_db_set)

        bad_entry: dict[str, Any] = {
            "id": entry.get("id"),
            "path": model_path,
            "training_sources": list(source_set),
        }
        bad_models.append(bad_entry)

        if delete_bad_models:
            if not exact_match:
                bad_entry["deleted"] = False
                bad_entry["delete_skipped_reason"] = (
                    "training_sources is a string rather than a list of exact paths"
                    if is_str_source
                    else "Matched via normalized/resolved path rather than an exact training_sources entry"
                )
            else:
                try:
                    os.remove(model_path)
                    bad_entry["deleted"] = True
                except OSError as e:
                    bad_entry["deleted"] = False
                    bad_entry["delete_error"] = str(e)

    return {
        "registry_path": str(registry_path),
        "bad_models": bad_models,
        "bad_model_count": len(bad_models),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan replay DBs for canonical phase-history compliance and optionally "
            "delete bad models (database deletion is disabled)."
        )
    )
    parser.add_argument(
        "--root",
        default="data/games",
        help="Root directory to search for .db files (default: data/games)",
    )
    parser.add_argument(
        "--pattern",
        default="*.db",
        help='Glob pattern for DB files under root (default: "*.db")',
    )
    parser.add_argument(
        "--model-registry",
        default=None,
        help="Optional path to model registry JSON for cross-checking models",
    )
    parser.add_argument(
        "--delete-bad-dbs",
        action="store_true",
        help="Disabled (refused): database deletion is not permitted",
    )
    parser.add_argument(
        "--delete-bad-models",
        action="store_true",
        help="Delete models trained on bad DBs only if all matching files could be checked",
    )

    args = parser.parse_args(argv)

    if args.delete_bad_dbs:
        print(_DELETE_BAD_DBS_REFUSAL_MSG, file=sys.stderr)
        return 2

    root = Path(args.root)
    try:
        db_result = scan_databases(root, args.pattern, delete_bad_dbs=False)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    bad_db_set: set[str] = db_result["bad_db_set"]
    incomplete = bool(db_result["report"]["input_errors"])

    model_report: dict[str, Any] = {}
    if args.model_registry:
        registry_path = Path(args.model_registry)
        try:
            model_report = scan_models(
                registry_path,
                bad_db_set,
                delete_bad_models=args.delete_bad_models and not incomplete,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        if args.delete_bad_models and incomplete:
            print("Skipped model deletion because some inputs could not be checked.", file=sys.stderr)

    full_report = {
        "databases": db_result["report"],
        "models": model_report,
    }
    print(json.dumps(full_report, indent=2))

    if incomplete:
        return 2
    if db_result["report"]["bad_database_count"] > 0:
        return 1
    if model_report.get("bad_model_count", 0) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
