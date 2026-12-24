"""Value checks shared by the auto-promotion gates: finite numbers, SQL LIKE escaping and file hashes."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any


def _coerce_finite_float(value: Any) -> float | None:
    """Coerce value to a finite float, rejecting bools, None, NaN, and Inf."""
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _is_valid_win_rate(value: Any) -> float | None:
    """Coerce win rate to a finite float in [0.0, 1.0], or return None if invalid."""
    rate = _coerce_finite_float(value)
    if rate is None or rate < 0.0 or rate > 1.0:
        return None
    return rate


def _coerce_non_negative_int(value: Any) -> int:
    """Coerce game counts to a non-negative int, safely ignoring None/NaN/bool."""
    if value is None or isinstance(value, bool):
        return 0
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(numeric) or numeric < 0:
        return 0
    return int(numeric)


def _escape_sql_like(value: str) -> str:
    """Escape SQLite LIKE metacharacters (\\, %, _) for ESCAPE '\\'."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats with None for strict RFC-8259 JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, tuple):
        return [_sanitize_json_value(v) for v in value]
    return value


def _file_sha256(path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
