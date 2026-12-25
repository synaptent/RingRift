"""Which version of the program and of the rules is running, to be stored with the games it makes."""

from __future__ import annotations

import re
import subprocess
from functools import lru_cache
from pathlib import Path

UNKNOWN = "unknown"
RULES_FILE = Path(__file__).resolve().parents[3] / "RULES_CANONICAL_SPEC.md"


def _git(*args: str) -> str | None:
    """Return what git says about this checkout, or None if it can't say."""
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", *args],
            cwd=Path(__file__).resolve().parent, capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return (result.stdout.strip() or None) if result.returncode == 0 else None


def _git_commit() -> str:
    """Return the full commit, with "-dirty" at the end if tracked files were changed since."""
    # A copy of the program without a checkout of its own may lie inside another repository.
    if _git("ls-files", "--error-unmatch", Path(__file__).name) is None:
        return UNKNOWN
    return _git("describe", "--always", "--dirty", "--abbrev=40", "--exclude=*") or UNKNOWN


def _rules_version() -> str:
    """Return the version and date at the top of the rules file, such as "1.0 (2026-12-23)"."""
    try:
        text = RULES_FILE.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return UNKNOWN
    found = re.search(r"\*\*Version:\*\* *(\S+) *\| *\*\*Last Updated:\*\* *(\S+)", text)
    return f"{found[1]} ({found[2]})" if found else UNKNOWN


@lru_cache(maxsize=1)
def _versions() -> tuple[str, str]:
    """Read once per process: an update of the files doesn't change a program that is running."""
    return _git_commit(), _rules_version()


def program_version() -> dict[str, str]:
    """Return "git_commit" and "rules_version" for a game's metadata. What can't be found is "unknown"."""
    commit, rules = _versions()
    return {"git_commit": commit, "rules_version": rules}
