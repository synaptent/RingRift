"""Text-only tests verifying deploy/vast/onstart.sh never deletes an existing ringrift folder."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.fixtures.only_inside import only_inside

AI_SERVICE_ROOT = Path(__file__).resolve().parents[3]
VAST_ONSTART_SH = AI_SERVICE_ROOT / "deploy" / "vast" / "onstart.sh"


@pytest.fixture(autouse=True)
def guard_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


def _extract_setup_ringrift_body(text: str) -> str:
    match = re.search(r"setup_ringrift\(\)\s*\{(.*?)^\}", text, re.MULTILINE | re.DOTALL)
    assert match is not None, "setup_ringrift() not found in deploy/vast/onstart.sh"
    return match.group(1)


def test_vast_onstart_never_uses_rm_rf() -> None:
    """deploy/vast/onstart.sh must not run rm -rf on the ringrift directory."""
    text = VAST_ONSTART_SH.read_text(encoding="utf-8")
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        assert not re.search(r"\brm\s+-[a-zA-Z]*[rf]", stripped), (
            f"Destructive rm found at line {line_no}: {line}"
        )


def test_setup_ringrift_renames_non_empty_dir_to_unique_dated_backup_before_cloning() -> None:
    """When RINGRIFT_DIR lacks .git and is non-empty, rename to a new dated name or stop."""
    body = _extract_setup_ringrift_body(VAST_ONSTART_SH.read_text(encoding="utf-8"))

    # Checks emptiness, generates a dated backup name, loops past existing names, and uses mv -n
    assert "ls -A" in body
    assert "date -u +%Y%m%d_%H%M%S" in body
    assert 'while [ -e "$BACKUP_DIR" ] || [ -L "$BACKUP_DIR" ]; do' in body
    assert 'mv -n -- "$RINGRIFT_DIR" "$BACKUP_DIR"' in body
    # Stops on rename failure before git clone
    assert "return 1" in body
    assert body.index("mv -n --") < body.index("git clone")
