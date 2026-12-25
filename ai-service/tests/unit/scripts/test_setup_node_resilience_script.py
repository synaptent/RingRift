"""Text-only tests verifying deploy/setup_node_resilience.sh spares game logs in cron rotation."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.utils.game_files import _GAME_FILE_PARTS
from tests.fixtures.only_inside import only_inside

AI_SERVICE_ROOT = Path(__file__).resolve().parents[3]
SETUP_NODE_RESILIENCE_SH = AI_SERVICE_ROOT / "deploy" / "setup_node_resilience.sh"


@pytest.fixture(autouse=True)
def guard_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


def test_daily_log_rotation_cron_spares_game_files_and_quarantine() -> None:
    """The daily truncate cron line must exclude every game-file pattern and quarantine paths."""
    lines = SETUP_NODE_RESILIENCE_SH.read_text(encoding="utf-8").splitlines()
    truncate_lines = [line for line in lines if "truncate" in line and not line.strip().startswith("#")]

    assert len(truncate_lines) == 1, f"Expected 1 truncate cron line, found {len(truncate_lines)}"
    cron_line = truncate_lines[0]

    assert "find $LOG_DIR -name \"*.log\" -size +100M" in cron_line
    assert "-exec truncate -s 10M {} \\;" in cron_line
    for part in _GAME_FILE_PARTS:
        assert f"! -iname '*{part}*'" in cron_line, f"Missing exclusion for {part!r} in cron line"
    assert "! -ipath '*quarantine*'" in cron_line
