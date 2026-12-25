"""Text-only tests verifying scripts/cluster-update.sh never runs a deleting rsync."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.fixtures.only_inside import only_inside

REPO_ROOT = Path(__file__).resolve().parents[4]
CLUSTER_UPDATE_SH = REPO_ROOT / "scripts" / "cluster-update.sh"
SCRIPTS_README = REPO_ROOT / "scripts" / "README.md"
# Listed here, because the barrier refuses to list a folder outside tmp_path during a test
TOP_LEVEL_FILES = sorted((REPO_ROOT / "scripts").iterdir())

_DELETE_FLAGS = re.compile(
    r"(?:^|\s)(--delete(?:-[a-z]+)?|--del|--remove-source-files)(?=\s|\\|$)"
)


@pytest.fixture(autouse=True)
def guard_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)


def _extract_rsync_commands(text: str) -> list[str]:
    """Return all non-comment rsync command blocks (joining backslash continuations)."""
    commands: list[str] = []
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        if re.search(r"\brsync\b", stripped):
            parts = [stripped]
            while parts[-1].endswith("\\") and idx + 1 < len(lines):
                idx += 1
                parts.append(lines[idx].strip())
            commands.append(" ".join(p.rstrip("\\").strip() for p in parts))
        idx += 1
    return commands


def test_cluster_update_rsync_never_deletes_and_excludes_game_files() -> None:
    """scripts/cluster-update.sh must not pass any deleting flag to rsync."""
    text = CLUSTER_UPDATE_SH.read_text(encoding="utf-8")
    rsync_cmds = _extract_rsync_commands(text)

    assert rsync_cmds, "Expected at least one rsync invocation in scripts/cluster-update.sh"
    for cmd in rsync_cmds:
        assert not _DELETE_FLAGS.search(cmd), f"Deleting rsync flag found: {cmd}"

    # Verify remote game files and directories are also excluded from overwrite.
    combined = " ".join(rsync_cmds)
    for required_exclude in (
        "--exclude='*.db'",
        "--exclude='*.db.*'",
        "--exclude='*.db-wal'",
        "--exclude='*.db-shm'",
        "--exclude='*.db-journal'",
        "--exclude='*.sqlite*'",
        "--exclude='*.jsonl'",
        "--exclude='*.jsonl.*'",
        "--exclude='*.jsonl.gz'",
        "--exclude='*.bak'",
        "--exclude='*.bak.*'",
        "--exclude='data/games/'",
        "--exclude='data/selfplay/'",
        "--exclude='*quarantine*/'",  # folders only: some program files have the word in their name
    ):
        assert required_exclude in combined, f"Missing exclude {required_exclude} in rsync command"


def test_no_top_level_script_has_deleting_rsync() -> None:
    """No script in the top-level scripts/ directory may run a deleting rsync."""
    for path in TOP_LEVEL_FILES:
        if not path.is_file() or path.suffix not in {".sh", ".py", ".ts", ".js"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for cmd in _extract_rsync_commands(text):
            assert not _DELETE_FLAGS.search(cmd), f"Deleting rsync flag in {path.name}: {cmd}"


def test_scripts_readme_documents_non_deleting_cluster_update() -> None:
    """scripts/README.md must describe cluster-update.sh as non-deleting and note leftover scripts."""
    readme = SCRIPTS_README.read_text(encoding="utf-8")
    assert "cluster-update.sh" in readme
    assert "without `--delete`" in readme
    assert "removed from the repository stay on those computers" in readme
    assert "old scripts that delete games" in readme
