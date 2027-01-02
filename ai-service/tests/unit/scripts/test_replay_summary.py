"""Regression tests for scripts/replay_summary.py summary path protection."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from scripts.replay_summary import check_summary_path


def test_rejects_existing_directory_summary_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Passing an existing directory (or symlink to one) as --summary-json must exit code 2."""
    db_path = tmp_path / "games.db"
    db_path.write_bytes(b"")
    out_dir = tmp_path / "reports"
    out_dir.mkdir()
    link_dir = tmp_path / "reports_link"
    link_dir.symlink_to(out_dir, target_is_directory=True)

    for candidate in (out_dir, link_dir):
        parser = argparse.ArgumentParser(prog="parity")
        with pytest.raises(SystemExit) as exc_info:
            check_summary_path(parser, str(candidate), [db_path])
        assert exc_info.value.code == 2
        assert "directory" in capsys.readouterr().err.lower()


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_rejects_symlinked_db_sidecar_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], suffix: str
) -> None:
    """A symlinked DB input must protect sidecar paths beside both the symlink and its target."""
    target_dir = tmp_path / "target"
    link_dir = tmp_path / "link"
    target_dir.mkdir()
    link_dir.mkdir()

    real_db = target_dir / "real.db"
    real_db.write_bytes(b"")
    alias_db = link_dir / "alias.db"
    alias_db.symlink_to(real_db)

    for sidecar in (Path(f"{alias_db}{suffix}"), Path(f"{real_db}{suffix}")):
        parser = argparse.ArgumentParser(prog="parity")
        with pytest.raises(SystemExit) as exc_info:
            check_summary_path(parser, str(sidecar), [alias_db])
        assert exc_info.value.code == 2
        assert "separate" in capsys.readouterr().err.lower()


def test_allows_separate_summary_path(tmp_path: Path) -> None:
    """Positive control: a separate JSON output path next to a symlinked DB is accepted."""
    target_dir = tmp_path / "target"
    link_dir = tmp_path / "link"
    target_dir.mkdir()
    link_dir.mkdir()

    real_db = target_dir / "real.db"
    real_db.write_bytes(b"")
    alias_db = link_dir / "alias.db"
    alias_db.symlink_to(real_db)

    parser = argparse.ArgumentParser(prog="parity")
    check_summary_path(parser, str(link_dir / "summary.json"), [alias_db])
