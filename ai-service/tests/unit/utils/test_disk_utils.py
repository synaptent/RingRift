"""Unit tests for disk space utilities.

Tests the disk space checking functionality that prevents data loss
when disk fills up.
"""

from __future__ import annotations

import errno
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from app.errors import DiskSpaceError
from app.utils.disk_utils import (
    DEFAULT_MIN_BYTES,
    check_disk_space_available,
    ensure_disk_space,
    get_available_disk_space,
    is_enospc_error,
)


@pytest.mark.parametrize(
    ("error", "full"),
    [
        (sqlite3.OperationalError("disk I/O error"), False),
        (sqlite3.OperationalError("database or disk is full"), True),
        (OSError(errno.ENOMEM, "Cannot allocate memory"), False),
        (OSError(errno.ENOSPC, "write failed"), True),
        (OSError(errno.EIO, "read failed", "disk full.txt"), False),
    ],
)
def test_only_space_failures_get_reclassified(error, full):
    assert is_enospc_error(error) is full


def test_sqlite_result_code_takes_precedence_over_message():
    error = sqlite3.OperationalError("write failed")
    error.sqlite_errorcode = sqlite3.SQLITE_FULL
    assert is_enospc_error(error)
    error = sqlite3.OperationalError("disk full")
    error.sqlite_errorcode = sqlite3.SQLITE_IOERR_WRITE
    assert not is_enospc_error(error)


class TestGetAvailableDiskSpace:
    """Tests for get_available_disk_space()."""

    def test_returns_positive_for_valid_path(self, tmp_path: Path) -> None:
        """Test that available space is positive for a valid path."""
        available = get_available_disk_space(tmp_path)
        assert available > 0

    def test_works_with_file_path(self, tmp_path: Path) -> None:
        """Test that it works with a path to a non-existent file."""
        file_path = tmp_path / "nonexistent.db"
        available = get_available_disk_space(file_path)
        assert available > 0

    def test_works_with_nested_nonexistent_path(self, tmp_path: Path) -> None:
        """Test with deeply nested non-existent path."""
        nested_path = tmp_path / "a" / "b" / "c" / "file.db"
        available = get_available_disk_space(nested_path)
        assert available > 0

    def test_handles_paths_with_missing_intermediate_dirs(self, tmp_path: Path) -> None:
        """Test that it handles paths with missing intermediate directories."""
        # Even a deeply nested non-existent path should work if parent exists
        nested_path = tmp_path / "deeply" / "nested" / "path" / "file.db"
        available = get_available_disk_space(nested_path)
        assert available > 0  # Should resolve to tmp_path


class TestCheckDiskSpaceAvailable:
    """Tests for check_disk_space_available()."""

    def test_returns_true_with_reasonable_threshold(self, tmp_path: Path) -> None:
        """Test returns True when sufficient space exists."""
        # 1 byte threshold should always be available
        assert check_disk_space_available(tmp_path, min_bytes=1) is True

    def test_returns_false_with_impossible_threshold(self, tmp_path: Path) -> None:
        """Test returns False when threshold is impossibly high."""
        # 100 petabytes should never be available
        impossible_bytes = 100 * 1024**5
        assert check_disk_space_available(tmp_path, min_bytes=impossible_bytes) is False

    def test_uses_default_threshold(self, tmp_path: Path) -> None:
        """Test that default threshold is 100MB."""
        assert DEFAULT_MIN_BYTES == 100 * 1024 * 1024
        # Default check should work on any normal system
        result = check_disk_space_available(tmp_path)
        assert isinstance(result, bool)

    def test_returns_false_when_mocked_to_fail(self, tmp_path: Path) -> None:
        """Test returns False (with warning) on error."""
        # Mock the statvfs to simulate failure
        with patch("app.utils.disk_utils.get_available_disk_space") as mock:
            mock.side_effect = OSError("Mocked disk error")
            result = check_disk_space_available(tmp_path)
            assert result is False

    def test_works_with_string_path(self, tmp_path: Path) -> None:
        """Test that string paths work."""
        result = check_disk_space_available(str(tmp_path), min_bytes=1)
        assert result is True


class TestEnsureDiskSpace:
    """Tests for ensure_disk_space()."""

    def test_succeeds_with_reasonable_threshold(self, tmp_path: Path) -> None:
        """Test succeeds when sufficient space exists."""
        result = ensure_disk_space(tmp_path, min_bytes=1)

        assert result is None

    def test_raises_disk_space_error_when_insufficient(self, tmp_path: Path) -> None:
        """Test raises DiskSpaceError when threshold not met."""
        impossible_bytes = 100 * 1024**5  # 100 petabytes
        with pytest.raises(DiskSpaceError) as exc_info:
            ensure_disk_space(tmp_path, min_bytes=impossible_bytes, operation="test")

        error = exc_info.value
        assert "Insufficient disk space" in str(error)
        assert error.details["operation"] == "test"
        assert error.details["path"] == str(tmp_path)
        assert "available_bytes" in error.details
        assert "required_bytes" in error.details

    def test_raises_on_disk_check_failure(self, tmp_path: Path) -> None:
        """Test raises DiskSpaceError when disk check fails."""
        with patch("app.utils.disk_utils.get_available_disk_space") as mock:
            mock.side_effect = OSError("Mocked disk error")
            with pytest.raises(DiskSpaceError) as exc_info:
                ensure_disk_space(tmp_path, operation="test")

            error = exc_info.value
            assert "Cannot verify disk space" in str(error)

    def test_includes_operation_in_error_message(self, tmp_path: Path) -> None:
        """Test that operation name is included in error."""
        with pytest.raises(DiskSpaceError) as exc_info:
            ensure_disk_space(
                tmp_path,
                min_bytes=100 * 1024**5,
                operation="store game",
            )
        assert "store game" in str(exc_info.value)

    def test_uses_default_operation_name(self, tmp_path: Path) -> None:
        """Test default operation name is 'write'."""
        with pytest.raises(DiskSpaceError) as exc_info:
            ensure_disk_space(tmp_path, min_bytes=100 * 1024**5)
        assert "write" in str(exc_info.value)


class TestDiskSpaceErrorDetails:
    """Tests for DiskSpaceError context/details."""

    def test_error_has_path_context(self, tmp_path: Path) -> None:
        """Test error includes path in details."""
        try:
            ensure_disk_space(tmp_path, min_bytes=100 * 1024**5)
        except DiskSpaceError as e:
            assert "path" in e.details
            assert e.details["path"] == str(tmp_path)

    def test_error_has_mb_values(self, tmp_path: Path) -> None:
        """Test error includes MB values for readability."""
        try:
            ensure_disk_space(tmp_path, min_bytes=100 * 1024**5)
        except DiskSpaceError as e:
            assert "available_mb" in e.details
            assert "required_mb" in e.details
            assert isinstance(e.details["available_mb"], float)
            assert isinstance(e.details["required_mb"], float)

    def test_error_is_retryable(self) -> None:
        """Test that DiskSpaceError inherits retryable from ResourceError."""
        from app.errors import DiskSpaceError, ResourceError

        assert issubclass(DiskSpaceError, ResourceError)
        # DiskError (parent of DiskSpaceError) inherits retryable=True from ResourceError


class TestIntegrationWithGameReplay:
    """Test disk space checks in game_replay.py context."""

    def test_game_replay_imports_disk_utils(self) -> None:
        """Test that game_replay.py correctly imports ensure_disk_space."""
        from app.db import game_replay

        assert hasattr(game_replay, "ensure_disk_space")

    def test_store_methods_have_disk_check(self) -> None:
        """Test that store methods reference ensure_disk_space."""
        from app.db.game_replay import GameReplayDB

        with tempfile.TemporaryDirectory() as tmpdir:
            db = GameReplayDB(str(Path(tmpdir) / "test.db"))

            # Check bytecode for ensure_disk_space calls
            store_move_code = db._store_move_conn.__code__
            store_snapshot_code = db._store_snapshot_conn.__code__
            store_game_code = db.store_game.__code__

            assert "ensure_disk_space" in str(store_move_code.co_names)
            assert "ensure_disk_space" in str(store_snapshot_code.co_names)
            assert "ensure_disk_space" in str(store_game_code.co_names)


class TestMockedDiskSpace:
    """Tests with mocked disk space for edge cases."""

    def test_check_returns_false_when_space_below_threshold(
        self, tmp_path: Path
    ) -> None:
        """Test check returns False when available < min_bytes."""
        with patch(
            "app.utils.disk_utils.get_available_disk_space", return_value=50 * 1024**2
        ):  # 50 MB
            result = check_disk_space_available(
                tmp_path, min_bytes=100 * 1024**2
            )  # 100 MB
            assert result is False

    def test_ensure_raises_when_space_below_threshold(self, tmp_path: Path) -> None:
        """Test ensure raises when available < min_bytes."""
        with patch(
            "app.utils.disk_utils.get_available_disk_space", return_value=50 * 1024**2
        ):  # 50 MB
            with pytest.raises(DiskSpaceError) as exc_info:
                ensure_disk_space(tmp_path, min_bytes=100 * 1024**2)  # 100 MB

            error = exc_info.value
            assert error.details["available_bytes"] == 50 * 1024**2
            assert error.details["required_bytes"] == 100 * 1024**2


class TestSymlinksAndMinBytesValidation:
    """Regressions for broken/cyclic symlinks and invalid min_bytes thresholds."""

    def test_broken_symlink_checks_target_parent_not_link_parent(self, tmp_path: Path) -> None:
        """get_available_disk_space must inspect the symlink target's parent filesystem."""
        link_dir = tmp_path / "links"
        mount_dir = tmp_path / "target_mount"
        link_dir.mkdir()
        mount_dir.mkdir()

        broken = link_dir / "games.db"
        broken.symlink_to(mount_dir / "future" / "games.db")

        checked: list[Path] = []

        def fake_statvfs(path):
            checked.append(Path(path))
            return type("StatVFS", (), {"f_bavail": 100, "f_frsize": 4096})()

        with patch("app.utils.disk_utils.os.statvfs", side_effect=fake_statvfs):
            avail = get_available_disk_space(broken)

        assert avail == 100 * 4096
        assert checked == [mount_dir.resolve()]

    def test_cyclic_symlink_raises_oserror_instead_of_checking_parent(self, tmp_path: Path) -> None:
        """Cyclic symlinks must surface OSError (ELOOP) instead of silently checking parent dir."""
        a = tmp_path / "a.db"
        b = tmp_path / "b.db"
        a.symlink_to(b)
        b.symlink_to(a)

        with pytest.raises(OSError):
            get_available_disk_space(a)

        assert check_disk_space_available(a, min_bytes=1) is False
        with pytest.raises(DiskSpaceError, match="Cannot verify disk space"):
            ensure_disk_space(a, min_bytes=1, operation="store game")

    @pytest.mark.parametrize("bad_min_bytes", [-1, float("nan"), float("inf"), float("-inf"), True, False])
    def test_invalid_min_bytes_raises_value_error(self, tmp_path: Path, bad_min_bytes) -> None:
        """NaN, infinite, negative, and boolean min_bytes must not silently bypass disk checks."""
        with patch("app.utils.disk_utils.get_available_disk_space", return_value=0):
            with pytest.raises(ValueError, match="min_bytes"):
                check_disk_space_available(tmp_path, min_bytes=bad_min_bytes)
            with pytest.raises(ValueError, match="min_bytes"):
                ensure_disk_space(tmp_path, min_bytes=bad_min_bytes)
