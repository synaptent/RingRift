"""Tests for file operation utilities."""

import os
import stat
import tempfile
from pathlib import Path

import pytest

from app.utils import file_utils
from app.utils.file_utils import (
    atomic_copy_file,
    atomic_output_path,
    atomic_write,
    backup_file,
    ensure_file_dir,
    file_exists,
    get_file_mtime,
    get_file_size,
    read_bytes_safe,
    read_safe,
    remove_safe,
    write_atomic,
)


class TestAtomicWriteMode:
    """atomic_write must not leave files with mkstemp's 0600 mode."""

    @staticmethod
    def _mode(path):
        return stat.S_IMODE(os.stat(path).st_mode)

    @pytest.mark.parametrize("mode", ["w", "wb"])
    @pytest.mark.parametrize("umask", [0o022, 0o077])
    def test_new_file_gets_umask_default(self, tmp_path, mode, umask):
        old = os.umask(umask)
        try:
            file_path = tmp_path / "new.dat"
            with atomic_write(file_path, mode=mode) as f:
                f.write("x" if mode == "w" else b"x")
            assert self._mode(file_path) == 0o666 & ~umask
            # umask must be unchanged afterwards
            assert os.umask(umask) == umask
        finally:
            os.umask(old)

    def test_fchmod_failure_leaks_no_fd_or_tmp(self, tmp_path, monkeypatch):
        def fds():
            return set(os.listdir("/dev/fd"))

        def boom(fd, mode):
            raise OSError("fchmod failed")

        monkeypatch.setattr(os, "fchmod", boom)
        target = tmp_path / "f.txt"
        target.write_text("original")
        before = fds()
        with pytest.raises(OSError), atomic_write(tmp_path / "f.txt") as f:
            f.write("x")
        assert fds() == before
        assert list(tmp_path.iterdir()) == [target]
        assert target.read_text() == "original"

    @pytest.mark.parametrize("mode", ["w", "wb"])
    @pytest.mark.parametrize("existing", [0o644, 0o640])
    def test_replace_keeps_existing_mode(self, tmp_path, mode, existing):
        old = os.umask(0o077)
        try:
            file_path = tmp_path / "old.dat"
            file_path.write_text("old")
            os.chmod(file_path, existing)
            with atomic_write(file_path, mode=mode) as f:
                f.write("new" if mode == "w" else b"new")
            assert self._mode(file_path) == existing
            assert file_path.read_bytes() == b"new"
        finally:
            os.umask(old)


class TestAtomicWrite:
    """Tests for atomic_write context manager."""

    def test_basic_write(self, tmp_path):
        file_path = tmp_path / "test.txt"
        with atomic_write(file_path) as f:
            f.write("hello world")

        assert file_path.exists()
        assert file_path.read_text() == "hello world"

    def test_binary_write(self, tmp_path):
        file_path = tmp_path / "test.bin"
        with atomic_write(file_path, mode="wb") as f:
            f.write(b"\x00\x01\x02")

        assert file_path.read_bytes() == b"\x00\x01\x02"

    def test_creates_parent_dirs(self, tmp_path):
        file_path = tmp_path / "nested" / "dir" / "test.txt"
        with atomic_write(file_path) as f:
            f.write("content")

        assert file_path.exists()
        assert file_path.read_text() == "content"

    def test_no_partial_write_on_error(self, tmp_path):
        file_path = tmp_path / "test.txt"
        file_path.write_text("original")

        with pytest.raises(ValueError), atomic_write(file_path) as f:
            f.write("new content")
            raise ValueError("simulated error")

        # Original file should be unchanged
        assert file_path.read_text() == "original"

    def test_cleans_up_temp_file_on_error(self, tmp_path):
        file_path = tmp_path / "test.txt"

        with pytest.raises(ValueError), atomic_write(file_path) as f:
            f.write("content")
            raise ValueError("simulated error")

        # No temp files should remain
        temp_files = list(tmp_path.glob(".*test.txt*.tmp"))
        assert temp_files == []

    def test_cleans_up_temp_file_on_non_os_error(self, tmp_path):
        import json

        file_path = tmp_path / "test.json"
        file_path.write_text("original")

        with pytest.raises(TypeError), atomic_write(file_path) as f:
            json.dump({1: object()}, f)

        assert file_path.read_text() == "original"
        assert list(tmp_path.glob(".test.json.*.tmp")) == []


class TestWriteAtomic:
    """Tests for write_atomic convenience function."""

    def test_write_string(self, tmp_path):
        file_path = tmp_path / "test.txt"
        write_atomic(file_path, "hello world")
        assert file_path.read_text() == "hello world"

    def test_write_bytes(self, tmp_path):
        file_path = tmp_path / "test.bin"
        write_atomic(file_path, b"\x00\x01\x02")
        assert file_path.read_bytes() == b"\x00\x01\x02"


class TestReadSafe:
    """Tests for read_safe function."""

    def test_read_existing_file(self, tmp_path):
        file_path = tmp_path / "test.txt"
        file_path.write_text("hello")
        assert read_safe(file_path) == "hello"

    def test_nonexistent_file_returns_default(self, tmp_path):
        file_path = tmp_path / "nonexistent.txt"
        assert read_safe(file_path, default="default") == "default"

    def test_nonexistent_file_returns_none(self, tmp_path):
        file_path = tmp_path / "nonexistent.txt"
        assert read_safe(file_path) is None

    def test_encoding(self, tmp_path):
        file_path = tmp_path / "test.txt"
        expected = "h\u00e9llo"
        file_path.write_text(expected, encoding="utf-8")
        assert read_safe(file_path, encoding="utf-8") == expected


class TestReadBytesSafe:
    """Tests for read_bytes_safe function."""

    def test_read_existing_file(self, tmp_path):
        file_path = tmp_path / "test.bin"
        file_path.write_bytes(b"\x00\x01\x02")
        assert read_bytes_safe(file_path) == b"\x00\x01\x02"

    def test_nonexistent_file_returns_default(self, tmp_path):
        file_path = tmp_path / "nonexistent.bin"
        assert read_bytes_safe(file_path, default=b"default") == b"default"


class TestFileExists:
    """Tests for file_exists function."""

    def test_existing_file(self, tmp_path):
        file_path = tmp_path / "test.txt"
        file_path.touch()
        assert file_exists(file_path) is True

    def test_nonexistent_file(self, tmp_path):
        file_path = tmp_path / "nonexistent.txt"
        assert file_exists(file_path) is False

    def test_directory_returns_false(self, tmp_path):
        # tmp_path is a directory, should return False
        assert file_exists(tmp_path) is False


class TestEnsureFileDir:
    """Tests for ensure_file_dir function."""

    def test_creates_parent_dirs(self, tmp_path):
        file_path = tmp_path / "a" / "b" / "c" / "file.txt"
        result = ensure_file_dir(file_path)

        assert result == file_path
        assert file_path.parent.exists()

    def test_existing_dir(self, tmp_path):
        file_path = tmp_path / "file.txt"
        result = ensure_file_dir(file_path)
        assert result == file_path


class TestBackupFile:
    """Tests for backup_file function."""

    def test_creates_backup(self, tmp_path):
        file_path = tmp_path / "test.txt"
        file_path.write_text("original")

        backup_path = backup_file(file_path)

        assert backup_path == file_path.with_suffix(".txt.bak")
        assert backup_path.exists()
        assert backup_path.read_text() == "original"

    def test_custom_suffix(self, tmp_path):
        file_path = tmp_path / "test.txt"
        file_path.write_text("original")

        backup_path = backup_file(file_path, suffix=".backup")

        assert backup_path.suffix == ".backup"
        assert backup_path.read_text() == "original"

    def test_nonexistent_file_returns_none(self, tmp_path):
        file_path = tmp_path / "nonexistent.txt"
        assert backup_file(file_path) is None

    def test_overwrite_existing_backup(self, tmp_path):
        file_path = tmp_path / "test.txt"
        file_path.write_text("original")
        backup_path = file_path.with_suffix(".txt.bak")
        backup_path.write_text("old backup")

        result = backup_file(file_path, overwrite=True)

        assert result.read_text() == "original"

    def test_no_overwrite_preserves_backup(self, tmp_path):
        file_path = tmp_path / "test.txt"
        file_path.write_text("original")
        backup_path = file_path.with_suffix(".txt.bak")
        backup_path.write_text("old backup")

        result = backup_file(file_path, overwrite=False)

        assert result.read_text() == "old backup"


class TestRemoveSafe:
    """Tests for remove_safe function."""

    def test_removes_existing_file(self, tmp_path):
        file_path = tmp_path / "test.txt"
        file_path.touch()

        result = remove_safe(file_path)

        assert result is True
        assert not file_path.exists()

    def test_nonexistent_file_returns_false(self, tmp_path):
        file_path = tmp_path / "nonexistent.txt"
        result = remove_safe(file_path)
        assert result is False


class TestGetFileSize:
    """Tests for get_file_size function."""

    def test_existing_file(self, tmp_path):
        file_path = tmp_path / "test.txt"
        file_path.write_text("hello")  # 5 bytes
        assert get_file_size(file_path) == 5

    def test_nonexistent_file(self, tmp_path):
        file_path = tmp_path / "nonexistent.txt"
        assert get_file_size(file_path) == 0

    def test_empty_file(self, tmp_path):
        file_path = tmp_path / "empty.txt"
        file_path.touch()
        assert get_file_size(file_path) == 0


class TestGetFileMtime:
    """Tests for get_file_mtime function."""

    def test_existing_file(self, tmp_path):
        file_path = tmp_path / "test.txt"
        file_path.touch()
        mtime = get_file_mtime(file_path)
        assert mtime > 0

    def test_nonexistent_file(self, tmp_path):
        file_path = tmp_path / "nonexistent.txt"
        assert get_file_mtime(file_path) == 0.0


class TestFileUtilsSafetyRegressions:
    """Regressions for symlinks, unreadable parents, temp suffixes, and atomic backups."""

    def test_atomic_write_replaces_cyclic_symlink_and_preserves_linked_target_mode(
        self, tmp_path: Path
    ) -> None:
        loop_a = tmp_path / "loop_a.txt"
        loop_b = tmp_path / "loop_b.txt"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)

        write_atomic(loop_a, "fresh")
        assert not loop_a.is_symlink()
        assert loop_a.read_text() == "fresh"

        secret = tmp_path / "secret_target.txt"
        secret.write_text("keep")
        os.chmod(secret, 0o600)
        link = tmp_path / "target_link.txt"
        link.symlink_to(secret)
        old_umask = os.umask(0o022)
        try:
            write_atomic(link, "replaced")
        finally:
            os.umask(old_umask)
        assert not link.is_symlink()
        assert link.read_text() == "replaced"
        assert stat.S_IMODE(link.stat().st_mode) == 0o600
        assert secret.read_text() == "keep"

    def test_atomic_copy_file_keeps_symlink_pointing_to_source_as_noop(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "src.txt"
        src.write_text("v1")
        dst_link = tmp_path / "alias.txt"
        dst_link.symlink_to(src)

        atomic_copy_file(src, dst_link, sync=False)
        assert dst_link.is_symlink()
        assert dst_link.resolve() == src.resolve()

    def test_atomic_output_path_supports_empty_and_non_dot_suffix_and_rejects_separators(
        self, tmp_path: Path
    ) -> None:
        empty_suffix_target = tmp_path / "model.pth"
        with atomic_output_path(empty_suffix_target, temp_suffix="") as staged:
            assert staged.name == "model.pth"
            staged.write_text("weights")
        assert empty_suffix_target.read_text() == "weights"

        target = tmp_path / "README"
        with atomic_output_path(target, temp_suffix="_tmp") as staged:
            assert staged.name == "README_tmp"
            staged.write_text("ok")
        assert target.read_text() == "ok"

        for bad_suffix in ("a/b", "../escape"):
            with (
                pytest.raises(ValueError, match="temp_suffix"),
                atomic_output_path(target, temp_suffix=bad_suffix),
            ):
                pass

    def test_read_safe_read_bytes_safe_and_file_exists_handle_permission_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "secret.txt"
        target.write_text("hidden")

        # Portable check (works even if tests run as root): stat raising PermissionError.
        def _deny_stat(self, *args, **kwargs):
            raise PermissionError("permission denied")

        def _deny_open(self, *args, **kwargs):
            raise PermissionError("permission denied")

        monkeypatch.setattr(Path, "stat", _deny_stat)
        monkeypatch.setattr(Path, "open", _deny_open)
        assert read_safe(target, default="fallback") == "fallback"
        assert read_bytes_safe(target, default=b"fallback") == b"fallback"
        assert file_exists(target) is False

    def test_backup_file_is_atomic_symlink_safe_and_validates_suffix_and_dirs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        src = tmp_path / "data.txt"
        src.write_text("fresh-content")
        victim = tmp_path / "victim.txt"
        victim.write_text("do-not-overwrite")
        bak_link = tmp_path / "data.txt.bak"
        bak_link.symlink_to(victim)

        result = backup_file(src, overwrite=True)
        assert result == bak_link
        assert not bak_link.is_symlink()
        assert bak_link.read_text() == "fresh-content"
        assert victim.read_text() == "do-not-overwrite"

        # Non-dot suffix on a file without an extension
        no_ext = tmp_path / "README"
        no_ext.write_text("readme-body")
        no_ext_bak = backup_file(no_ext, suffix="_bak")
        assert no_ext_bak == tmp_path / "README_bak"
        assert no_ext_bak.read_text() == "readme-body"

        # overwrite=False preserves an existing dangling symlink
        dangling_src = tmp_path / "dangling.txt"
        dangling_src.write_text("hello")
        dangling_bak = tmp_path / "dangling.txt.bak"
        dangling_bak.symlink_to(tmp_path / "missing_target.txt")
        assert backup_file(dangling_src, overwrite=False) == dangling_bak
        assert dangling_bak.is_symlink()

        # Invalid suffixes and directory targets/sources
        for bad_suffix in ("", "a/b", "../evil"):
            with pytest.raises(ValueError, match="suffix"):
                backup_file(src, suffix=bad_suffix)
        with pytest.raises(IsADirectoryError):
            backup_file(tmp_path)
        dir_bak_src = tmp_path / "dirbak.txt"
        dir_bak_src.write_text("body")
        (tmp_path / "dirbak.txt.bak").mkdir()
        with pytest.raises(IsADirectoryError):
            backup_file(dir_bak_src)

        # Atomic replace failure leaves prior backup untouched
        atomic_src = tmp_path / "atomic.txt"
        atomic_src.write_text("v2")
        atomic_bak = tmp_path / "atomic.txt.bak"
        atomic_bak.write_text("v1")
        monkeypatch.setattr(
            file_utils.os,
            "replace",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")),
        )
        with pytest.raises(OSError, match="disk full"):
            backup_file(atomic_src, overwrite=True)
        assert atomic_bak.read_text() == "v1"
