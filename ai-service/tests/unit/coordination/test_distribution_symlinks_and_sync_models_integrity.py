"""Regression tests for atomic model symlinks and safe temp staging in distribution/sync_models."""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import app.coordination.unified_distribution_daemon as dist_mod
import app.utils.torch_utils  # pre-import before only_inside filesystem sandbox
import scripts.sync_models as sync_models
from app.coordination.unified_distribution_daemon import (
    DistributionConfig,
    UnifiedDistributionDaemon,
)
from tests.fixtures.only_inside import only_inside


@pytest.fixture
def sandbox_filesystem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    only_inside(tmp_path, monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


class TestAtomicModelSymlinks:
    """Tests for atomic local and remote ringrift_best_* symlink swaps."""

    @pytest.mark.asyncio
    async def test_local_create_model_symlinks_swaps_atomically_without_unlink_gap(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sandbox_filesystem: None
    ) -> None:
        """Updating an existing ringrift_best_*.pth symlink must never unlink it before os.replace."""
        models_dir = tmp_path / "models"
        models_dir.mkdir(parents=True)
        old_target = models_dir / "canonical_hex8_2p_old.pth"
        new_target = models_dir / "canonical_hex8_2p.pth"
        old_target.write_bytes(b"old")
        new_target.write_bytes(b"new")
        live_link = models_dir / "ringrift_best_hex8_2p.pth"
        live_link.symlink_to(old_target.name)

        monkeypatch.setattr(dist_mod, "ROOT", tmp_path)
        daemon = UnifiedDistributionDaemon(DistributionConfig(models_dir="models"))

        # Spy on Path.symlink_to: if live_link was unlinked beforehand, live_link.is_symlink() is False!
        link_present_during_symlink_create: list[bool] = []
        real_symlink_to = Path.symlink_to

        def spy_symlink_to(self_path: Path, target: Any, target_is_directory: bool = False) -> None:
            link_present_during_symlink_create.append(live_link.is_symlink())
            real_symlink_to(self_path, target, target_is_directory=target_is_directory)

        monkeypatch.setattr(Path, "symlink_to", spy_symlink_to)

        await daemon._create_model_symlinks([new_target])

        assert link_present_during_symlink_create == [True], (
            "Existing live symlink must stay intact while staging the replacement symlink"
        )
        assert live_link.is_symlink()
        assert os.readlink(live_link) == new_target.name
        assert [p.name for p in models_dir.iterdir() if p.name.endswith(".tmp")] == []

    @pytest.mark.asyncio
    async def test_local_create_model_symlinks_preserves_existing_link_on_replace_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sandbox_filesystem: None
    ) -> None:
        """If symlink replacement fails, the previous live symlink stays intact and no temp link leaks."""
        models_dir = tmp_path / "models"
        models_dir.mkdir(parents=True)
        new_target = models_dir / "canonical_hex8_2p.pth"
        new_target.write_bytes(b"new")
        live_link = models_dir / "ringrift_best_hex8_2p.pth"
        live_link.symlink_to("canonical_hex8_2p_old.pth")

        monkeypatch.setattr(dist_mod, "ROOT", tmp_path)
        daemon = UnifiedDistributionDaemon(DistributionConfig(models_dir="models"))

        monkeypatch.setattr(os, "replace", MagicMock(side_effect=OSError("simulated replace error")))

        await daemon._create_model_symlinks([new_target])

        assert live_link.is_symlink()
        assert os.readlink(live_link) == "canonical_hex8_2p_old.pth"
        assert [p.name for p in models_dir.iterdir() if p.name.endswith(".tmp")] == []

    @pytest.mark.asyncio
    async def test_remote_create_symlinks_uses_atomic_swap_and_quotes_paths(
        self, tmp_path: Path
    ) -> None:
        """_create_remote_symlinks must not rm -f the live symlink and must work under real /bin/sh."""
        remote_root = tmp_path / "dir with spaces"
        models_dir = remote_root / "models"
        models_dir.mkdir(parents=True)
        canonical = models_dir / "canonical_hex8_2p.pth"
        canonical.write_bytes(b"weights")
        live_link = models_dir / "ringrift_best_hex8_2p.pth"
        live_link.symlink_to("old_canonical.pth")

        daemon = UnifiedDistributionDaemon(DistributionConfig())
        captured_cmds: list[str] = []

        async def fake_run_async(cmd: str, timeout: float = 30.0) -> Any:
            captured_cmds.append(cmd)
            proc = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, text=True)
            return SimpleNamespace(success=proc.returncode == 0, stdout=proc.stdout, stderr=proc.stderr)

        fake_client = MagicMock(run_async=AsyncMock(side_effect=fake_run_async))

        with (
            patch.object(daemon, "_discover_remote_path", new=AsyncMock(return_value=str(remote_root))),
            patch("app.core.ssh.get_ssh_client", return_value=fake_client),
        ):
            await daemon._create_remote_symlinks([canonical], ["node-1"])

        assert len(captured_cmds) == 1
        cmd = captured_cmds[0]
        assert "rm -f ringrift_best_hex8_2p.pth" not in cmd
        assert "mv -f" in cmd
        assert live_link.is_symlink()
        assert os.readlink(live_link) == "canonical_hex8_2p.pth"
        assert [p.name for p in models_dir.iterdir() if p.name.endswith(".tmp")] == []


class TestSyncModelsStagingIntegrity:
    """Tests for unique temp staging, fsync/mode preservation, BaseException cleanup, and cull manifest isolation."""

    def test_collect_model_uses_unique_temp_fsync_mode_and_cleans_on_base_exception(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sandbox_filesystem: None
    ) -> None:
        """collect_model_from_host must avoid shared .pth.tmp, fsync, preserve mode, and clean up on BaseException."""
        models_dir = tmp_path / "models"
        models_dir.mkdir(parents=True)
        existing = models_dir / "canonical_hex8_2p.pth"
        existing.write_bytes(b"old-weights")
        os.chmod(existing, 0o640)

        monkeypatch.setattr(sync_models, "LOCAL_MODELS_DIR", models_dir)
        monkeypatch.setattr(sync_models, "HAS_STORAGE_PROVIDER", False)
        monkeypatch.setattr(sync_models, "HAS_BANDWIDTH_MANAGER", False)
        monkeypatch.setattr(sync_models, "check_disk_usage", lambda: (True, 10.0))
        monkeypatch.setattr(sync_models, "acquire_sync_lock", lambda *_a, **_kw: True)
        monkeypatch.setattr(sync_models, "release_sync_lock", lambda *_a, **_kw: None)

        host = SimpleNamespace(name="node-1", work_directory="/remote")

        # 1. Success path: unique temp path, fsync called, existing 0640 mode preserved
        seen_temp_paths: list[Path] = []
        fsync_calls: list[int] = []
        real_fsync = os.fsync

        def tracking_fsync(fd: int) -> None:
            fsync_calls.append(fd)
            real_fsync(fd)

        class _OkExecutor:
            def __init__(self, _host: Any) -> None:
                pass

            def scp_from(self, _remote: str, local_dst: str, timeout: int = 300) -> Any:
                p = Path(local_dst)
                seen_temp_paths.append(p)
                p.write_bytes(b"new-weights")
                return SimpleNamespace(returncode=0, stderr="")

        monkeypatch.setattr(sync_models, "SSHExecutor", _OkExecutor)
        monkeypatch.setattr(os, "fsync", tracking_fsync)

        with patch("app.utils.torch_utils.safe_load_checkpoint", return_value={"ok": 1}):
            ok, _msg = sync_models.collect_model_from_host(host, "canonical_hex8_2p.pth")

        assert ok is True
        assert len(seen_temp_paths) == 1
        assert seen_temp_paths[0] != models_dir / "canonical_hex8_2p.pth.tmp"
        assert fsync_calls, "Expected os.fsync() before replacing local model"
        assert existing.read_bytes() == b"new-weights"
        assert stat.S_IMODE(existing.stat().st_mode) == 0o640

        # 2. BaseException (KeyboardInterrupt) during validation must still unlink temp file
        leaked_temps: list[Path] = []

        class _InterruptExecutor:
            def __init__(self, _host: Any) -> None:
                pass

            def scp_from(self, _remote: str, local_dst: str, timeout: int = 300) -> Any:
                p = Path(local_dst)
                leaked_temps.append(p)
                p.write_bytes(b"interrupted-weights")
                return SimpleNamespace(returncode=0, stderr="")

        monkeypatch.setattr(sync_models, "SSHExecutor", _InterruptExecutor)

        with (
            patch("app.utils.torch_utils.safe_load_checkpoint", side_effect=KeyboardInterrupt()),
            pytest.raises(KeyboardInterrupt),
        ):
            sync_models.collect_model_from_host(host, "canonical_hex8_2p.pth")

        assert len(leaked_temps) == 1
        assert not leaked_temps[0].exists()
        assert existing.read_bytes() == b"new-weights"

    def test_load_cluster_cull_manifests_uses_private_tempdir_and_cleans_on_bad_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sandbox_filesystem: None
    ) -> None:
        """load_cluster_cull_manifests must not use /tmp/cull_manifest_{host}.json and must clean up on bad JSON."""
        monkeypatch.setattr(sync_models, "LOCAL_MODELS_DIR", tmp_path / "models")
        captured_paths: list[Path] = []

        class _FakeExecutor:
            def scp_from(self, _remote: str, local_dst: str, host: Any = None, timeout: int = 10) -> Any:
                p = Path(local_dst)
                captured_paths.append(p)
                if host.name == "bad-json-node":
                    p.write_text("{not valid json", encoding="utf-8")
                else:
                    p.write_text('{"archived_ids": ["m1", "m2"]}', encoding="utf-8")
                return SimpleNamespace(returncode=0, stderr="")

        monkeypatch.setattr(sync_models, "get_ssh_executor", lambda: _FakeExecutor())

        hosts = {
            "bad-json-node": SimpleNamespace(name="bad-json-node", work_dir="/remote"),
            "good-node": SimpleNamespace(name="good-node", work_dir="/remote"),
        }

        culled = sync_models.load_cluster_cull_manifests(hosts)

        assert culled == {"m1", "m2"}
        assert len(captured_paths) == 2
        for p in captured_paths:
            assert not str(p).startswith("/tmp/cull_manifest_")
            assert not p.exists()
