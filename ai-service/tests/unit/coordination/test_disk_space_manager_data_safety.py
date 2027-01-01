"""Data-loss prevention regression tests for app.coordination.disk_space_manager_daemon."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

from app.coordination.disk_space_manager_daemon import (
    DiskSpaceConfig,
    DiskSpaceManagerDaemon,
)


def _make_daemon(tmp_path: Path) -> DiskSpaceManagerDaemon:
    daemon = DiskSpaceManagerDaemon(DiskSpaceConfig(min_checkpoints_per_config=1))
    daemon._root_path = tmp_path
    return daemon


def test_verify_in_s3_rejects_truncated_or_mismatched_remote_object(tmp_path: Path) -> None:
    """_verify_in_s3 must compare ContentLength to local file size before allowing deletion."""
    daemon = _make_daemon(tmp_path)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    local_model = models_dir / "old_model_hex8_2p.pth"
    local_model.write_bytes(b"x" * 4096)

    # S3 has a truncated 128-byte object under the same key -> must return False!
    truncated_resp = subprocess.CompletedProcess(
        args=["aws"],
        returncode=0,
        stdout=json.dumps({"ContentLength": 128}),
        stderr="",
    )
    with (
        patch("app.coordination.disk_space_manager_daemon.s3_enabled", return_value=True),
        patch("subprocess.run", return_value=truncated_resp),
    ):
        assert daemon._verify_in_s3(str(local_model)) is False
        assert daemon._cleanup_s3_backed_files() == 0
    assert local_model.exists()

    # Exact matching ContentLength -> allowed to return True.
    matching_resp = subprocess.CompletedProcess(
        args=["aws"],
        returncode=0,
        stdout=json.dumps({"ContentLength": 4096}),
        stderr="",
    )
    with (
        patch("app.coordination.disk_space_manager_daemon.s3_enabled", return_value=True),
        patch("subprocess.run", return_value=matching_resp),
    ):
        assert daemon._verify_in_s3(str(local_model)) is True


def test_cleanup_expired_candidates_separates_player_counts_without_hash_suffix(
    tmp_path: Path,
) -> None:
    """candidate_hex8_2p.pth / 3p / 4p must not collapse into a single 'hex8' bucket."""
    daemon = _make_daemon(tmp_path)
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    now = time.time()
    # candidate_hex8_4p.pth is the ONLY hex8_4p candidate and candidate_hex8_3p.pth
    # is the ONLY hex8_3p candidate. With naive parts[1:-1], all 3-part candidate_hex8_*
    # filenames collapse into bucket "hex8" (6 > 5) and delete candidate_hex8_4p.pth!
    files = [
        models_dir / "candidate_hex8_2p.pth",
        models_dir / "candidate_hex8_v1.pth",
        models_dir / "candidate_hex8_v2.pth",
        models_dir / "candidate_hex8_v3.pth",
        models_dir / "candidate_hex8_3p.pth",
        models_dir / "candidate_hex8_4p.pth",
    ]
    for i, path in enumerate(files):
        path.write_bytes(b"weights" * 100)
        os.utime(path, (now - i * 100, now - i * 100))

    daemon._cleanup_expired_candidates()

    assert (models_dir / "candidate_hex8_3p.pth").exists()
    assert (models_dir / "candidate_hex8_4p.pth").exists()
    assert (models_dir / "candidate_hex8_2p.pth").exists()


def test_cleanup_preserves_targets_of_active_canonical_and_best_symlinks(tmp_path: Path) -> None:
    """Cleanup must never delete a candidate or checkpoint targeted by canonical_*/ringrift_best_*."""
    daemon = _make_daemon(tmp_path)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    checkpoints_dir = tmp_path / "checkpoints"
    checkpoints_dir.mkdir()

    # Expired (>7d old) candidate targeted by ringrift_best_hex8_2p.pth symlink
    active_candidate = models_dir / "candidate_hex8_2p_live.pth"
    active_candidate.write_bytes(b"live-production-weights")
    old_ts = time.time() - (14 * 86400)
    os.utime(active_candidate, (old_ts, old_ts))
    best_link = models_dir / "ringrift_best_hex8_2p.pth"
    best_link.symlink_to(active_candidate.name)

    # Old checkpoint targeted by canonical_square8_2p.pth symlink
    active_ckpt = checkpoints_dir / "square8_2p_epoch1.pth"
    active_ckpt.write_bytes(b"active-checkpoint-weights")
    os.utime(active_ckpt, (old_ts, old_ts))
    newer_ckpt = checkpoints_dir / "square8_2p_epoch2.pth"
    newer_ckpt.write_bytes(b"newer-checkpoint-weights")
    canonical_link = models_dir / "canonical_square8_2p.pth"
    canonical_link.symlink_to(active_ckpt)

    daemon._cleanup_expired_candidates()
    daemon._cleanup_old_checkpoints()

    assert active_candidate.exists()
    assert best_link.exists() and best_link.resolve() == active_candidate.resolve()
    assert active_ckpt.exists()
    assert canonical_link.exists() and canonical_link.resolve() == active_ckpt.resolve()


def test_s3_backed_cleanup_preserves_active_symlink_target(tmp_path: Path) -> None:
    """S3-backed cleanup must never delete a non-canonical file targeted by ringrift_best_*."""
    daemon = _make_daemon(tmp_path)
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    target_model = models_dir / "promoted_v5_hex8_2p.pth"
    target_model.write_bytes(b"m" * 2048)
    best_link = models_dir / "ringrift_best_hex8_2p.pth"
    best_link.symlink_to(target_model.name)

    matching_resp = subprocess.CompletedProcess(
        args=["aws"],
        returncode=0,
        stdout=json.dumps({"ContentLength": 2048}),
        stderr="",
    )
    with (
        patch("app.coordination.disk_space_manager_daemon.s3_enabled", return_value=True),
        patch("subprocess.run", return_value=matching_resp),
    ):
        daemon._cleanup_s3_backed_files()

    assert target_model.exists()
    assert best_link.exists()
