"""Tests for atomic inference symlink replacement and atomic backup/canonical
staging with fsync and permission preservation in PromotionController.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from unittest.mock import patch

from app.training.promotion_controller import (
    PromotionController,
    PromotionDecision,
    PromotionType,
)


def _make_decision(model_id: str, model_path: Path | None = None) -> PromotionDecision:
    return PromotionDecision(
        model_id=model_id,
        promotion_type=PromotionType.PRODUCTION,
        should_promote=True,
        reason="test promotion",
        model_path=str(model_path) if model_path is not None else None,
    )


def test_create_inference_symlinks_swaps_atomically_without_unlinking_live_symlink(
    tmp_path: Path,
) -> None:
    fake_file = tmp_path / "app" / "training" / "promotion_controller.py"
    fake_file.parent.mkdir(parents=True)
    fake_file.write_text("# stub\n")

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    canonical = models_dir / "canonical_hex8_2p.pth"
    canonical.write_bytes(b"canonical-weights")
    live_link = models_dir / "ringrift_best_hex8_2p.pth"
    live_link.symlink_to("older_canonical_hex8_2p.pth")

    controller = PromotionController()
    decision = _make_decision("hex8_2p")

    unlinked_live: list[Path] = []
    real_unlink = Path.unlink

    def track_unlink(self: Path, *args, **kwargs):
        if self.resolve(strict=False) == live_link.resolve(strict=False) or self == live_link:
            unlinked_live.append(self)
        return real_unlink(self, *args, **kwargs)

    # 1. On os.replace failure, existing live symlink must remain intact and no temp link leaked
    with (
        patch("app.training.promotion_controller.__file__", str(fake_file)),
        patch.object(Path, "unlink", track_unlink),
        patch("os.replace", side_effect=OSError("simulated replace failure")),
    ):
        controller._create_inference_symlinks(decision)

    assert unlinked_live == []
    assert live_link.is_symlink()
    assert os.readlink(live_link) == "older_canonical_hex8_2p.pth"
    assert sorted(p.name for p in models_dir.iterdir()) == [
        "canonical_hex8_2p.pth",
        "ringrift_best_hex8_2p.pth",
    ]

    # 2. On normal execution, live symlink is atomically replaced without unlinking it first
    with (
        patch("app.training.promotion_controller.__file__", str(fake_file)),
        patch.object(Path, "unlink", track_unlink),
    ):
        controller._create_inference_symlinks(decision)

    assert unlinked_live == []
    assert live_link.is_symlink()
    assert os.readlink(live_link) == "canonical_hex8_2p.pth"


def test_execute_elo_promotion_stages_backup_and_canonical_atomically_with_mode_and_fsync(
    tmp_path: Path,
) -> None:
    fake_file = tmp_path / "app" / "training" / "promotion_controller.py"
    fake_file.parent.mkdir(parents=True)
    fake_file.write_text("# stub\n")

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    canonical = models_dir / "canonical_hex8_2p.pth"
    canonical.write_bytes(b"OLD_CANONICAL_BYTES")
    os.chmod(canonical, 0o644)

    backup = models_dir / "canonical_hex8_2p.backup.pth"
    backup.write_bytes(b"PRIOR_BACKUP_BYTES")
    os.chmod(backup, 0o644)

    candidate = models_dir / "candidate_hex8_2p.pth"
    candidate.write_bytes(b"NEW_CANDIDATE_BYTES")
    os.chmod(candidate, 0o600)

    controller = PromotionController()
    decision = _make_decision("hex8_2p", model_path=candidate)

    replace_targets: list[Path] = []
    real_replace = os.replace

    def track_replace(src, dst):
        replace_targets.append(Path(dst).resolve())
        return real_replace(src, dst)

    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def track_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    with (
        patch("app.training.promotion_controller.__file__", str(fake_file)),
        patch("os.replace", side_effect=track_replace),
        patch("os.fsync", side_effect=track_fsync),
    ):
        ok = controller._execute_elo_promotion(decision)

    assert ok is True
    assert backup.read_bytes() == b"OLD_CANONICAL_BYTES"
    assert canonical.read_bytes() == b"NEW_CANDIDATE_BYTES"
    assert (backup.stat().st_mode & 0o777) == 0o644
    assert (canonical.stat().st_mode & 0o777) == 0o644
    assert backup.resolve() in replace_targets
    assert canonical.resolve() in replace_targets
    assert len(fsync_calls) >= 2


def test_execute_elo_promotion_keeps_existing_backup_intact_on_copy_error(
    tmp_path: Path,
) -> None:
    fake_file = tmp_path / "app" / "training" / "promotion_controller.py"
    fake_file.parent.mkdir(parents=True)
    fake_file.write_text("# stub\n")

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    canonical = models_dir / "canonical_hex8_2p.pth"
    canonical.write_bytes(b"OLD_CANONICAL_BYTES")
    backup = models_dir / "canonical_hex8_2p.backup.pth"
    backup.write_bytes(b"PRIOR_GOOD_BACKUP")
    candidate = models_dir / "candidate_hex8_2p.pth"
    candidate.write_bytes(b"NEW_CANDIDATE_BYTES")

    controller = PromotionController()
    decision = _make_decision("hex8_2p", model_path=candidate)

    def failing_copy(src, dst, *args, **kwargs):
        Path(dst).write_bytes(b"TRUNCATED_HALF_WRITE")
        raise OSError("disk full")

    with (
        patch("app.training.promotion_controller.__file__", str(fake_file)),
        patch.object(shutil, "copy2", side_effect=failing_copy),
    ):
        ok = controller._execute_elo_promotion(decision)

    assert ok is False
    assert backup.read_bytes() == b"PRIOR_GOOD_BACKUP"
    assert canonical.read_bytes() == b"OLD_CANONICAL_BYTES"
    assert sorted(p.name for p in models_dir.iterdir()) == [
        "candidate_hex8_2p.pth",
        "canonical_hex8_2p.backup.pth",
        "canonical_hex8_2p.pth",
    ]
