"""Model-truncation and archive-overwrite regression tests for P2P orchestrator managers."""

from __future__ import annotations

import asyncio
import os
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from scripts.p2p.managers.analytics_cache_manager import AnalyticsCacheManager
from scripts.p2p.managers.tournament_manager import TournamentManager
from scripts.p2p.managers.training_coordinator import TrainingCoordinator


def _make_training_coordinator(root: Path) -> TrainingCoordinator:
    return TrainingCoordinator(
        ringrift_path=root,
        get_cluster_data_manifest=lambda: None,
        get_training_jobs=lambda: {},
        get_training_lock=lambda: threading.Lock(),
        get_peers=lambda: {},
        get_peers_lock=lambda: threading.Lock(),
        get_self_info=lambda: SimpleNamespace(node_id="self"),
        training_thresholds=SimpleNamespace(),
    )


def test_analytics_cache_rollback_preserves_live_model_on_mid_copy_failure_and_unique_archives(
    tmp_path: Path,
) -> None:
    """Interrupted rollback copy must not truncate current_best; same-second archive must not overwrite."""
    models_dir = tmp_path / "models"
    ckpt_dir = models_dir / "checkpoints"
    archive_dir = models_dir / "archive"
    ckpt_dir.mkdir(parents=True)
    archive_dir.mkdir(parents=True)

    current_best = models_dir / "ringrift_best_hex8_2p.pth"
    current_best.write_bytes(b"live-current-model-bytes")

    prev_ckpt = ckpt_dir / "hex8_2p_prev.pth"
    prev_ckpt.write_bytes(b"previous-good-checkpoint")
    old_ts = time.time() - 600.0
    os.utime(prev_ckpt, (old_ts, old_ts))

    mgr = AnalyticsCacheManager.__new__(AnalyticsCacheManager)
    mgr._get_ai_service_path = lambda: str(tmp_path)
    mgr._increment_rollback_counter = None
    mgr._send_notification = None

    real_copy2 = shutil.copy2

    def fail_mid_copy(src, dst, *args, **kwargs):
        src_p, dst_p = Path(src), Path(dst)
        if src_p.resolve() == prev_ckpt.resolve():
            # Simulate partial write followed by I/O error (disk full)
            dst_p.write_bytes(b"truncated")
            raise OSError("simulated disk full during rollback copy")
        return real_copy2(src, dst, *args, **kwargs)

    with patch("scripts.p2p.managers.analytics_cache_manager.shutil.copy2", side_effect=fail_mid_copy):
        res = asyncio.run(mgr.execute_rollback("hex8_2p"))

    assert res.success is False
    # Live production model must NOT have been truncated!
    assert current_best.read_bytes() == b"live-current-model-bytes"

    # Now run a clean rollback with a pre-existing same-second archive: must NOT overwrite it.
    fixed_ts = "20270101_080000"
    preexisting_archive = archive_dir / f"{current_best.stem}_archived_{fixed_ts}.pth"
    preexisting_archive.write_bytes(b"earlier-archived-model")
    with patch("scripts.p2p.managers.analytics_cache_manager.time.strftime", return_value=fixed_ts):
        res_ok = asyncio.run(mgr.execute_rollback("hex8_2p"))

    assert res_ok.success is True
    assert current_best.read_bytes() == b"previous-good-checkpoint"
    assert preexisting_archive.read_bytes() == b"earlier-archived-model"
    assert (archive_dir / f"{current_best.stem}_archived_{fixed_ts}_1.pth").read_bytes() == (
        b"live-current-model-bytes"
    )


def test_tournament_manager_promote_to_baseline_atomic_and_same_file_safe(tmp_path: Path) -> None:
    """Mid-copy failure must not truncate baseline; self-promotion and same-second backups must be safe."""
    baseline_dir = tmp_path / "models" / "nnue"
    baseline_dir.mkdir(parents=True)
    baseline_path = baseline_dir / "hex8_2p_best.pt"
    baseline_path.write_bytes(b"live-baseline-weights")

    new_model = tmp_path / "candidate.pt"
    new_model.write_bytes(b"new-candidate-weights")

    orchestrator = SimpleNamespace(
        _get_ai_service_path=lambda: str(tmp_path),
        _emit_model_promoted=AsyncMock(),
    )
    mgr = TournamentManager.__new__(TournamentManager)
    mgr._orchestrator = orchestrator

    real_copy2 = shutil.copy2

    def fail_on_candidate(src, dst, *args, **kwargs):
        if Path(src).resolve() == new_model.resolve():
            Path(dst).write_bytes(b"corrupt-partial")
            raise OSError("simulated disk full during baseline promotion")
        return real_copy2(src, dst, *args, **kwargs)

    with patch("scripts.p2p.managers.tournament_manager.shutil.copy2", side_effect=fail_on_candidate):
        asyncio.run(mgr.promote_to_baseline(str(new_model), "hex8", 2, "nnue"))

    assert baseline_path.read_bytes() == b"live-baseline-weights"
    orchestrator._emit_model_promoted.assert_not_awaited()

    # Self-promotion (model_path == baseline_path) must NOT fail with SameFileError.
    asyncio.run(mgr.promote_to_baseline(str(baseline_path), "hex8", 2, "nnue"))
    assert baseline_path.read_bytes() == b"live-baseline-weights"
    orchestrator._emit_model_promoted.assert_awaited_once()

    # Same-second backup collision must preserve prior backup.
    fixed_sec = 1798800000
    prior_backup = baseline_dir / f"hex8_2p_prev_{fixed_sec}.pt"
    prior_backup.write_bytes(b"older-backup-weights")
    with patch("scripts.p2p.managers.tournament_manager.time.time", return_value=float(fixed_sec)):
        asyncio.run(mgr.promote_to_baseline(str(new_model), "hex8", 2, "nnue"))

    assert baseline_path.read_bytes() == b"new-candidate-weights"
    assert prior_backup.read_bytes() == b"older-backup-weights"
    assert (baseline_dir / f"hex8_2p_prev_{fixed_sec}_1.pt").read_bytes() == b"live-baseline-weights"


def test_training_coordinator_promote_to_baseline_atomic_and_unique_backups(tmp_path: Path) -> None:
    """Mid-copy failure must not truncate baseline; same-second backups must not overwrite."""
    coord = _make_training_coordinator(tmp_path)
    baseline_dir = tmp_path / "ai-service" / "models" / "nnue"
    baseline_dir.mkdir(parents=True)
    baseline_path = baseline_dir / "hex8_2p_best.pt"
    baseline_path.write_bytes(b"live-baseline-v1")

    new_model = tmp_path / "candidate_v2.pt"
    new_model.write_bytes(b"candidate-v2-weights")

    real_copy2 = shutil.copy2

    def fail_on_candidate(src, dst, *args, **kwargs):
        if Path(src).resolve() == new_model.resolve():
            Path(dst).write_bytes(b"partial-garbage")
            raise OSError("simulated disk full")
        return real_copy2(src, dst, *args, **kwargs)

    with patch("scripts.p2p.managers.training_coordinator.shutil.copy2", side_effect=fail_on_candidate):
        asyncio.run(coord.promote_to_baseline(str(new_model), "hex8", 2, "nnue"))

    assert baseline_path.read_bytes() == b"live-baseline-v1"

    fixed_sec = 1798800123
    prior_backup = baseline_dir / f"hex8_2p_prev_{fixed_sec}.pt"
    prior_backup.write_bytes(b"earlier-backup-v0")
    with patch("scripts.p2p.managers.training_coordinator.time.time", return_value=float(fixed_sec)):
        asyncio.run(coord.promote_to_baseline(str(new_model), "hex8", 2, "nnue"))

    assert baseline_path.read_bytes() == b"candidate-v2-weights"
    assert prior_backup.read_bytes() == b"earlier-backup-v0"
    assert (baseline_dir / f"hex8_2p_prev_{fixed_sec}_1.pt").read_bytes() == b"live-baseline-v1"


def test_training_coordinator_archive_failed_model_never_overwrites_existing_archive(
    tmp_path: Path,
) -> None:
    """Archiving a second failed model with the same filename must preserve the first archive."""
    coord = _make_training_coordinator(tmp_path)
    first_model = tmp_path / "run1" / "candidate_hex8_2p.pth"
    first_model.parent.mkdir()
    first_model.write_bytes(b"failed-model-run-1")

    second_model = tmp_path / "run2" / "candidate_hex8_2p.pth"
    second_model.parent.mkdir()
    second_model.write_bytes(b"failed-model-run-2")

    asyncio.run(coord._archive_failed_model(str(first_model), "hex8", 2, "gauntlet_fail_1"))
    asyncio.run(coord._archive_failed_model(str(second_model), "hex8", 2, "gauntlet_fail_2"))

    archive_dir = tmp_path / "ai-service" / "models" / "archived" / "hex8_2p"
    archived_files = sorted(archive_dir.glob("candidate_hex8_2p*.pth"))
    assert len(archived_files) == 2
    assert {p.read_bytes() for p in archived_files} == {
        b"failed-model-run-1",
        b"failed-model-run-2",
    }
