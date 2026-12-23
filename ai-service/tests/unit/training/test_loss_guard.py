"""Guard DDP backward without starting a training job or loading data."""

import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from app.training.anomaly_detection import TrainingAnomalyDetector
from app.training.loss_guard import LossGuard


def _detector(**kwargs):
    detector = TrainingAnomalyDetector(adaptive_thresholds=False, **kwargs)
    detector._emit_rollback_needed = lambda event: None
    return detector


def test_local_loss_guard_preserves_detector_behavior():
    guard = LossGuard(_detector(halt_on_nan=False), multi_rank=False, device=torch.device("cpu"))
    assert guard.check(torch.tensor(float("nan")), 1) == "nan"
    assert guard.check(torch.tensor(float("-inf")), 2) == "inf"
    assert (guard.total, guard.consecutive) == (2, 2)
    assert guard.check(torch.tensor(1.0), 3) is None
    assert (guard.total, guard.consecutive) == (2, 0)

    strict = LossGuard(_detector(halt_on_nan=True), multi_rank=False, device=torch.device("cpu"))
    with pytest.raises(RuntimeError, match="NaN at step 4"):
        strict.check(torch.tensor(float("nan")), 4)


def _check_workers(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    try:
        device = torch.device("cpu")
        detector = _detector(halt_on_nan=False, max_consecutive_anomalies=4)
        guard = LossGuard(detector, multi_rank=True, device=device)
        assert guard.any_rank(rank == 1)
        assert not guard.any_rank(False)
        targets = torch.tensor([[0.0, 0.0], [0.5, 0.5]])
        assert guard.policy_mask(targets, 0).tolist() == [False, True]
        for step, bad in enumerate(([float("nan"), 0], [0.1, 0], [2, 0], [-1, 2], [float("inf"), 0])):
            batch = targets.clone()
            if rank == step % 2:
                batch[1] = torch.tensor(bad)
            message = "Policy targets" if rank == step % 2 else "Peer received"
            with pytest.raises(ValueError, match=message):
                guard.policy_mask(batch, step)
        # The healthy peer also raised and both can still enter a fresh vote.
        assert guard.policy_mask(targets, 5).tolist() == [False, True]

        for step in range(10):
            assert guard.check(torch.tensor(1.0 + step % 2), step) is None

        # No individual worker sees three bad batches in a row.
        for step, (bad, kind) in enumerate(
            [(100.0, "spike"), (float("nan"), "nan"), (float("-inf"), "inf")], start=10
        ):
            loss = torch.tensor(bad if rank == step % 2 else 1.0)
            assert guard.check(loss, step) == kind
            assert guard.consecutive == step - 9
        assert guard.check(torch.tensor(1.0), 13) is None
        assert (guard.total, guard.consecutive) == (3, 0)

        for step in range(14, 18):
            loss = torch.tensor(float("nan") if rank == step % 2 else 1.0)
            if step == 17:
                with pytest.raises(RuntimeError, match="distributed worker"):
                    guard.check(loss, step)
            else:
                assert guard.check(loss, step) == "nan"

        # Even a peer without a detector must join the vote and see a fatal error.
        strict = LossGuard(_detector(halt_on_nan=True) if rank else None, multi_rank=True, device=device)
        loss = torch.tensor(1.0 if rank else float("inf"))
        assert strict.check(loss, 18) == "inf"
        with pytest.raises(RuntimeError, match="distributed worker"):
            strict.check(torch.tensor(float("nan") if rank else 1.0), 19)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_two_workers_agree_on_skip_reset_and_halt(tmp_path, monkeypatch):
    if sys.platform in ("linux", "darwin"):
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    mp.spawn(_check_workers, args=((tmp_path / "gloo").as_uri(),), nprocs=2)
