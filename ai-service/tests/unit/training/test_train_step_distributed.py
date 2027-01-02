"""Exercise rank-local failures with a tiny CPU model and no data files."""

import contextlib
import gc
import sys
from datetime import timedelta
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from app.training.train_step import TrainStepConfig, TrainStepContext, run_training_step


class _Model(nn.Module):
    policy_size = 2

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(()))
        self.calls = 0

    def forward(self, features, globals_vec):
        self.calls += 1
        outputs = self.weight + features, self.weight + globals_vec
        if features.size(1) == 4:
            # Four value seats, but a three-seat rank head.
            return (*outputs, features.new_full((1, 3, 3), 1 / 3))
        return outputs


def _worker(rank, url):
    torch.set_num_threads(1)
    with contextlib.suppress(RuntimeError):
        torch.set_num_interop_threads(1)
    dist.init_process_group(
        "gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=12)
    )
    model = None
    context = None
    completed = False
    try:
        model = DistributedDataParallel(_Model())
        breaker = MagicMock()
        context = TrainStepContext(
            model,
            torch.optim.SGD(model.parameters(), lr=0.1),
            torch.device("cpu"),
            TrainStepConfig(gradient_clip_max_norm=10.0),
            training_breaker=breaker,
        )
        batch = (torch.zeros(1, 1), torch.zeros(1, 2), torch.ones(1), torch.zeros(1, 2))
        breaker.can_execute.return_value = rank == 0
        assert run_training_step(context, batch, 0).skipped
        breaker.can_execute.return_value = True

        for i, row in enumerate(([-1, 2], [float("nan"), 0], [2, 0]), 1):
            context.config.validate_policy_targets = i != 3
            policy = torch.tensor([row], dtype=torch.float32) if rank == i % 2 else batch[3]
            with pytest.raises(ValueError, match="Policy targets" if rank == i % 2 else "Peer"):
                run_training_step(context, (*batch[:3], policy), i)
        context.config.validate_policy_targets = True
        assert model.module.calls == 0

        # A one-sided invalid value prediction, policy prediction or total
        # loss must not leave the other worker entering backward alone.
        for i in range(3):
            inputs = list(batch)
            if rank == i % 2:
                inputs[i] = torch.full_like(inputs[i], float("nan"))
            assert run_training_step(context, tuple(inputs), i + 4).skipped
            assert model.module.weight.grad is None
            assert model.module.weight.item() == 0

        # A value-only row remains legal, and both peers can step again.
        context.config.gradient_accumulation_steps = 2
        assert not run_training_step(context, batch, 7).skipped
        assert context.accumulation_counter == 1
        breaker.can_execute.return_value = rank == 1
        assert run_training_step(context, batch, 8).skipped
        assert context.accumulation_counter == 0 and model.module.weight.grad is None
        breaker.can_execute.return_value = True
        context.config.gradient_accumulation_steps = 1
        result = run_training_step(context, (*batch[:3], batch[3][:, :1]), 9)
        assert not result.skipped and result.policy_loss == 0
        assert model.module.weight.item() == pytest.approx(0.2)
        assert model.module.weight.grad is None

        context.config.use_multi_player_loss = True
        context.config.gradient_accumulation_steps = 2
        values = (torch.zeros(1, 4), batch[1], torch.ones(1, 4), batch[3])
        clean = (*values, torch.tensor([3]))
        # Five players exceed the value width. Four fit the value head but
        # exceed the rank width. Alternate the bad worker and prime a partial
        # gradient before each failure.
        for bad_rank, count in enumerate((5, 4)):
            before = model.module.weight.item()
            assert not run_training_step(context, clean, 10).skipped
            assert context.accumulation_counter == 1 and model.module.weight.grad is not None
            players = torch.tensor([count if rank == bad_rank else 3])
            message = "num_players" if rank == bad_rank else "Peer rejected loss targets"
            with pytest.raises(ValueError, match=message):
                run_training_step(context, (*values, players), 11)
            assert context.accumulation_counter == 0 and model.module.weight.grad is None
            assert model.module.weight.item() == before
            result = run_training_step(context, clean, 12, is_last_batch=True)
            assert not result.skipped and result.rank_loss is not None
            # One new sample at half scale, with no contribution from the aborted pair.
            assert model.module.weight.item() == pytest.approx(before + 0.1 * (1 - before))
            assert model.module.weight.grad is None
        completed = True
    finally:
        # Synchronize before teardown and drop DDP/Reducer references so
        # ProcessGroupGloo shuts down here rather than during Py_Finalize().
        if completed:
            dist.barrier()
        context = None
        model = None
        gc.collect()
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_workers_agree_before_forward_and_backward(tmp_path, monkeypatch):
    if sys.platform in ("linux", "darwin"):
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "group").as_uri(),), nprocs=2)
