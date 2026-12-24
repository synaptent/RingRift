"""The trainer's multi-GPU wrapping works with the function it calls (one process, on the CPU)."""

from __future__ import annotations

import ast
import inspect

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

import scripts.train_nnue as trainer_script
from app.ai.nnue import RingRiftNNUE, get_feature_dim
from app.models import BoardType

BOARD = BoardType.HEX8
CPU = torch.device("cpu")


@pytest.fixture
def one_process(tmp_path):
    if dist.is_initialized():
        pytest.skip("another process group is active")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'group'}", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


def _wrapped_by_the_trainers_own_call(model):
    """Run the wrapping expression exactly as ``train_nnue`` has it."""
    tree = ast.parse(inspect.getsource(trainer_script.train_nnue))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "wrap_model_ddp"]
    assert len(calls) == 1
    return eval(
        compile(ast.Expression(calls[0]), "train_nnue", "eval"),
        {"wrap_model_ddp": trainer_script.wrap_model_ddp, "model": model, "device": CPU},
    )


@pytest.mark.parametrize("use_spectral_norm", [False, True])
def test_a_wrapped_network_trains_averages_and_saves(one_process, use_spectral_norm):
    torch.manual_seed(3)
    model = _wrapped_by_the_trainers_own_call(
        RingRiftNNUE(board_type=BOARD, hidden_dim=8, use_spectral_norm=use_spectral_norm)
    )
    assert isinstance(model, DistributedDataParallel)

    trainer = trainer_script.NNUETrainer(model, CPU, learning_rate=0.01, lr_schedule="cosine")
    trainer.model_ema = trainer_script.ModelEMA(model)
    trainer.train_epoch([(torch.rand(4, get_feature_dim(BOARD)), torch.rand(4, 1)) for _ in range(3)])
    assert trainer.model_ema.updates == 3

    for state in trainer_script.exported_states(model.module, trainer.model_ema):
        RingRiftNNUE(board_type=BOARD, hidden_dim=8).load_state_dict(state, strict=True)


def test_multi_gpu_training_stops_and_names_its_faults(capsys):
    options = ["--db", "games.db", "--board-type", "hex8"]
    assert trainer_script.parse_args(options).distributed is False
    with pytest.raises(SystemExit) as stopped:
        trainer_script.parse_args([*options, "--distributed"])
    assert stopped.value.code != 0
    assert "same order every epoch" in capsys.readouterr().err
