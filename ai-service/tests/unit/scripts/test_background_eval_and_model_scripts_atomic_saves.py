"""Tests for atomic checkpoint/report writes in background_eval, transfer_learning, distill_to_nnue, and ensemble_models."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from app.models import BoardType
from app.training import background_eval
from scripts import distill_to_nnue, ensemble_models, transfer_learning


def _failing_torch_save(_obj, target, *_args, **_kwargs) -> None:
    if hasattr(target, "write"):
        target.write(b"partial-pt")
        target.flush()
    else:
        Path(target).write_bytes(b"partial-pt")
    raise OSError("simulated disk full")


def _failing_json_dump(_obj, fp, *_args, **_kwargs) -> None:
    fp.write('{"partial": ')
    fp.flush()
    raise OSError("simulated disk full")


def test_background_eval_save_temp_model_dict_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_save_temp_model with a state_dict mapping must not truncate existing file on failure."""
    model_path = tmp_path / "temp_eval.pt"
    sentinel = b"existing-valid-checkpoint"
    model_path.write_bytes(sentinel)

    evaluator = object.__new__(background_eval.BackgroundEvaluator)
    evaluator._temp_model_path = model_path
    monkeypatch.setattr(torch, "save", _failing_torch_save)

    result = evaluator._save_temp_model({"state_dict": {"w": torch.zeros(1)}})

    assert result is None
    assert model_path.read_bytes() == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["temp_eval.pt"]


def test_background_eval_save_temp_model_module_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_save_temp_model with an nn.Module must not truncate existing file on failure."""
    model_path = tmp_path / "temp_eval_mod.pt"
    sentinel = b"existing-module-checkpoint"
    model_path.write_bytes(sentinel)

    evaluator = object.__new__(background_eval.BackgroundEvaluator)
    evaluator._temp_model_path = model_path
    monkeypatch.setattr(torch, "save", _failing_torch_save)

    result = evaluator._save_temp_model(torch.nn.Linear(2, 2))

    assert result is None
    assert model_path.read_bytes() == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["temp_eval_mod.pt"]


def test_transfer_learning_preserves_existing_checkpoint_on_save_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_transfer_learning must preserve an existing output checkpoint on torch.save failure."""
    out_path = tmp_path / "transferred.pt"
    sentinel = b"existing-transferred-checkpoint"
    out_path.write_bytes(sentinel)

    src_cfg = transfer_learning.ConfigSpec(board_type="square8", num_players=2, board_size=8, policy_size=16)
    tgt_cfg = transfer_learning.ConfigSpec(board_type="square8", num_players=3, board_size=8, policy_size=16)
    monkeypatch.setattr(
        transfer_learning,
        "load_and_adapt_model",
        lambda *_a, **_kw: ({"w": torch.zeros(1)}, {"layers_transferred": 1, "layers_adapted": 0}),
    )
    monkeypatch.setattr(transfer_learning.torch, "save", _failing_torch_save)

    with pytest.raises(OSError, match="simulated disk full"):
        transfer_learning.run_transfer_learning(
            source_path=tmp_path / "source.pt",
            source_config=src_cfg,
            target_config=tgt_cfg,
            transfer_config=transfer_learning.TransferConfig(),
            db_paths=[],
            output_path=out_path,
        )

    assert out_path.read_bytes() == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["transferred.pt"]


def test_transfer_learning_preserves_existing_report_on_json_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_transfer_learning must preserve an existing .transfer_report.json on write failure."""
    out_path = tmp_path / "transferred.pt"
    report_path = out_path.with_suffix(".transfer_report.json")
    sentinel = '{"previous": "report"}\n'
    report_path.write_text(sentinel, encoding="utf-8")

    src_cfg = transfer_learning.ConfigSpec(board_type="square8", num_players=2, board_size=8, policy_size=16)
    tgt_cfg = transfer_learning.ConfigSpec(board_type="square8", num_players=3, board_size=8, policy_size=16)
    monkeypatch.setattr(
        transfer_learning,
        "load_and_adapt_model",
        lambda *_a, **_kw: ({"w": torch.zeros(1)}, {"layers_transferred": 1, "layers_adapted": 0}),
    )
    monkeypatch.setattr(transfer_learning.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        transfer_learning.run_transfer_learning(
            source_path=tmp_path / "source.pt",
            source_config=src_cfg,
            target_config=tgt_cfg,
            transfer_config=transfer_learning.TransferConfig(),
            db_paths=[],
            output_path=out_path,
        )

    assert report_path.read_text(encoding="utf-8") == sentinel
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "transferred.pt",
        "transferred.transfer_report.json",
    ]


def test_distill_to_nnue_save_checkpoint_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """save_nnue_checkpoint must preserve an existing checkpoint on torch.save failure."""
    out_path = tmp_path / "nnue_distilled.pt"
    sentinel = b"existing-nnue-checkpoint"
    out_path.write_bytes(sentinel)

    dummy_model = SimpleNamespace(
        ARCHITECTURE_VERSION="v1",
        state_dict=lambda: {"w": torch.zeros(1)},
    )
    cfg = distill_to_nnue.DistillationConfig(board_type=BoardType.SQUARE8)
    monkeypatch.setattr(distill_to_nnue.torch, "save", _failing_torch_save)

    with pytest.raises(OSError, match="simulated disk full"):
        distill_to_nnue.save_nnue_checkpoint(
            model=dummy_model,
            output_path=str(out_path),
            config=cfg,
            metrics={"mse": 0.1},
            teacher_model_path="teacher.pt",
        )

    assert out_path.read_bytes() == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["nnue_distilled.pt"]


def test_ensemble_models_save_ensemble_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """save_ensemble must preserve an existing ensemble checkpoint on torch.save failure."""
    out_path = tmp_path / "ensemble.pt"
    sentinel = b"existing-ensemble-checkpoint"
    out_path.write_bytes(sentinel)

    monkeypatch.setattr(ensemble_models.torch, "save", _failing_torch_save)

    with pytest.raises(OSError, match="simulated disk full"):
        ensemble_models.save_ensemble(
            state_dict={"w": torch.zeros(1)},
            output_path=str(out_path),
            source_models=["a.pt", "b.pt"],
        )

    assert out_path.read_bytes() == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["ensemble.pt"]
