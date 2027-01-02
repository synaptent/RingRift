"""Tests for atomic checkpoint and training report writes in scripts/train_nnue.py."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from app.models import BoardType
from scripts import train_nnue


def _make_failing_torch_save(fail_on_call: int):
    real_save = torch.save
    calls = {"count": 0}

    def _save(obj, target, *args, **kwargs) -> None:
        calls["count"] += 1
        if calls["count"] == fail_on_call:
            if hasattr(target, "write"):
                target.write(b"partial-pt")
                target.flush()
            else:
                Path(target).write_bytes(b"partial-pt")
            raise OSError("simulated disk full")
        real_save(obj, target, *args, **kwargs)

    return _save


def _failing_json_dump(_obj, fp, *_args, **_kwargs) -> None:
    fp.write('{"partial": ')
    fp.flush()
    raise OSError("simulated disk full")


def _run_tiny_demo(save_path: Path, **extra_kwargs):
    return train_nnue.train_nnue(
        db_paths=[],
        board_type=BoardType.SQUARE8,
        num_players=2,
        epochs=1,
        batch_size=16,
        learning_rate=1e-3,
        weight_decay=0.0,
        val_split=0.2,
        early_stopping_patience=5,
        hidden_dim=16,
        num_hidden_layers=1,
        sample_every_n=1,
        min_game_length=1,
        max_samples=32,
        save_path=str(save_path),
        device=torch.device("cpu"),
        seed=42,
        demo=True,
        **extra_kwargs,
    )


def test_train_nnue_preserves_best_checkpoint_on_save_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Best checkpoint write must preserve an existing save_path on torch.save failure."""
    save_path = tmp_path / "nnue_square8_2p.pt"
    sentinel = b"existing-best-nnue-checkpoint"
    save_path.write_bytes(sentinel)

    monkeypatch.setattr(train_nnue.torch, "save", _make_failing_torch_save(fail_on_call=1))

    with pytest.raises(OSError, match="simulated disk full"):
        _run_tiny_demo(save_path)

    assert save_path.read_bytes() == sentinel
    assert [p.name for p in tmp_path.iterdir()] == [save_path.name]


def test_train_nnue_preserves_ema_checkpoint_on_save_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EMA companion checkpoint write must preserve an existing ema_path on failure."""
    save_path = tmp_path / "nnue_square8_2p.pt"
    ema_path = tmp_path / "nnue_square8_2p_ema.pt"
    sentinel = b"existing-ema-nnue-checkpoint"
    ema_path.write_bytes(sentinel)

    monkeypatch.setattr(train_nnue.torch, "save", _make_failing_torch_save(fail_on_call=2))

    with pytest.raises(OSError, match="simulated disk full"):
        _run_tiny_demo(save_path, ema=True)

    assert ema_path.read_bytes() == sentinel
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([save_path.name, ema_path.name])


def test_train_nnue_preserves_pruned_checkpoint_on_save_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pruned companion checkpoint write must preserve an existing pruned_path on failure."""
    save_path = tmp_path / "nnue_square8_2p.pt"
    pruned_path = tmp_path / "nnue_square8_2p_pruned.pt"
    sentinel = b"existing-pruned-nnue-checkpoint"
    pruned_path.write_bytes(sentinel)

    monkeypatch.setattr(train_nnue.torch, "save", _make_failing_torch_save(fail_on_call=2))

    with pytest.raises(OSError, match="simulated disk full"):
        _run_tiny_demo(save_path, pruning=True, pruning_ratio=0.1)

    assert pruned_path.read_bytes() == sentinel
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([save_path.name, pruned_path.name])


def test_train_nnue_preserves_qat_checkpoint_on_save_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QAT companion checkpoint write must preserve an existing qat_model_path on failure."""
    save_path = tmp_path / "nnue_square8_2p.pt"
    qat_path = tmp_path / "nnue_square8_2p_qat_int8.pt"
    sentinel = b"existing-qat-nnue-checkpoint"
    qat_path.write_bytes(sentinel)

    monkeypatch.setattr(train_nnue, "prepare_model_for_qat", lambda model: model)
    monkeypatch.setattr(train_nnue, "convert_qat_model", lambda model: model)
    monkeypatch.setattr(train_nnue.torch, "save", _make_failing_torch_save(fail_on_call=2))

    # QAT save catches exceptions and logs a warning, so it returns cleanly while preserving qat_path.
    _run_tiny_demo(save_path, qat=True, qat_start_epoch=0)

    assert qat_path.read_bytes() == sentinel
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([save_path.name, qat_path.name])


def test_train_nnue_main_preserves_existing_report_on_json_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """main() must preserve an existing nnue_training_report.json on write failure."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    report_path = run_dir / "nnue_training_report.json"
    sentinel = '{"previous": "nnue_report"}\n'
    report_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setenv("RINGRIFT_SKIP_RESOURCE_GUARD", "1")
    monkeypatch.setattr(
        train_nnue,
        "train_nnue",
        lambda *_a, **_kw: {"best_val_loss": 0.1, "final_val_accuracy": 0.9},
    )
    monkeypatch.setattr(train_nnue, "clear_nnue_cache", lambda: None)
    monkeypatch.setattr(train_nnue.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        train_nnue.main(
            [
                "--demo",
                "--run-dir",
                str(run_dir),
                "--save-path",
                str(tmp_path / "model.pt"),
                "--epochs",
                "1",
            ]
        )

    assert report_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in run_dir.iterdir()] == ["nnue_training_report.json"]
