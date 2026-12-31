"""Regression tests for ebmo_dataset.py and ebmo_trainer.py parity/correctness."""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from app.training.ebmo_dataset import (
    ActionFeatureGenerator,
    EBMODataset,
    EBMODatasetConfig,
    EBMOStreamingDataset,
    GameDataParser,
    create_ebmo_dataloader,
    generate_synthetic_ebmo_data,
)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from app.ai.ebmo_network import EBMOConfig
    from app.training.ebmo_trainer import EBMOTrainer, EBMOTrainingConfig


def _small_ebmo_config() -> EBMOConfig:
    return EBMOConfig(
        board_size=8,
        num_input_channels=14,
        num_global_features=20,
        action_feature_dim=14,
        state_embed_dim=16,
        action_embed_dim=16,
        energy_hidden_dim=32,
        action_hidden_dim=16,
        num_residual_blocks=1,
        residual_filters=16,
    )


# =============================================================================
# ebmo_dataset.py Regression Tests
# =============================================================================


class TestEBMODatasetParity:
    """Parity and correctness regressions for app.training.ebmo_dataset."""

    def test_action_feature_generator_clamps_negative_move_type_and_validates_bounds(
        self,
    ) -> None:
        """Negative move_type must clamp to 0 (not overwrite to_y); invalid dims raise ValueError."""
        with pytest.raises(ValueError, match="board_size"):
            ActionFeatureGenerator(board_size=1)

        with pytest.raises(ValueError, match="action_dim"):
            ActionFeatureGenerator(board_size=8, action_dim=10)

        gen = ActionFeatureGenerator(board_size=8, action_dim=14)
        feats = gen.generate_from_positions(1, 2, 3, 4, move_type=-1)
        assert feats[3] == pytest.approx(4 / 7)  # to_y must NOT be overwritten by 1.0!
        assert feats[4] == 1.0
        assert float(np.sum(feats[4:12])) == pytest.approx(1.0)

    def test_ebmo_dataset_config_validates_bounds(self) -> None:
        """EBMODatasetConfig must reject invalid bounds and NaN."""
        with pytest.raises(ValueError, match="num_negatives"):
            EBMODatasetConfig(num_negatives=0)

        with pytest.raises(ValueError, match="hard_negative_ratio"):
            EBMODatasetConfig(hard_negative_ratio=1.5)

        with pytest.raises(ValueError, match="hard_negative_ratio"):
            EBMODatasetConfig(hard_negative_ratio=float("nan"))

        with pytest.raises(ValueError, match="board_size"):
            EBMODatasetConfig(board_size=1)

        with pytest.raises(ValueError, match="action_feature_dim"):
            EBMODatasetConfig(action_feature_dim=8)

        with pytest.raises(ValueError, match="max_samples_per_game"):
            EBMODatasetConfig(max_samples_per_game=0)

    def test_game_data_parser_extract_samples_uses_policy_values_argmax_and_handles_scalar_and_negatives(
        self,
    ) -> None:
        """_action_from_policy selects argmax(policy_values), handles scalars, guards NaN/mismatch."""
        parser = GameDataParser(board_size=8)
        gen = ActionFeatureGenerator(board_size=8)

        # Scalar policy index must not crash with TypeError: len() of unsized object
        scalar_act = parser._action_from_policy(np.int64(10), gen)
        assert scalar_act.shape == (14,)

        # Policy values argmax must pick index 2 (move idx 64 -> from=0,to=1) over index 0 (move idx 0)
        data = {
            "features": np.zeros((3, 14, 8, 8), dtype=np.float32),
            "values": np.array([1.0, float("nan")], dtype=np.float32),  # Shorter than features + NaN!
            "policy_indices": np.array([[0, -1, 65], [1, 2, 3], [4, 5, 6]]),
            "policy_values": np.array([[0.1, 0.99, 0.8], [0.5, 0.3, 0.2], [1.0, 0.0, 0.0]]),
        }
        with pytest.raises(ValueError, match="num_negatives"):
            parser.extract_samples(data, gen, num_negatives=0)

        samples = parser.extract_samples(data, gen, num_negatives=3)
        # Only sample 0 is valid (sample 1 has NaN outcome, sample 2 has no value entry)
        assert len(samples) == 1
        # Move idx 65 on board_size=8: from_pos=65%64=1 -> (1, 0), to_pos=65//64=1 -> (1, 0)
        expected = gen.generate_from_positions(1, 0, 1, 0, move_type=1)
        assert np.allclose(samples[0].positive_action, expected)

    def test_game_data_parser_load_npz_closes_file_handle(self, tmp_path: Path) -> None:
        """load_npz must close the NpzFile handle even when required keys are missing."""
        parser = GameDataParser()
        bad_npz = tmp_path / "missing_values.npz"
        np.savez(str(bad_npz), features=np.zeros((2, 14, 8, 8), dtype=np.float32))

        closed_flag = {"closed": False}

        class TrackedNpz(dict):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                closed_flag["closed"] = True

            def close(self):
                closed_flag["closed"] = True

        tracked = TrackedNpz(features=np.zeros((2, 14, 8, 8), dtype=np.float32))
        with patch("app.training.ebmo_dataset.safe_load_npz", return_value=tracked):
            res = parser.load_npz(str(bad_npz))

        assert res is None
        assert closed_flag["closed"] is True

    def test_ebmo_dataset_empty_getitem_raises_index_error_not_zero_division(
        self, tmp_path: Path
    ) -> None:
        """Indexing an empty EBMODataset must raise IndexError, not ZeroDivisionError."""
        empty_ds = EBMODataset(data_paths=[str(tmp_path / "none_*.npz")], preload=False)
        with pytest.raises(IndexError):
            _ = empty_ds[0]

        # Preloaded dataset whose only NPZ has 0 samples
        empty_npz = tmp_path / "empty.npz"
        np.savez(
            str(empty_npz),
            features=np.zeros((0, 14, 8, 8), dtype=np.float32),
            values=np.zeros((0,), dtype=np.float32),
        )
        preloaded_empty = EBMODataset(data_paths=[str(empty_npz)], preload=True)
        with pytest.raises(IndexError):
            _ = preloaded_empty[0]

    def test_ebmo_streaming_dataset_shards_across_dataloader_workers(
        self, tmp_path: Path
    ) -> None:
        """EBMOStreamingDataset must shard files across DataLoader workers without duplication."""
        for i in range(4):
            np.savez(
                str(tmp_path / f"game_{i}.npz"),
                features=np.full((1, 14, 8, 8), float(i), dtype=np.float32),
                values=np.array([float(i)], dtype=np.float32),
            )

        ds = EBMOStreamingDataset(
            data_paths=[str(tmp_path / "*.npz")],
            num_negatives=2,
            shuffle=False,
        )

        with patch(
            "torch.utils.data.get_worker_info",
            return_value=SimpleNamespace(id=0, num_workers=2),
        ):
            w0_vals = [float(s[4].item()) for s in ds]

        with patch(
            "torch.utils.data.get_worker_info",
            return_value=SimpleNamespace(id=1, num_workers=2),
        ):
            w1_vals = [float(s[4].item()) for s in ds]

        assert len(w0_vals) == 2
        assert len(w1_vals) == 2
        assert set(w0_vals).isdisjoint(set(w1_vals))
        assert sorted(w0_vals + w1_vals) == [0.0, 1.0, 2.0, 3.0]

    def test_create_ebmo_dataloader_pin_memory_and_synthetic_bounds(
        self, tmp_path: Path
    ) -> None:
        """pin_memory must be False without CUDA; generate_synthetic_ebmo_data validates bounds."""
        np.savez(
            str(tmp_path / "g.npz"),
            features=np.zeros((2, 14, 8, 8), dtype=np.float32),
            values=np.array([1.0, -1.0], dtype=np.float32),
        )
        with patch("torch.cuda.is_available", return_value=False):
            loader = create_ebmo_dataloader(
                data_paths=[str(tmp_path / "*.npz")],
                batch_size=2,
                num_workers=0,
                streaming=False,
                preload=True,
            )
        assert loader.pin_memory is False

        assert generate_synthetic_ebmo_data(num_samples=0) == []
        with pytest.raises(ValueError, match="num_negatives"):
            generate_synthetic_ebmo_data(num_samples=2, num_negatives=0)


# =============================================================================
# ebmo_trainer.py Regression Tests
# =============================================================================


class TestEBMOTrainerParity:
    """Parity and correctness regressions for app.training.ebmo_trainer."""

    def test_ebmo_training_config_validates_bounds(self) -> None:
        """EBMOTrainingConfig must reject invalid epochs, LR, scheduler, and intervals."""
        with pytest.raises(ValueError, match="epochs"):
            EBMOTrainingConfig(epochs=-1)

        with pytest.raises(ValueError, match="batch_size"):
            EBMOTrainingConfig(batch_size=0)

        with pytest.raises(ValueError, match="learning_rate"):
            EBMOTrainingConfig(learning_rate=0.0)

        with pytest.raises(ValueError, match="learning_rate"):
            EBMOTrainingConfig(learning_rate=float("nan"))

        with pytest.raises(ValueError, match="contrastive_temperature"):
            EBMOTrainingConfig(contrastive_temperature=0.0)

        with pytest.raises(ValueError, match="lr_scheduler"):
            EBMOTrainingConfig(lr_scheduler="exponential")

        with pytest.raises(ValueError, match="early_stopping_patience"):
            EBMOTrainingConfig(early_stopping_patience=0)

        with pytest.raises(ValueError, match="log_every"):
            EBMOTrainingConfig(log_every=0)

        with pytest.raises(ValueError, match="keep_last_n_checkpoints"):
            EBMOTrainingConfig(keep_last_n_checkpoints=-1)

    def test_ebmo_trainer_cosine_scheduler_safe_when_epochs_le_warmup(self) -> None:
        """CosineAnnealingLR must clamp T_max >= 1 when epochs <= lr_warmup_epochs."""
        cfg = EBMOTrainingConfig(
            epochs=5,
            lr_warmup_epochs=5,
            lr_scheduler="cosine",
            device="cpu",
            mixed_precision=False,
            network_config=_small_ebmo_config(),
        )
        trainer = EBMOTrainer(cfg)
        assert trainer.scheduler is not None
        assert trainer.scheduler.T_max >= 1
        # Must step cleanly without ZeroDivisionError
        trainer.optimizer.step()
        trainer.scheduler.step()

    @staticmethod
    def _input_only_trainer(preload: bool) -> EBMOTrainer:
        # No network, optimizer or training step.
        trainer = EBMOTrainer.__new__(EBMOTrainer)
        trainer.config = EBMOTrainingConfig(batch_size=1, num_workers=0, preload_data=preload)
        trainer.model = SimpleNamespace(config=_small_ebmo_config())
        return trainer

    @pytest.mark.parametrize("preload", [False, True])
    @pytest.mark.parametrize("training", [False, True])
    @pytest.mark.parametrize("version", [None, 3, 4])
    def test_trainer_refuses_inputs_whose_feature_version_it_would_lose(
        self, tmp_path: Path, version: int | None, training: bool, preload: bool
    ) -> None:
        """Even one homogeneous file must match the unversioned EBMO checkpoints."""
        np.savez(
            tmp_path / "shard[1].npz",
            features=np.zeros((1, 14, 8, 8), dtype=np.float32),
            values=np.array([1.0], dtype=np.float32),
            **({} if version is None else {"feature_version": np.asarray(version)}),
        )
        trainer = self._input_only_trainer(preload)
        directory = str(tmp_path) if training else None
        patterns = None if training else [str(tmp_path / "shard*.npz")]
        if version == 4:
            with pytest.raises(ValueError, match="feature versions"):
                trainer._create_dataloader(directory, patterns, shuffle=training)
        else:
            loader = trainer._create_dataloader(directory, patterns, shuffle=training)
            assert next(iter(loader))[-1].item() == 1.0

    def test_trainer_checks_the_named_directory_even_with_brackets(self, tmp_path: Path) -> None:
        for name, version in [("train[1]", 4), ("train1", 3)]:
            directory = tmp_path / name
            directory.mkdir()
            np.savez(
                directory / "part.npz",
                features=np.zeros((1, 14, 8, 8), dtype=np.float32),
                values=np.array([1.0], dtype=np.float32),
                feature_version=version,
            )
        trainer = self._input_only_trainer(preload=True)
        with pytest.raises(ValueError, match="feature versions"):
            trainer._create_dataloader(str(tmp_path / "train[1]"), None)

    def test_ebmo_trainer_empty_data_dir_is_an_error_not_synthetic(
        self, tmp_path: Path
    ) -> None:
        """An existing empty data_dir (0 .npz files) must fail instead of using synthetic data."""
        empty_dir = tmp_path / "empty_train"
        empty_dir.mkdir()
        cfg = EBMOTrainingConfig(
            epochs=1,
            batch_size=4,
            num_workers=0,
            device="cpu",
            mixed_precision=False,
            network_config=_small_ebmo_config(),
        )
        trainer = EBMOTrainer(cfg)
        with pytest.raises(FileNotFoundError):
            trainer._create_dataloader(str(empty_dir), None, shuffle=True)

    def test_ebmo_trainer_skips_non_finite_batch_loss_and_handles_zero_epoch_time(
        self,
    ) -> None:
        """Non-finite batch loss must skip optimizer.step() (no NaN weights); epoch_time=0 safe."""
        cfg = EBMOTrainingConfig(
            epochs=1,
            batch_size=2,
            num_negatives=2,
            device="cpu",
            mixed_precision=False,
            network_config=_small_ebmo_config(),
        )
        trainer = EBMOTrainer(cfg)
        ds = TensorDataset(
            torch.zeros(2, 14, 8, 8),
            torch.zeros(2, 20),
            torch.zeros(2, 14),
            torch.zeros(2, 2, 14),
            torch.ones(2),
        )
        loader = DataLoader(ds, batch_size=2)

        nan_loss = torch.tensor(float("nan"), requires_grad=True)
        with (
            patch(
                "app.training.ebmo_trainer.combined_ebmo_loss",
                return_value=(nan_loss, {"total": float("nan"), "contrastive": 0.0, "outcome": 0.0}),
            ),
            patch("app.training.ebmo_trainer.time.time", return_value=1000.0),
        ):
            metrics = trainer._train_epoch(loader, epoch=0)

        assert math.isfinite(metrics.samples_per_second)
        assert all(torch.isfinite(p).all() for p in trainer.model.parameters())

    def test_ebmo_trainer_zero_epochs_and_non_finite_best_loss_guard(
        self, tmp_path: Path
    ) -> None:
        """epochs=0 reports epochs_completed=0; -inf loss must never overwrite best_val_loss."""
        cfg0 = EBMOTrainingConfig(
            epochs=0,
            batch_size=2,
            device="cpu",
            mixed_precision=False,
            checkpoint_dir=str(tmp_path / "ckpt0"),
            network_config=_small_ebmo_config(),
        )
        trainer0 = EBMOTrainer(cfg0)
        res0 = trainer0.train(
            train_data_dir=str(tmp_path / "no_dir"),
            output_dir=str(tmp_path / "out0"),
        )
        assert res0["epochs_completed"] == 0

        cfg1 = EBMOTrainingConfig(
            epochs=1,
            batch_size=2,
            device="cpu",
            mixed_precision=False,
            checkpoint_dir=str(tmp_path / "ckpt1"),
            network_config=_small_ebmo_config(),
        )
        trainer1 = EBMOTrainer(cfg1)
        bad_metrics = MagicMock(
            epoch=1,
            train_loss=float("-inf"),
            train_contrastive_loss=0.0,
            train_outcome_loss=0.0,
            val_loss=0.0,
            val_contrastive_loss=0.0,
            learning_rate=0.001,
            samples_per_second=10.0,
            epoch_time=0.1,
            to_dict=lambda: {"epoch": 1},
        )
        with patch.object(trainer1, "_train_epoch", return_value=bad_metrics):
            res1 = trainer1.train(
                train_data_dir=str(tmp_path / "no_dir"),
                output_dir=str(tmp_path / "out1"),
            )
        assert res1["best_val_loss"] == float("inf")

    def test_ebmo_trainer_save_checkpoint_atomic(self, tmp_path: Path) -> None:
        """_save_checkpoint must write atomically and preserve existing file on partial write failure."""
        cfg = EBMOTrainingConfig(
            epochs=1,
            device="cpu",
            mixed_precision=False,
            checkpoint_dir=str(tmp_path),
            network_config=_small_ebmo_config(),
        )
        trainer = EBMOTrainer(cfg)
        ckpt_path = tmp_path / "checkpoint_epoch_1.pt"
        trainer._save_checkpoint(ckpt_path)
        original_bytes = ckpt_path.read_bytes()
        assert not list(tmp_path.glob("*.tmp*"))

        def partial_write_then_fail(_obj: object, target: object) -> None:
            Path(str(target)).write_bytes(b"CORRUPT_PARTIAL")
            raise OSError("disk full")

        with (
            patch("torch.save", side_effect=partial_write_then_fail),
            pytest.raises(OSError, match="disk full"),
        ):
            trainer._save_checkpoint(ckpt_path)
        assert ckpt_path.read_bytes() == original_bytes
        assert not list(tmp_path.glob("*.tmp*"))

    def test_ebmo_trainer_validate_restores_training_mode_even_on_error(self) -> None:
        """_validate must restore model.training mode via finally even on exception."""
        cfg = EBMOTrainingConfig(
            epochs=1,
            batch_size=2,
            num_negatives=2,
            device="cpu",
            mixed_precision=False,
            network_config=_small_ebmo_config(),
        )
        trainer = EBMOTrainer(cfg)
        trainer.model.train()

        ds = TensorDataset(
            torch.zeros(2, 14, 8, 8),
            torch.zeros(2, 20),
            torch.zeros(2, 14),
            torch.zeros(2, 2, 14),
            torch.ones(2),
        )
        loader = DataLoader(ds, batch_size=2)

        with (
            patch.object(trainer.model, "encode_state", side_effect=RuntimeError("val boom")),
            pytest.raises(RuntimeError, match="val boom"),
        ):
            trainer._validate(loader)

        assert trainer.model.training is True
