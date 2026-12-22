"""Regression tests for opening_book.py and train_epoch.py parity/integrity fixes."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from app.training import train_epoch as te
from app.training.opening_book import Opening, OpeningBook, OpeningGenerator
from app.training.train_epoch import (
    EarlyStopState,
    EpochConfig,
    EpochContext,
    run_train_loop,
    run_training_epoch,
    run_validation_loop,
    step_schedulers,
)
from app.training.train_step import TrainStepResult


def _make_opening(opening_id: str, moves: list[dict] | None = None, **kwargs: object) -> Opening:
    m = moves if moves is not None else [{"player": 1, "to": "3,3", "move_type": "place_ring"}]
    return Opening(
        opening_id=opening_id,
        board_type="square8",
        num_players=2,
        moves=m,
        move_count=len(m),
        **kwargs,  # type: ignore[arg-type]
    )


class TestOpeningBookParityFixes:
    """Regression tests covering live bugs in app/training/opening_book.py."""

    def test_update_stats_handles_zero_times_used_without_zero_division(
        self, tmp_path: Path
    ) -> None:
        """update_stats on an opening with times_used==0 must not raise ZeroDivisionError."""
        book = OpeningBook("square8", 2, book_dir=str(tmp_path))
        book.add_openings([_make_opening("op_0", times_used=0)])

        book.update_stats("op_0", game_length=42, p1_won=True)
        assert book.openings[0].times_used == 1
        assert book.openings[0].avg_game_length == pytest.approx(42.0)
        assert book.openings[0].win_rate_p1 == pytest.approx(1.0)

        # Verify persisted across reload
        reloaded = OpeningBook("square8", 2, book_dir=str(tmp_path))
        assert reloaded.openings[0].times_used == 1
        assert reloaded.openings[0].avg_game_length == pytest.approx(42.0)

    def test_sample_opening_updates_sampling_weights_after_usage(self, tmp_path: Path) -> None:
        """sample_opening must recompute weights so heavily-used openings are down-weighted."""
        book = OpeningBook("square8", 2, book_dir=str(tmp_path))
        book.add_openings([
            _make_opening("op_a", moves=[{"player": 1, "to": "3,3", "move_type": "place_ring"}]),
            _make_opening("op_b", moves=[{"player": 1, "to": "4,4", "move_type": "place_ring"}]),
        ])
        assert book.weights[0] == pytest.approx(0.5)
        assert book.weights[1] == pytest.approx(0.5)

        with patch("numpy.random.choice", return_value=0):
            sampled = book.sample_opening()
        assert sampled is not None and sampled.opening_id == "op_a"
        # op_a was just used -> its weight must strictly drop below op_b's weight
        assert book.weights[0] < book.weights[1]

    def test_update_weights_handles_nan_negative_diversity_and_negative_usage(
        self, tmp_path: Path
    ) -> None:
        """Corrupted diversity_score/times_used must still yield valid finite non-negative probs."""
        book = OpeningBook("square8", 2, book_dir=str(tmp_path))
        book.openings = [
            _make_opening("op_nan", diversity_score=float("nan"), times_used=0),
            _make_opening("op_neg", diversity_score=-5.0, times_used=-10),
        ]
        book._update_weights()
        assert np.all(np.isfinite(book.weights))
        assert np.all(book.weights >= 0.0)
        assert float(book.weights.sum()) == pytest.approx(1.0)

    def test_opening_generator_serializes_canonical_move_fields(self) -> None:
        """OpeningGenerator must record canonical Move.to/from_pos/type, not None/'Move'."""
        gen = OpeningGenerator(board_type="square8", num_players=2, seed=42)
        openings = gen.generate_openings(count=1, min_moves=2, max_moves=2, unique_positions=False)
        assert len(openings) == 1
        first_move = openings[0].moves[0]
        assert first_move["to"] is not None
        assert first_move["move_type"] != "Move"
        assert first_move["move_type"] == "place_ring"

    def test_opening_book_skips_corrupt_json_row_on_load_and_copies_to_dict(
        self, tmp_path: Path
    ) -> None:
        """Corrupt JSON in SQLite must be skipped cleanly; Opening.to_dict must copy moves."""
        book = OpeningBook("square8", 2, book_dir=str(tmp_path))
        book.add_openings([_make_opening("valid_op")])

        # Inject a corrupted JSON row directly into SQLite
        with sqlite3.connect(str(book.db_path)) as conn:
            conn.execute(
                """
                INSERT INTO openings (opening_id, board_type, num_players, moves, move_count)
                VALUES ('corrupt_op', 'square8', 2, '{bad json', 1)
                """
            )
            conn.commit()

        reloaded = OpeningBook("square8", 2, book_dir=str(tmp_path))
        assert [o.opening_id for o in reloaded.openings] == ["valid_op"]

        # Opening.to_dict must return defensive copies of moves
        op = reloaded.openings[0]
        d = op.to_dict()
        d["moves"].clear()
        assert len(op.moves) == 1

    def test_opening_book_validates_get_unused_limit_and_generator_bounds(
        self, tmp_path: Path
    ) -> None:
        """Negative limit or invalid generator bounds must raise ValueError cleanly."""
        book = OpeningBook("square8", 2, book_dir=str(tmp_path))
        book.add_openings([_make_opening("op_1"), _make_opening("op_2")])

        assert book.get_unused_openings(limit=0) == []
        with pytest.raises(ValueError, match="limit"):
            book.get_unused_openings(limit=-1)

        gen = OpeningGenerator("square8", 2)
        with pytest.raises(ValueError, match="count"):
            gen.generate_openings(count=-1)
        with pytest.raises(ValueError, match="max_moves"):
            gen.generate_openings(count=1, min_moves=6, max_moves=2)

    def test_opening_book_get_stats_returns_plain_python_floats(self, tmp_path: Path) -> None:
        """get_stats must return plain Python floats (JSON-serializable) and skip non-finite."""
        book = OpeningBook("square8", 2, book_dir=str(tmp_path))
        book.add_openings([_make_opening("op_1")])
        stats = book.get_stats()
        assert type(stats["avg_moves"]) is float
        assert type(stats["avg_diversity"]) is float


class _MultiPlayerNet(nn.Module):
    def __init__(self, num_players: int = 4, policy_size: int = 16) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 16)
        self.value_head = nn.Linear(16, num_players)
        self.policy_head = nn.Linear(16, policy_size)

    def forward(self, x: torch.Tensor, globals_vec: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.relu(self.fc(x))
        return self.value_head(h), self.policy_head(h)


class TestTrainEpochParityFixes:
    """Regression tests covering live bugs in app/training/train_epoch.py."""

    def test_run_validation_loop_supports_multiplayer_value_targets(self) -> None:
        """Validation loop must support multi-player (B, num_players) value predictions & targets."""
        model = _MultiPlayerNet(num_players=4, policy_size=16)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        val_batch = (
            torch.randn(4, 8),
            torch.randn(4, 5),
            torch.randn(4, 4),  # 4-player value targets!
            torch.softmax(torch.randn(4, 16), dim=1),
        )
        ctx = EpochContext(
            model=model,
            optimizer=opt,
            train_loader=[],
            val_loader=[val_batch],
            device=torch.device("cpu"),
            config=EpochConfig(publish_events=False),
        )
        val_loss, acc = run_validation_loop(ctx)
        assert math.isfinite(val_loss)
        assert 0.0 <= acc <= 1.0

    def test_run_validation_loop_handles_amp_on_cpu_and_streaming_flag(self) -> None:
        """run_validation_loop must handle amp_enabled=True on CPU and forward is_streaming."""
        model = _MultiPlayerNet(num_players=1, policy_size=8)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        val_batch = (
            torch.randn(4, 8),
            torch.randn(4, 5),
            torch.randn(4, 1),
            torch.softmax(torch.randn(4, 8), dim=1),
        )
        ctx = EpochContext(
            model=model,
            optimizer=opt,
            train_loader=[],
            val_loader=[val_batch],
            device=torch.device("cpu"),
            config=EpochConfig(publish_events=False),
            amp_enabled=True,
            amp_dtype=torch.float16,
            is_streaming=True,
        )
        seen_streaming: list[bool] = []
        orig_parse = te.parse_batch

        def _spy_parse(batch_data: object, *, is_streaming: bool = False, **kw: object) -> object:
            seen_streaming.append(is_streaming)
            return orig_parse(batch_data, is_streaming=False)

        with patch.object(te, "parse_batch", side_effect=_spy_parse):
            val_loss, _ = run_validation_loop(ctx)

        assert math.isfinite(val_loss)
        assert seen_streaming == [True]

    def test_run_training_epoch_steps_epoch_scheduler_when_val_loader_is_none(self) -> None:
        """epoch_scheduler.step() must still run even when val_loader is None."""
        model = _MultiPlayerNet(num_players=1, policy_size=8)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        train_batch = (
            torch.randn(4, 8),
            torch.randn(4, 5),
            torch.randn(4, 1),
            torch.softmax(torch.randn(4, 8), dim=1),
        )
        ctx = EpochContext(
            model=model,
            optimizer=opt,
            train_loader=[train_batch],
            val_loader=None,
            device=torch.device("cpu"),
            config=EpochConfig(publish_events=False),
            epoch_scheduler=sched,
        )
        res = run_training_epoch(ctx, epoch=0)
        assert res.val_loss is None
        assert res.learning_rate == pytest.approx(0.05)

    def test_step_schedulers_preserves_distinct_param_group_lrs_and_guards_nan_scale(self) -> None:
        """Curriculum LR scaling must scale each param group independently and ignore NaN/non-positive scale."""
        model = _MultiPlayerNet(num_players=1, policy_size=8)
        opt = torch.optim.SGD([
            {"params": list(model.fc.parameters()), "lr": 0.001},
            {"params": list(model.policy_head.parameters()), "lr": 0.01},
        ])
        facade = SimpleNamespace(
            config=SimpleNamespace(enable_curriculum_lr=True),
            get_curriculum_lr_scale=lambda: 2.0,
        )
        ctx = EpochContext(
            model=model,
            optimizer=opt,
            train_loader=[],
            val_loader=None,
            device=torch.device("cpu"),
            config=EpochConfig(publish_events=False),
            training_facade=facade,
        )
        step_schedulers(ctx, val_loss=0.5, epoch=0)
        assert opt.param_groups[0]["lr"] == pytest.approx(0.002)
        assert opt.param_groups[1]["lr"] == pytest.approx(0.02)

        # NaN or negative scale must NOT corrupt optimizer learning rates
        facade.get_curriculum_lr_scale = lambda: float("nan")
        step_schedulers(ctx, val_loss=0.5, epoch=1)
        assert opt.param_groups[0]["lr"] == pytest.approx(0.002)
        assert opt.param_groups[1]["lr"] == pytest.approx(0.02)

    def test_early_stop_state_ignores_negative_inf_and_nan_losses(self) -> None:
        """Non-finite losses (-inf / NaN) must not overwrite EarlyStopState.best_loss."""
        es = EarlyStopState()
        assert es.update(float("-inf"), epoch=0) is False
        assert es.best_loss == float("inf")
        assert es.epochs_without_improvement == 1

        assert es.update(float("nan"), epoch=1) is False
        assert es.best_loss == float("inf")
        assert es.epochs_without_improvement == 2

        # Subsequent finite loss must still register as an improvement
        assert es.update(0.5, epoch=2) is True
        assert es.best_loss == pytest.approx(0.5)
        assert es.epochs_without_improvement == 0

    def test_run_train_loop_skips_non_finite_step_loss_and_grad_norm(self) -> None:
        """Non-finite step loss/grad_norm must not poison epoch avg_loss or grad_norms."""
        model = _MultiPlayerNet(num_players=1, policy_size=8)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        ctx = EpochContext(
            model=model,
            optimizer=opt,
            train_loader=[MagicMock(), MagicMock()],
            val_loader=None,
            device=torch.device("cpu"),
            config=EpochConfig(publish_events=False, log_interval=10),
        )
        step_ctx = ctx.create_step_context()
        fake_results = [
            TrainStepResult(
                loss=float("nan"),
                value_loss=float("nan"),
                policy_loss=0.0,
                skipped=False,
                grad_norm=float("inf"),
            ),
            TrainStepResult(
                loss=0.5,
                value_loss=0.25,
                policy_loss=0.25,
                skipped=False,
                grad_norm=1.2,
            ),
        ]
        with patch.object(te, "run_training_step", side_effect=fake_results):
            avg_loss, processed, skipped, grad_norms = run_train_loop(ctx, step_ctx, epoch=0)

        assert processed == 1
        assert skipped == 1
        assert avg_loss == pytest.approx(0.5)
        assert grad_norms == [1.2]

    def test_epoch_config_validates_bounds_preventing_zero_division(self) -> None:
        """EpochConfig must reject zero validate_every_n_epochs/log_interval/batch_size or invalid patience/min_delta."""
        with pytest.raises(ValueError, match="validate_every_n_epochs"):
            EpochConfig(validate_every_n_epochs=0)
        with pytest.raises(ValueError, match="log_interval"):
            EpochConfig(log_interval=0)
        with pytest.raises(ValueError, match="batch_size"):
            EpochConfig(batch_size=0)
        with pytest.raises(ValueError, match="patience"):
            EpochConfig(patience=-1)
        with pytest.raises(ValueError, match="min_delta"):
            EpochConfig(min_delta=float("nan"))
