"""Regression tests for lr_finder.py and enhancements/evaluation_feedback.py."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app.training.enhancements.evaluation_feedback import EvaluationFeedbackHandler
from app.training.lr_finder import LRFinder


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _ParameterlessNet(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _make_loader(n: int = 16, batch_size: int = 4) -> DataLoader:
    x = torch.randn(n, 4)
    y = torch.randn(n, 2)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)


class TestLRFinderRegressions:
    def test_range_test_restores_model_optimizer_and_eval_mode_on_exception(self):
        """If _train_step fails mid-run, model weights, optimizer LR, and training mode must be restored."""
        torch.manual_seed(0)
        model = _TinyNet()
        model.eval()
        orig_weight = model.linear.weight.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        finder = LRFinder(model, optimizer, nn.MSELoss())

        calls = {"n": 0}
        real_step = finder._train_step

        def flaky_step(batch):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("boom during range_test")
            return real_step(batch)

        finder._train_step = flaky_step  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="boom during range_test"):
            finder.range_test(_make_loader(), min_lr=1e-4, max_lr=1.0, num_iter=5)

        assert torch.allclose(model.linear.weight, orig_weight)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(0.01)
        assert model.training is False

    def test_range_test_stops_on_nan_loss_and_excludes_nan_from_best_lr(self):
        """NaN loss must trigger early stop and never become best_lr/suggested_lr."""
        model = _TinyNet()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        finder = LRFinder(model, optimizer, nn.MSELoss())

        losses_seq = iter([2.0, 1.5, 1.0, 0.8, float("nan"), 0.5, 0.4, 0.3])
        finder._train_step = lambda _batch: next(losses_seq)  # type: ignore[method-assign]

        result = finder.range_test(_make_loader(32), min_lr=1e-4, max_lr=1.0, num_iter=8)
        # Must stop on NaN (iteration 4) rather than running all 8 iterations
        assert len(result.losses) <= 4
        assert all(math.isfinite(loss) for loss in result.losses)
        assert math.isfinite(result.best_lr)
        assert math.isfinite(result.steepest_lr)
        assert math.isfinite(result.suggested_lr)
        assert 1e-4 <= result.suggested_lr <= result.best_lr

    def test_range_test_does_not_falsely_diverge_on_negative_losses(self):
        """Negative losses (e.g. NLL / value objectives) must not falsely stop on iteration 0."""
        model = _TinyNet()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        finder = LRFinder(model, optimizer, nn.MSELoss())

        losses_seq = iter([-1.0, -1.5, -2.0, -2.5, -3.0, -3.5])
        finder._train_step = lambda _batch: next(losses_seq)  # type: ignore[method-assign]

        result = finder.range_test(_make_loader(24), min_lr=1e-4, max_lr=1.0, num_iter=6)
        assert len(result.losses) == 6

    def test_range_test_validates_inputs_and_empty_loader(self):
        """Invalid LR bounds, non-positive num_iter, bad step_mode, or empty loader must raise ValueError."""
        model = _TinyNet()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        finder = LRFinder(model, optimizer, nn.MSELoss())
        loader = _make_loader()

        with pytest.raises(ValueError, match="min_lr"):
            finder.range_test(loader, min_lr=0.0, max_lr=1.0, num_iter=4)
        with pytest.raises(ValueError, match="max_lr"):
            finder.range_test(loader, min_lr=1.0, max_lr=0.5, num_iter=4)
        with pytest.raises(ValueError, match="num_iter"):
            finder.range_test(loader, min_lr=1e-4, max_lr=1.0, num_iter=-1)
        with pytest.raises(ValueError, match="step_mode"):
            finder.range_test(loader, min_lr=1e-4, max_lr=1.0, num_iter=4, step_mode="cosine")

        empty_loader = DataLoader(TensorDataset(torch.empty(0, 4), torch.empty(0, 2)), batch_size=4)
        with pytest.raises(ValueError, match=r"empty|num_iter"):
            finder.range_test(empty_loader, min_lr=1e-4, max_lr=1.0)

    def test_init_parameterless_model_defaults_to_cpu(self):
        """Models with no parameters must default device to CPU instead of raising StopIteration."""
        model = _ParameterlessNet()
        # Use a dummy tensor parameter for the optimizer while passing parameterless model
        dummy_param = nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.SGD([dummy_param], lr=0.01)
        finder = LRFinder(model, optimizer, nn.MSELoss(), device=None)
        assert finder.device == torch.device("cpu")

    def test_analyze_results_handles_nan_and_duplicate_lrs(self):
        """_analyze_results must filter non-finite losses and handle duplicate LRs cleanly."""
        model = _TinyNet()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        finder = LRFinder(model, optimizer, nn.MSELoss())

        res = finder._analyze_results(
            lrs=[1e-4, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],
            losses=[2.0, 1.9, 1.2, 0.6, float("nan"), float("inf")],
            min_lr=1e-4,
            max_lr=1.0,
        )
        assert math.isfinite(res.best_lr) and res.best_lr == pytest.approx(1e-2)
        assert math.isfinite(res.steepest_lr)
        assert math.isfinite(res.suggested_lr)
        assert 1e-4 <= res.suggested_lr <= res.best_lr


class TestEvaluationFeedbackRegressions:
    def test_record_elo_rejects_nan_inf_and_non_numeric_without_poisoning_history(self):
        """Non-finite or None Elo values must be ignored instead of crashing or poisoning trends."""
        model = _TinyNet()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        handler = EvaluationFeedbackHandler(optimizer, config_key="hex8_2p")

        handler._record_elo(1500.0)
        handler._record_elo(float("nan"))
        handler._record_elo(float("inf"))
        handler._record_elo(None)  # type: ignore[arg-type]
        handler._record_elo(1530.0)

        assert handler.get_elo_history() == [1500.0, 1530.0]
        assert handler.should_adjust_lr() is True
        # Rising trend (+30 >= +10) -> lr_increase_factor (1.1)
        new_lr = handler.apply_lr_adjustment(current_epoch=1)
        assert new_lr == pytest.approx(1.1e-4)

    def test_event_handlers_reject_nan_inf_nonpositive_lr_and_non_dict_payload(self, monkeypatch):
        """Event handlers must ignore NaN/Inf/<=0 LR updates, non-dict payloads, and None elo_delta."""
        model = _TinyNet()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        handler = EvaluationFeedbackHandler(optimizer, config_key="hex8_2p", min_lr=1e-6, max_lr=1e-3)

        registered: dict[str, list] = {}

        class _FakeRouter:
            pass

        def fake_subscribe(event_type, cb):
            registered.setdefault(getattr(event_type, "name", str(event_type)), []).append(cb)

        import app.coordination.event_router as er

        monkeypatch.setattr(er, "get_router", lambda: _FakeRouter())
        monkeypatch.setattr(er, "subscribe", fake_subscribe)
        assert handler.subscribe() is True

        on_eval = registered["EVALUATION_COMPLETED"][0]
        on_hp = registered["HYPERPARAMETER_UPDATED"][0]
        on_adapt = registered["ADAPTIVE_PARAMS_CHANGED"][0]

        # Non-dict / None payloads must not crash
        on_eval(SimpleNamespace(payload=None))
        on_hp(SimpleNamespace(payload="bad-payload"))
        on_adapt(SimpleNamespace(payload=123))

        # NaN / Inf / non-positive LR or multiplier must NOT change optimizer LR
        for bad_val in (float("nan"), float("inf"), float("-inf"), 0.0, -0.5):
            on_hp({"config": "hex8_2p", "parameter": "learning_rate", "new_value": bad_val})
            assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)
            on_hp({"config": "hex8_2p", "parameter": "lr_multiplier", "new_value": bad_val})
            assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)
            on_adapt({"config_key": "hex8_2p", "parameter": "learning_rate", "new_value": bad_val, "elo_delta": None})
            assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)

        # Valid adaptive update with elo_delta=None must succeed without formatting TypeError
        on_adapt({"config_key": "hex8_2p", "parameter": "learning_rate", "new_value": 2e-4, "elo_delta": None})
        assert optimizer.param_groups[0]["lr"] == pytest.approx(2e-4)

        # EVALUATION_COMPLETED using config_key (instead of config) must be recognized
        on_eval({"config_key": "hex8_2p", "elo": 1500.0})
        on_eval({"config_key": "hex8_2p", "elo": 1525.0})
        assert handler.get_elo_history() == [1500.0, 1525.0]

    def test_init_validates_lr_bounds_window_and_thresholds(self):
        """Invalid LR bounds, window < 2, or inverted thresholds must raise ValueError."""
        model = _TinyNet()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)

        with pytest.raises(ValueError, match="min_lr"):
            EvaluationFeedbackHandler(optimizer, "hex8_2p", min_lr=0.0)
        with pytest.raises(ValueError, match="max_lr"):
            EvaluationFeedbackHandler(optimizer, "hex8_2p", min_lr=1e-3, max_lr=1e-4)
        with pytest.raises(ValueError, match="elo_history_window"):
            EvaluationFeedbackHandler(optimizer, "hex8_2p", elo_history_window=1)
        with pytest.raises(ValueError, match="threshold"):
            EvaluationFeedbackHandler(
                optimizer,
                "hex8_2p",
                elo_rising_threshold=-5.0,
                elo_falling_threshold=5.0,
            )

    def test_get_status_returns_defensive_elo_history_copy(self):
        """Mutating get_status()['elo_history'] must not corrupt internal state."""
        model = _TinyNet()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        handler = EvaluationFeedbackHandler(optimizer, config_key="hex8_2p")
        handler._record_elo(1500.0)

        status = handler.get_status()
        status["elo_history"].append(9999.0)
        assert handler.get_elo_history() == [1500.0]

    def test_empty_param_groups_does_not_raise_index_error(self):
        """Empty optimizer.param_groups must not crash get_current_lr or apply_lr_adjustment."""
        fake_opt = SimpleNamespace(param_groups=[])
        handler = EvaluationFeedbackHandler(fake_opt, config_key="hex8_2p")  # type: ignore[arg-type]
        handler._record_elo(1500.0)
        handler._record_elo(1550.0)

        assert handler.get_current_lr() == 0.0
        assert handler.apply_lr_adjustment(current_epoch=1) is None
