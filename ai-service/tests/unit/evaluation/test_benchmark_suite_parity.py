"""Focused parity and edge-case tests for app.evaluation.benchmark_suite."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from app.evaluation.benchmark_suite import (
    Benchmark,
    BenchmarkCategory,
    BenchmarkResult,
    BenchmarkSuite,
    BenchmarkSuiteResult,
    InferenceBenchmark,
    MCTSBenchmark,
    MemoryBenchmark,
    PolicyAccuracyBenchmark,
    RobustnessBenchmark,
    ValueAccuracyBenchmark,
)


class _SimplePolicyValueModel(nn.Module):
    def __init__(self, policy_logits: list[float], value: float):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self._policy = torch.tensor([policy_logits], dtype=torch.float32)
        self._value = torch.tensor([[value]], dtype=torch.float32)
        self.input_shape = (2, 2, 2)

    def forward(self, x: torch.Tensor):
        batch = x.shape[0]
        return self._policy.expand(batch, -1), self._value.expand(batch, -1)


def test_failed_benchmark_not_rewarded_in_aggregate_or_comparison():
    class CrashingBench(Benchmark):
        def __init__(self):
            super().__init__("crash_bench", BenchmarkCategory.QUALITY)

        def run(self, model, **kwargs) -> BenchmarkResult:
            raise RuntimeError("boom")

    suite = BenchmarkSuite("err_suite")
    suite.add_benchmark(CrashingBench())
    failed_res = suite.run(object(), model_id="broken")

    assert failed_res.compute_aggregate_score() == 0.0

    healthy_res = BenchmarkSuiteResult(
        suite_name="err_suite",
        model_id="healthy",
        results=[
            BenchmarkResult(
                benchmark_name="crash_bench",
                category=BenchmarkCategory.QUALITY,
                score=0.25,
                unit="mse",
                higher_is_better=False,
            )
        ],
    )
    comp = suite.compare_models(failed_res, healthy_res)
    assert comp["benchmark_comparisons"]["crash_bench"]["winner"] == "b"
    assert comp["aggregate_comparison"]["overall_winner"] == "b"


def test_aggregate_score_handles_negative_and_non_finite_scores():
    suite_res = BenchmarkSuiteResult(
        suite_name="edge_suite",
        model_id="m1",
        results=[
            BenchmarkResult(
                benchmark_name="neg_lower_better",
                category=BenchmarkCategory.QUALITY,
                score=-1.0,  # Previously ZeroDivisionError: 1 / (1 + (-1))
                unit="loss",
                higher_is_better=False,
            ),
            BenchmarkResult(
                benchmark_name="nan_metric",
                category=BenchmarkCategory.QUALITY,
                score=float("nan"),
                unit="accuracy",
                higher_is_better=True,
            ),
            BenchmarkResult(
                benchmark_name="ok_metric",
                category=BenchmarkCategory.QUALITY,
                score=0.8,
                unit="accuracy",
                higher_is_better=True,
            ),
        ],
    )
    agg = suite_res.compute_aggregate_score()
    assert math.isfinite(agg)
    assert agg > 0.0


def test_inference_benchmark_validates_params_and_falls_back_when_no_batch_1():
    with pytest.raises(ValueError, match="benchmark_iterations"):
        InferenceBenchmark(batch_sizes=[1], benchmark_iterations=0)
    with pytest.raises(ValueError, match="warmup_iterations"):
        InferenceBenchmark(batch_sizes=[1], warmup_iterations=-1)
    with pytest.raises(ValueError, match="batch_sizes"):
        InferenceBenchmark(batch_sizes=[0, -2])

    model = _SimplePolicyValueModel([0.1, 0.9], 0.5)
    bench = InferenceBenchmark(batch_sizes=[4, 8], warmup_iterations=0, benchmark_iterations=2)
    res = bench.run(model, device="cpu")
    assert res.score > 0.0
    assert res.score == pytest.approx(res.details["batch_4"]["throughput"])


def test_memory_benchmark_uses_actual_parameter_element_size():
    class HalfModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1024 * 1024, dtype=torch.float16))

    res = MemoryBenchmark(batch_sizes=[1]).run(HalfModel(), device="cpu")
    # 1M float16 params = 2 MB (not 4 MB assumed float32)
    assert res.score == pytest.approx(2.0)
    assert res.details["param_memory_mb"] == pytest.approx(2.0)


def test_policy_accuracy_handles_single_action_good_moves_and_nan():
    # Single-action policy (shape (1, 1)) previously squeezed to scalar float -> TypeError
    model = _SimplePolicyValueModel([1.0], 0.0)
    bench = PolicyAccuracyBenchmark(
        test_positions=[{"state": torch.zeros(2, 2, 2), "best_move": 0}]
    )
    res = bench.run(model, device="cpu")
    assert res.details["total"] == 1
    assert res.score == pytest.approx(1.0)

    # good_moves should be recorded in details['good_move_accuracy']
    model2 = _SimplePolicyValueModel([0.2, 0.8, 0.1], 0.0)
    bench2 = PolicyAccuracyBenchmark(
        test_positions=[
            {"state": torch.zeros(2, 2, 2), "best_move": 0, "good_moves": [0, 1]}
        ]
    )
    res2 = bench2.run(model2, device="cpu")
    assert res2.score == pytest.approx(0.0)
    assert res2.details["good_move_accuracy"] == pytest.approx(1.0)


def test_value_accuracy_draw_sign_not_confused_with_loss():
    # Model predicts -0.95 (strong loss) on a 0.0 draw -> MUST NOT count as correct sign!
    model = _SimplePolicyValueModel([0.5, 0.5], -0.95)
    bench = ValueAccuracyBenchmark(
        test_positions=[
            {"state": torch.zeros(2, 2, 2), "value": 0.0},
        ]
    )
    res = bench.run(model, device="cpu")
    assert res.details["total"] == 1
    assert res.details["sign_accuracy"] == pytest.approx(0.0)

    # Model predicts 0.0 (draw) on a -1.0 loss -> MUST NOT count as correct sign!
    model_draw = _SimplePolicyValueModel([0.5, 0.5], 0.0)
    res_loss = ValueAccuracyBenchmark(
        test_positions=[{"state": torch.zeros(2, 2, 2), "value": -1.0}]
    ).run(model_draw, device="cpu")
    assert res_loss.details["sign_accuracy"] == pytest.approx(0.0)


def test_policy_and_value_accuracy_surface_nan_instead_of_hiding(tmp_path):
    # Policy benchmark must NOT hide NaN (or let sorted() award index 0 on NaN)
    model_nan_pol = _SimplePolicyValueModel([float("nan"), 0.9], 0.0)
    pol_res = PolicyAccuracyBenchmark(
        test_positions=[{"state": torch.zeros(2, 2, 2), "best_move": 0}]
    ).run(model_nan_pol, device="cpu")
    assert pol_res.details["total"] == 1
    assert pol_res.details["non_finite"] == 1
    assert math.isnan(pol_res.score)

    # Value benchmark must NOT hide NaN by reporting MSE=0.0
    model_nan_val = _SimplePolicyValueModel([0.5, 0.5], float("nan"))
    val_res = ValueAccuracyBenchmark(
        test_positions=[{"state": torch.zeros(2, 2, 2), "value": 1.0}]
    ).run(model_nan_val, device="cpu")
    assert val_res.details["total"] == 1
    assert val_res.details["non_finite"] == 1
    assert math.isnan(val_res.score)
    assert math.isnan(val_res.details["rmse"])

    # Even mixed valid + NaN positions must keep NaN visible and fail save_results(allow_nan=False)
    class _MixedNanModel(nn.Module):
        def __init__(self):
            super().__init__()
            self._calls = 0

        def forward(self, x: torch.Tensor):
            self._calls += 1
            if self._calls == 1:
                return torch.tensor([[0.9, 0.1]]), torch.tensor([[1.0]])
            return torch.tensor([[float("nan"), 0.1]]), torch.tensor([[float("nan")]])

    mixed_positions = [
        {"state": torch.zeros(2, 2, 2), "best_move": 0, "value": 1.0},
        {"state": torch.zeros(2, 2, 2), "best_move": 0, "value": 1.0},
    ]
    mixed_val = ValueAccuracyBenchmark(test_positions=mixed_positions).run(_MixedNanModel(), device="cpu")
    assert mixed_val.details["total"] == 2
    assert mixed_val.details["non_finite"] == 1
    assert math.isnan(mixed_val.score)

    suite = BenchmarkSuite("nan_guard")
    suite_res = BenchmarkSuiteResult(suite_name="nan_guard", model_id="broken", results=[pol_res, val_res])
    with pytest.raises(ValueError):
        suite.save_results(suite_res, str(tmp_path / "broken.json"))


def test_mcts_benchmark_handles_empty_search_iterations():
    class DummyMCTS:
        def __init__(self, model, num_simulations):
            self.num_simulations = num_simulations

        def search(self, state):
            return 0

    bench = MCTSBenchmark(
        search_iterations=[],
        test_positions=[{"state": [0.0], "best_move": 0}],
    )
    res = bench.run(object(), mcts_class=DummyMCTS)
    assert res.score == 0.0
    assert res.details == {}


def test_robustness_benchmark_actually_adds_noise_to_torch_tensors():
    bench = RobustnessBenchmark(
        test_positions=[{"state": torch.zeros(4)}],
        noise_levels=[1.0],
    )
    state = torch.zeros(18, 8, 8)
    noisy = bench._add_noise(state, noise_level=1.0)
    assert isinstance(noisy, torch.Tensor)
    assert not torch.equal(noisy, state)

    # A sensitive model that flips move whenever input is perturbed away from zero
    class SensitiveModel(nn.Module):
        def forward(self, x: torch.Tensor):
            mag = x.abs().sum(dim=tuple(range(1, x.ndim)))
            p0 = (mag <= 1e-6).float()
            p1 = (mag > 1e-6).float()
            return torch.stack([p0, p1], dim=1)

    torch.manual_seed(0)
    res = bench.run(SensitiveModel(), device="cpu")
    assert res.score < 1.0


def test_robustness_benchmark_validates_negative_noise_level():
    with pytest.raises(ValueError, match="noise_levels"):
        RobustnessBenchmark(noise_levels=[-0.1])


def test_compare_models_handles_nan_scores_without_false_tie():
    suite = BenchmarkSuite("cmp")
    res_a = BenchmarkSuiteResult(
        suite_name="cmp",
        model_id="a",
        results=[
            BenchmarkResult("acc", BenchmarkCategory.QUALITY, float("nan"), "acc", True)
        ],
    )
    res_b = BenchmarkSuiteResult(
        suite_name="cmp",
        model_id="b",
        results=[
            BenchmarkResult("acc", BenchmarkCategory.QUALITY, 0.75, "acc", True)
        ],
    )
    comp = suite.compare_models(res_a, res_b)
    assert comp["benchmark_comparisons"]["acc"]["winner"] == "b"
    assert comp["aggregate_comparison"]["overall_winner"] == "b"


def test_save_and_load_results_atomic_and_rejects_nan_or_corrupt_json(tmp_path: Path):
    suite = BenchmarkSuite("io_suite")
    bad_res = BenchmarkSuiteResult(
        suite_name="io_suite",
        model_id="bad",
        results=[
            BenchmarkResult("acc", BenchmarkCategory.QUALITY, float("nan"), "acc", True)
        ],
    )
    out_path = tmp_path / "results.json"
    with pytest.raises(ValueError):
        suite.save_results(bad_res, out_path)
    assert not out_path.exists()

    # Corrupt non-dict JSON raises ValueError cleanly
    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text(json.dumps([1, 2, 3]))
    with pytest.raises(ValueError, match="dict"):
        suite.load_results(corrupt_path)

    # Valid roundtrip uses atomic os.replace
    good_res = BenchmarkSuiteResult(
        suite_name="io_suite",
        model_id="good",
        results=[
            BenchmarkResult("acc", BenchmarkCategory.QUALITY, 0.9, "acc", True)
        ],
    )
    with patch("os.replace", wraps=__import__("os").replace) as mock_replace:
        suite.save_results(good_res, out_path)
        assert mock_replace.call_count == 1
    loaded = suite.load_results(out_path)
    assert loaded.model_id == "good"
    assert loaded.get_score("acc") == pytest.approx(0.9)
