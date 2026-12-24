"""The GPU tuning scripts must tune weights that the simulated games read."""

from __future__ import annotations

import importlib
from unittest.mock import patch

import pytest

from app.ai.gpu_selection import _DEFAULT_WEIGHTS, GPU_TUNABLE_WEIGHTS, _get_weight
from app.ai.heuristic_weights import HEURISTIC_V1_AGGRESSIVE, HEURISTIC_V1_BALANCED

STRATEGY_KEYS = [key for key in _DEFAULT_WEIGHTS if key != "noise"]


def _weights_used(weights: dict[str, float]) -> list[float]:
    """The strategy weights the move selection takes from this mapping."""
    return [_get_weight(weights, key, _DEFAULT_WEIGHTS[key]) for key in STRATEGY_KEYS]


def _load(script: str):
    pytest.importorskip("evotorch" if "evotorch" in script else "cma")
    return importlib.import_module(f"scripts.{script}")


@pytest.mark.parametrize("script", ["run_gpu_cmaes", "run_distributed_gpu_cmaes", "run_evotorch_cmaes"])
def test_every_tuned_weight_changes_what_the_games_use(script: str) -> None:
    module = _load(script)
    start = module.DEFAULT_WEIGHTS
    assert _weights_used(start) == [_DEFAULT_WEIGHTS[key] for key in STRATEGY_KEYS]
    for name in module.WEIGHT_NAMES:
        assert _weights_used({**start, name: start[name] + 1.0}) != _weights_used(start), name


def test_unified_script_passes_weights_the_games_can_read() -> None:
    module = importlib.import_module("scripts.run_unified_cmaes")
    seen = {}

    def fake_games(**kwargs):
        seen.update(kwargs)
        return 0.5

    with patch.object(module, "evaluate_candidate_fitness_gpu", fake_games):
        module.evaluate_fitness_gpu(
            dict(HEURISTIC_V1_AGGRESSIVE), dict(HEURISTIC_V1_BALANCED), "square8", 2, 4, device="cpu"
        )

    for passed, profile in [
        (seen["candidate_weights"], HEURISTIC_V1_AGGRESSIVE),
        (seen["opponent_weights"], HEURISTIC_V1_BALANCED),
    ]:
        assert _weights_used(passed) == [profile[name] for name in GPU_TUNABLE_WEIGHTS]


class _Stop(Exception):
    """Ends a tuning run once its search limits are known."""


@pytest.mark.parametrize("script", ["run_gpu_cmaes", "run_distributed_gpu_cmaes"])
def test_tuning_may_try_negative_weights(script: str, tmp_path, monkeypatch) -> None:
    module = _load(script)
    seen = {}

    def fake_strategy(x0, sigma, options):
        seen.update(options)
        raise _Stop

    monkeypatch.setattr("cma.CMAEvolutionStrategy", fake_strategy)
    monkeypatch.setattr(module, "benchmark_parallel_games", lambda **_: {"games_per_second": [1.0]})
    kwargs = {
        "board_type": "square8",
        "num_players": 2,
        "generations": 1,
        "population_size": 4,
        "games_per_eval": 2,
        "output_dir": str(tmp_path),
    }
    with pytest.raises(_Stop):
        if script == "run_gpu_cmaes":
            module.run_gpu_cmaes(**kwargs)
        else:
            monkeypatch.setattr(module, "require_cluster_auth_token", lambda: "token")
            monkeypatch.setattr(
                module.DistributedCoordinator, "check_workers", lambda self: {"worker": {"status": "healthy"}}
            )
            module.run_distributed_cmaes(worker_urls=["http://worker"], **kwargs)

    lower, upper = seen["bounds"]
    assert lower < 0 < upper


def test_evotorch_tuning_may_try_negative_weights() -> None:
    module = _load("run_evotorch_cmaes")
    problem = module.HeuristicOptimizationProblem(games_per_eval=2, device=module.torch.device("cpu"))
    assert float(problem.initial_lower_bounds.max()) < 0 < float(problem.initial_upper_bounds.min())
