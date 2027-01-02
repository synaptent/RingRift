"""Regression tests for atomic JSON writes in GPU/EvoTorch CMA-ES, genetic search, and hyperparameter tuning scripts."""

from __future__ import annotations

import builtins
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from scripts import (
    run_genetic_heuristic_search,
    run_gpu_cmaes,
    tune_hyperparameters,
)


class _PartialFailStream:
    """Wrap a text file handle so writing truncates/writes partial JSON then raises OSError."""

    def __init__(self, inner):
        self._inner = inner
        self._failed = False

    def write(self, data: str) -> int:
        if not self._failed and data:
            self._failed = True
            self._inner.write(data[:10])
            self._inner.flush()
            raise OSError("simulated disk full during JSON write")
        return self._inner.write(data)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._inner.__exit__(exc_type, exc, tb)


def _patch_write_failure(monkeypatch: pytest.MonkeyPatch, target_dir: Path, fail_on_write: int = 1):
    """Fail the Nth text write open inside target_dir (direct or atomic staging)."""
    real_open = builtins.open
    real_path_open = Path.open
    resolved_dir = target_dir.resolve()
    write_calls = {"count": 0}

    def _should_fail(path: Path, mode: str) -> bool:
        if "w" not in mode or "b" in mode:
            return False
        resolved = path.resolve()
        in_direct_dir = resolved.parent == resolved_dir
        in_staging_dir = (
            resolved.parent.parent == resolved_dir
            and resolved.parent.name.startswith(".atomic-")
        )
        if not (in_direct_dir or in_staging_dir):
            return False
        write_calls["count"] += 1
        return write_calls["count"] == fail_on_write

    def failing_open(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        if isinstance(file, (str, Path)) and _should_fail(Path(file), mode):
            return _PartialFailStream(handle)
        return handle

    def failing_path_open(self: Path, mode="r", *args, **kwargs):
        handle = real_path_open(self, mode, *args, **kwargs)
        if _should_fail(self, mode):
            return _PartialFailStream(handle)
        return handle

    monkeypatch.setattr(builtins, "open", failing_open)
    monkeypatch.setattr(Path, "open", failing_path_open)
    return write_calls


def _assert_no_atomic_leftovers(directory: Path) -> None:
    assert list(directory.glob(".atomic-*")) == []


def test_run_gpu_cmaes_atomic_writes_preserve_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_file = tmp_path / "checkpoint_gen001.json"
    results_file = tmp_path / "final_results.json"
    prior_ckpt = {"generation": 0, "fitness": 0.1}
    prior_results = {"generations_completed": 0, "best_fitness": 0.1}
    ckpt_file.write_text(json.dumps(prior_ckpt), encoding="utf-8")
    results_file.write_text(json.dumps(prior_results), encoding="utf-8")

    class _FakeES:
        def __init__(self, x0, sigma, opts):
            self._x0 = np.asarray(x0, dtype=float)

        def ask(self):
            return [self._x0.copy()]

        def tell(self, solutions, scores):
            return None

        def stop(self):
            return False

    class _FakeEvaluator:
        def __init__(self, **_kwargs):
            pass

        def evaluate_population(self, solutions):
            return [0.75 for _ in solutions], {
                "mean_fitness": 0.75,
                "std_fitness": 0.0,
                "total_games": 4,
                "games_per_second": 10.0,
            }

    fake_cma = SimpleNamespace(CMAEvolutionStrategy=_FakeES)

    def _run_once():
        with patch.dict(sys.modules, {"cma": fake_cma}):
            return run_gpu_cmaes.run_gpu_cmaes(
                board_type="square8",
                num_players=2,
                generations=1,
                population_size=1,
                games_per_eval=2,
                output_dir=str(tmp_path),
            )

    for fail_index, target_file, prior_data in (
        (1, ckpt_file, prior_ckpt),
        (2, results_file, prior_results),
    ):
        monkeypatch.undo()
        monkeypatch.setattr(run_gpu_cmaes, "GPUFitnessEvaluator", _FakeEvaluator)
        monkeypatch.setattr(
            run_gpu_cmaes,
            "benchmark_parallel_games",
            lambda **_kwargs: {"games_per_second": [10.0]},
        )
        _patch_write_failure(monkeypatch, tmp_path, fail_on_write=fail_index)
        with pytest.raises(OSError, match="simulated disk full"):
            _run_once()
        assert json.loads(target_file.read_text(encoding="utf-8")) == prior_data
        _assert_no_atomic_leftovers(tmp_path)

    monkeypatch.undo()
    monkeypatch.setattr(run_gpu_cmaes, "GPUFitnessEvaluator", _FakeEvaluator)
    monkeypatch.setattr(
        run_gpu_cmaes,
        "benchmark_parallel_games",
        lambda **_kwargs: {"games_per_second": [10.0]},
    )
    res = _run_once()
    assert res["best_fitness"] == pytest.approx(0.75)
    assert json.loads(ckpt_file.read_text(encoding="utf-8"))["generation"] == 1
    assert json.loads(results_file.read_text(encoding="utf-8"))["best_fitness"] == pytest.approx(0.75)
    _assert_no_atomic_leftovers(tmp_path)


def test_run_evotorch_cmaes_atomic_writes_preserve_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_evotorch = ModuleType("evotorch")
    fake_evotorch.__version__ = "0.0-test"

    class _BaseProblem:
        pass

    fake_evotorch.Problem = _BaseProblem
    fake_algos = ModuleType("evotorch.algorithms")
    fake_algos.CMAES = object
    fake_logging = ModuleType("evotorch.logging")
    fake_logging.StdOutLogger = lambda _s: None

    with patch.dict(
        sys.modules,
        {
            "evotorch": fake_evotorch,
            "evotorch.algorithms": fake_algos,
            "evotorch.logging": fake_logging,
        },
    ):
        sys.modules.pop("scripts.run_evotorch_cmaes", None)
        run_evotorch_cmaes = importlib.import_module("scripts.run_evotorch_cmaes")

    ckpt_file = tmp_path / "checkpoint_gen001.json"
    results_file = tmp_path / "final_results.json"
    prior_ckpt = {"generation": 0, "fitness": 0.1}
    prior_results = {"generations_completed": 0, "best_fitness": 0.1}
    ckpt_file.write_text(json.dumps(prior_ckpt), encoding="utf-8")
    results_file.write_text(json.dumps(prior_results), encoding="utf-8")

    class _FakeProblem:
        def __init__(self, **_kwargs):
            self.total_games = 6

    class _FakeSearcher:
        def __init__(self, _problem, **_kwargs):
            self.status = {"best_eval": 0.8, "mean_eval": 0.7, "best": None}

        def step(self):
            return None

    def _patch_evo() -> None:
        monkeypatch.setattr(run_evotorch_cmaes, "HeuristicOptimizationProblem", _FakeProblem)
        monkeypatch.setattr(run_evotorch_cmaes, "CMAES", _FakeSearcher)
        monkeypatch.setattr(run_evotorch_cmaes, "StdOutLogger", lambda _s: None)
        monkeypatch.setattr(
            run_evotorch_cmaes,
            "evotorch",
            SimpleNamespace(__version__="0.0-test"),
        )

    for fail_index, target_file, prior_data in (
        (1, ckpt_file, prior_ckpt),
        (2, results_file, prior_results),
    ):
        monkeypatch.undo()
        _patch_evo()
        _patch_write_failure(monkeypatch, tmp_path, fail_on_write=fail_index)
        with pytest.raises(OSError, match="simulated disk full"):
            run_evotorch_cmaes.run_evotorch_cmaes(
                board_type="square8",
                num_players=2,
                generations=1,
                population_size=1,
                games_per_eval=2,
                output_dir=str(tmp_path),
            )
        assert json.loads(target_file.read_text(encoding="utf-8")) == prior_data
        _assert_no_atomic_leftovers(tmp_path)

    monkeypatch.undo()
    _patch_evo()
    res = run_evotorch_cmaes.run_evotorch_cmaes(
        board_type="square8",
        num_players=2,
        generations=1,
        population_size=1,
        games_per_eval=2,
        output_dir=str(tmp_path),
    )
    assert res["total_games"] == 6
    assert json.loads(ckpt_file.read_text(encoding="utf-8"))["generation"] == 1
    assert json.loads(results_file.read_text(encoding="utf-8"))["total_games"] == 6
    _assert_no_atomic_leftovers(tmp_path)


def test_run_genetic_heuristic_search_save_best_weights_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_file = tmp_path / "best_weights.json"
    prior_payload = {"generation": 0, "fitness": 0.2, "weights": {"a": 1.0}}
    out_file.write_text(json.dumps(prior_payload), encoding="utf-8")

    best = run_genetic_heuristic_search.Individual(weights={"a": 2.5}, fitness=0.82)

    _patch_write_failure(monkeypatch, tmp_path, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        run_genetic_heuristic_search._save_best_weights(best, str(tmp_path), generation=3)
    assert json.loads(out_file.read_text(encoding="utf-8")) == prior_payload
    _assert_no_atomic_leftovers(tmp_path)

    monkeypatch.undo()
    run_genetic_heuristic_search._save_best_weights(best, str(tmp_path), generation=3)
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["generation"] == 3
    assert saved["weights"] == {"a": 2.5}
    _assert_no_atomic_leftovers(tmp_path)


def test_tune_hyperparameters_config_and_session_writes_are_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    hp_file = cfg_dir / "hyperparameters.json"
    prior_cfg = {"defaults": {"lr": 0.001}, "configs": {}}
    hp_file.write_text(json.dumps(prior_cfg), encoding="utf-8")

    monkeypatch.setattr(tune_hyperparameters, "HYPERPARAMS_PATH", hp_file)
    _patch_write_failure(monkeypatch, cfg_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        tune_hyperparameters.save_hyperparams_config({"defaults": {"lr": 0.002}, "configs": {}})
    assert json.loads(hp_file.read_text(encoding="utf-8")) == prior_cfg
    _assert_no_atomic_leftovers(cfg_dir)

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    session_file = session_dir / "tuning_session.json"
    prior_session = {"board_type": "square8", "num_players": 2, "total_trials": 0, "trials": []}
    session_file.write_text(json.dumps(prior_session), encoding="utf-8")
    fake_db = tmp_path / "canonical.db"
    fake_db.write_bytes(b"")

    def _patch_tuning() -> None:
        monkeypatch.setattr(tune_hyperparameters, "HYPERPARAMS_PATH", hp_file)
        monkeypatch.setattr(
            tune_hyperparameters,
            "load_hyperparams_config",
            lambda: {
                "defaults": {},
                "configs": {},
                "tuning_config": {"search_space": {"lr": {"type": "choice", "values": [0.001]}}},
            },
        )
        monkeypatch.setattr(tune_hyperparameters, "enforce_canonical_sources", lambda *_a, **_kw: None)
        monkeypatch.setattr(
            tune_hyperparameters,
            "train_model_with_params",
            lambda **_kwargs: (0.4, str(session_dir / "model.pth"), {"val_loss": 0.4}),
        )

    monkeypatch.undo()
    _patch_tuning()
    _patch_write_failure(monkeypatch, session_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        tune_hyperparameters.run_tuning_session(
            board_type="square8",
            num_players=2,
            max_trials=1,
            epochs_per_trial=1,
            elo_games_per_trial=0,
            db_paths=[fake_db],
            output_dir=session_dir,
            resume=False,
        )
    assert json.loads(session_file.read_text(encoding="utf-8")) == prior_session
    _assert_no_atomic_leftovers(session_dir)

    monkeypatch.undo()
    _patch_tuning()
    session = tune_hyperparameters.run_tuning_session(
        board_type="square8",
        num_players=2,
        max_trials=1,
        epochs_per_trial=1,
        elo_games_per_trial=0,
        db_paths=[fake_db],
        output_dir=session_dir,
        resume=False,
    )
    assert session.total_trials == 1
    assert json.loads(session_file.read_text(encoding="utf-8"))["total_trials"] == 1
    _assert_no_atomic_leftovers(session_dir)
    _assert_no_atomic_leftovers(cfg_dir)
