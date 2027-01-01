"""Regression tests for atomic JSON writes in NAS, CMA-ES, and post-training scripts."""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from scripts import (
    neural_architecture_search,
    post_training_pipeline,
    run_iterative_cmaes,
    run_unified_cmaes,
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


def test_save_nas_state_preserves_existing_state_and_best_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_file = tmp_path / "nas_state.json"
    best_file = tmp_path / "best_architecture.json"
    prior_state = {"run_id": "prior", "generation": 1}
    prior_best = {"performance": 0.42, "params": {"channels": 64}}
    state_file.write_text(json.dumps(prior_state), encoding="utf-8")
    best_file.write_text(json.dumps(prior_best), encoding="utf-8")

    arch = neural_architecture_search.Architecture(
        arch_id="arch_1",
        params={"channels": 128, "num_res_blocks": 6},
        performance=0.75,
        evaluated=True,
    )
    nas_state = neural_architecture_search.NASState(
        run_id="run_2",
        strategy="evolutionary",
        board_type="square8",
        num_players=2,
        search_space={},
        population=[arch],
        generation=2,
        total_evaluations=5,
        best_performance=0.75,
        best_architecture={"channels": 128, "num_res_blocks": 6},
        history=[{"generation": 2, "best_performance": 0.75}],
    )

    _patch_write_failure(monkeypatch, tmp_path, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        neural_architecture_search.save_nas_state(nas_state, tmp_path)
    assert json.loads(state_file.read_text(encoding="utf-8")) == prior_state
    _assert_no_atomic_leftovers(tmp_path)

    _patch_write_failure(monkeypatch, tmp_path, fail_on_write=2)
    with pytest.raises(OSError, match="simulated disk full"):
        neural_architecture_search.save_nas_state(nas_state, tmp_path)
    assert json.loads(best_file.read_text(encoding="utf-8")) == prior_best
    _assert_no_atomic_leftovers(tmp_path)

    monkeypatch.undo()
    neural_architecture_search.save_nas_state(nas_state, tmp_path)
    assert json.loads(state_file.read_text(encoding="utf-8"))["run_id"] == "run_2"
    assert json.loads(best_file.read_text(encoding="utf-8"))["performance"] == 0.75
    _assert_no_atomic_leftovers(tmp_path)


def test_run_iterative_cmaes_atomic_writes_preserve_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profiles_path = tmp_path / "trained_profiles.json"
    prior_profiles = {"version": "1.0.0", "profiles": {"old": {"w": 1.0}}}
    profiles_path.write_text(json.dumps(prior_profiles), encoding="utf-8")

    _patch_write_failure(monkeypatch, tmp_path, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        run_iterative_cmaes.save_trained_profiles(
            {"version": "2.0.0", "profiles": {"new": {"w": 2.0}}},
            str(profiles_path),
        )
    assert json.loads(profiles_path.read_text(encoding="utf-8")) == prior_profiles
    _assert_no_atomic_leftovers(tmp_path)

    baseline_dir = tmp_path / "baselines"
    baseline_dir.mkdir()
    baseline_file = baseline_dir / "baseline_iter01.json"
    prior_baseline = {"iteration": 0, "fitness": 0.5}
    baseline_file.write_text(json.dumps(prior_baseline), encoding="utf-8")

    monkeypatch.undo()
    _patch_write_failure(monkeypatch, baseline_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        run_iterative_cmaes.update_baseline(
            best_weights={"weight_material": 1.5},
            best_fitness=0.68,
            iteration=1,
            run_id="iter_01",
            board="square8",
            num_players=2,
            profiles_path=str(profiles_path),
            output_dir=str(baseline_dir),
        )
    assert json.loads(baseline_file.read_text(encoding="utf-8")) == prior_baseline
    _assert_no_atomic_leftovers(baseline_dir)

    pipeline_dir = tmp_path / "pipeline"
    pipeline_dir.mkdir()
    pipeline_state_file = pipeline_dir / "pipeline_state.json"
    prior_state = {"board": "square8", "iterations": [], "converged": False}
    pipeline_state_file.write_text(json.dumps(prior_state), encoding="utf-8")

    monkeypatch.undo()
    monkeypatch.setattr(
        run_iterative_cmaes,
        "run_cmaes_iteration",
        lambda **_kwargs: (str(pipeline_dir / "iter_01"), 1),
    )
    _patch_write_failure(monkeypatch, pipeline_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        run_iterative_cmaes.run_iterative_pipeline(
            board="square8",
            num_players=2,
            generations_per_iter=1,
            max_iterations=1,
            improvement_threshold=0.55,
            plateau_generations=2,
            population_size=4,
            games_per_eval=2,
            state_pool_id="v1",
            output_dir=str(pipeline_dir),
            profiles_path=str(profiles_path),
        )
    assert json.loads(pipeline_state_file.read_text(encoding="utf-8")) == prior_state
    _assert_no_atomic_leftovers(pipeline_dir)

    monkeypatch.undo()
    monkeypatch.setattr(
        run_iterative_cmaes,
        "run_cmaes_iteration",
        lambda **_kwargs: (str(pipeline_dir / "iter_01"), 1),
    )
    run_iterative_cmaes.run_iterative_pipeline(
        board="square8",
        num_players=2,
        generations_per_iter=1,
        max_iterations=1,
        improvement_threshold=0.55,
        plateau_generations=2,
        population_size=4,
        games_per_eval=2,
        state_pool_id="v1",
        output_dir=str(pipeline_dir),
        profiles_path=str(profiles_path),
    )
    saved_state = json.loads(pipeline_state_file.read_text(encoding="utf-8"))
    assert saved_state["board"] == "square8"
    assert saved_state["final_fitness"] == 0.5
    _assert_no_atomic_leftovers(pipeline_dir)


def test_run_unified_cmaes_atomic_writes_preserve_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights_file = tmp_path / "weights.json"
    prior_weights = {"weights": {"a": 1.0}}
    weights_file.write_text(json.dumps(prior_weights), encoding="utf-8")

    _patch_write_failure(monkeypatch, tmp_path, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        run_unified_cmaes.save_weights_to_file({"a": 2.0}, str(weights_file))
    assert json.loads(weights_file.read_text(encoding="utf-8")) == prior_weights
    _assert_no_atomic_leftovers(tmp_path)

    # Exercise run_pycma_cmaes checkpoint + final_results.json
    pycma_root = tmp_path / "pycma_out"
    run_dir = pycma_root / "test_run"
    run_dir.mkdir(parents=True)
    ckpt_file = run_dir / "checkpoint_gen005.json"
    final_file = run_dir / "final_results.json"
    prior_ckpt = {"generation": 0, "best_fitness": 0.1}
    prior_final = {"run_id": "prior", "best_fitness": 0.1}
    ckpt_file.write_text(json.dumps(prior_ckpt), encoding="utf-8")
    final_file.write_text(json.dumps(prior_final), encoding="utf-8")

    class _FakeES:
        def __init__(self, x0, sigma, opts):
            self._x0 = np.asarray(x0, dtype=float)
            self._calls = 0

        def stop(self):
            return self._calls >= 5

        def ask(self):
            self._calls += 1
            return [self._x0.copy()]

        def tell(self, solutions, fitnesses):
            return None

    cfg = run_unified_cmaes.CMAESConfig(
        backend="pycma",
        generations=5,
        population_size=1,
        games_per_eval=1,
        output_dir=str(pycma_root),
        run_id="test_run",
    )

    monkeypatch.undo()
    monkeypatch.setattr(run_unified_cmaes, "PYCMA_AVAILABLE", True)
    monkeypatch.setattr(
        run_unified_cmaes,
        "cma",
        SimpleNamespace(CMAEvolutionStrategy=_FakeES),
    )
    monkeypatch.setattr(
        run_unified_cmaes,
        "evaluate_fitness",
        lambda weights, baseline, c: (0.72, {}),
    )
    _patch_write_failure(monkeypatch, run_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        run_unified_cmaes.run_pycma_cmaes(cfg)
    assert json.loads(ckpt_file.read_text(encoding="utf-8")) == prior_ckpt
    _assert_no_atomic_leftovers(run_dir)

    monkeypatch.undo()
    monkeypatch.setattr(run_unified_cmaes, "PYCMA_AVAILABLE", True)
    monkeypatch.setattr(
        run_unified_cmaes,
        "cma",
        SimpleNamespace(CMAEvolutionStrategy=_FakeES),
    )
    monkeypatch.setattr(
        run_unified_cmaes,
        "evaluate_fitness",
        lambda weights, baseline, c: (0.72, {}),
    )
    _patch_write_failure(monkeypatch, run_dir, fail_on_write=2)
    with pytest.raises(OSError, match="simulated disk full"):
        run_unified_cmaes.run_pycma_cmaes(cfg)
    assert json.loads(final_file.read_text(encoding="utf-8")) == prior_final
    _assert_no_atomic_leftovers(run_dir)

    # Exercise run_iterative_cmaes iterative_results.json
    iter_dir = tmp_path / "iter_out"
    iter_dir.mkdir()
    iter_file = iter_dir / "iterative_results.json"
    prior_iter = {"iterations_completed": 0, "global_best_fitness": 0.2}
    iter_file.write_text(json.dumps(prior_iter), encoding="utf-8")

    iter_cfg = run_unified_cmaes.CMAESConfig(
        backend="pycma",
        generations=1,
        max_iterations=1,
        improvement_threshold=0.9,
        output_dir=str(iter_dir),
    )
    monkeypatch.undo()
    monkeypatch.setattr(
        run_unified_cmaes,
        "run_pycma_cmaes",
        lambda c: (dict(c.baseline_weights), 0.61),
    )
    _patch_write_failure(monkeypatch, iter_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        run_unified_cmaes.run_iterative_cmaes(iter_cfg)
    assert json.loads(iter_file.read_text(encoding="utf-8")) == prior_iter
    _assert_no_atomic_leftovers(iter_dir)

    monkeypatch.undo()
    monkeypatch.setattr(
        run_unified_cmaes,
        "run_pycma_cmaes",
        lambda c: (dict(c.baseline_weights), 0.61),
    )
    _, best_fit = run_unified_cmaes.run_iterative_cmaes(iter_cfg)
    assert best_fit == pytest.approx(0.61)
    assert json.loads(iter_file.read_text(encoding="utf-8"))["global_best_fitness"] == pytest.approx(0.61)
    _assert_no_atomic_leftovers(iter_dir)


def test_post_training_pipeline_atomic_writes_preserve_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    merge_dir = tmp_path / "merged"
    merge_dir.mkdir()
    merged_file = merge_dir / "merged_2p_weights.json"
    prior_merged = {"weights": {"x": 0.5}, "num_players": 2}
    merged_file.write_text(json.dumps(prior_merged), encoding="utf-8")

    runs = [
        post_training_pipeline.TrainingRun(
            run_dir=str(tmp_path / "r1"),
            best_weights_path=str(tmp_path / "r1.json"),
            fitness=0.6,
            generation=10,
            num_players=2,
            timestamp="2027-01-01T00:00:00",
        ),
        post_training_pipeline.TrainingRun(
            run_dir=str(tmp_path / "r2"),
            best_weights_path=str(tmp_path / "r2.json"),
            fitness=0.7,
            generation=12,
            num_players=2,
            timestamp="2027-01-01T01:00:00",
        ),
    ]

    fake_merge_mod = SimpleNamespace(
        merge_weights_average=lambda files, mode, expected_num_players: (
            {"x": 0.9},
            expected_num_players,
            {"mode": mode, "count": len(files)},
        )
    )
    with patch.dict(sys.modules, {"scripts.merge_trained_weights": fake_merge_mod}):
        _patch_write_failure(monkeypatch, merge_dir, fail_on_write=1)
        with pytest.raises(OSError, match="simulated disk full"):
            post_training_pipeline.merge_weights(runs, str(merged_file), 2)
    assert json.loads(merged_file.read_text(encoding="utf-8")) == prior_merged
    _assert_no_atomic_leftovers(merge_dir)

    report_root = tmp_path / "out"
    report_dir = report_root / "pipeline"
    report_dir.mkdir(parents=True)
    report_file = report_dir / "pipeline_report.json"
    prior_report = {"promoted": False, "training_runs": []}
    report_file.write_text(json.dumps(prior_report), encoding="utf-8")

    monkeypatch.undo()
    monkeypatch.setattr(post_training_pipeline, "find_training_runs", lambda _d: [])
    _patch_write_failure(monkeypatch, report_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        post_training_pipeline.run_pipeline(
            training_dirs={2: str(tmp_path / "empty_dir")},
            output_dir=str(report_root),
            dry_run=True,
            skip_validation=True,
        )
    assert json.loads(report_file.read_text(encoding="utf-8")) == prior_report
    _assert_no_atomic_leftovers(report_dir)

    monkeypatch.undo()
    monkeypatch.setattr(post_training_pipeline, "find_training_runs", lambda _d: [])
    result = post_training_pipeline.run_pipeline(
        training_dirs={2: str(tmp_path / "empty_dir")},
        output_dir=str(report_root),
        dry_run=True,
        skip_validation=True,
    )
    assert result.promoted is False
    assert json.loads(report_file.read_text(encoding="utf-8"))["parameters"]["dry_run"] is True
    _assert_no_atomic_leftovers(report_dir)
