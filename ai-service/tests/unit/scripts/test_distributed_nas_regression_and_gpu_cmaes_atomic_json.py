"""Tests for atomic JSON writes in distributed_nas, model_regression_tests, and run_distributed_gpu_cmaes."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import model_regression_tests, run_distributed_gpu_cmaes


def _failing_json_dump(_obj, fp, *_args, **_kwargs) -> None:
    fp.write('{"partial": ')
    fp.flush()
    raise OSError("simulated disk full")


def _make_failing_json_dump(fail_on_call: int):
    real_dump = json.dump
    calls = {"count": 0}

    def _dump(obj, fp, *args, **kwargs) -> None:
        calls["count"] += 1
        if calls["count"] == fail_on_call:
            fp.write('{"partial": ')
            fp.flush()
            raise OSError("simulated disk full")
        real_dump(obj, fp, *args, **kwargs)

    return _dump


def _import_distributed_nas(monkeypatch: pytest.MonkeyPatch):
    scripts_dir = Path(__file__).resolve().parents[3] / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))
    return importlib.import_module("scripts.distributed_nas")


def test_distributed_nas_queue_submit_and_complete_preserve_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FileBasedTaskQueue.submit_task and complete_task must preserve existing JSON on failure."""
    distributed_nas = _import_distributed_nas(monkeypatch)
    queue = distributed_nas.SharedFSTaskQueue(tmp_path)

    pending_file = queue.pending_dir / "t1.json"
    pending_sentinel = '{"task_id": "t1", "status": "old"}\n'
    pending_file.write_text(pending_sentinel, encoding="utf-8")

    arch = distributed_nas.Architecture(arch_id="a1", params={"channels": 64})
    task = distributed_nas.EvalTask(task_id="t1", arch=arch, worker_name="w1")

    monkeypatch.setattr(distributed_nas.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        queue.submit_task(task)

    assert pending_file.read_text(encoding="utf-8") == pending_sentinel
    assert [p.name for p in queue.pending_dir.iterdir()] == ["t1.json"]

    completed_file = queue.completed_dir / "t1.json"
    completed_sentinel = '{"task_id": "t1", "status": "completed"}\n'
    completed_file.write_text(completed_sentinel, encoding="utf-8")

    with pytest.raises(OSError, match="simulated disk full"):
        queue.complete_task("t1", {"score": 1.0}, success=True)

    assert completed_file.read_text(encoding="utf-8") == completed_sentinel
    assert [p.name for p in queue.completed_dir.iterdir()] == ["t1.json"]


def test_distributed_nas_final_summary_preserves_best_architecture_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DistributedNASCoordinator._print_final_summary must preserve best_architecture.json on failure."""
    distributed_nas = _import_distributed_nas(monkeypatch)

    out_dir = tmp_path / "logs" / "nas" / "run-1"
    out_dir.mkdir(parents=True)
    best_file = out_dir / "best_architecture.json"
    sentinel = '{"performance": 0.9}\n'
    best_file.write_text(sentinel, encoding="utf-8")

    coord = object.__new__(distributed_nas.DistributedNASCoordinator)
    coord.run_id = "run-1"
    coord.strategy = "evolutionary"
    coord.available_workers = []
    coord.state = distributed_nas.DistributedNASState(
        run_id="run-1",
        strategy="evolutionary",
        board_type="square8",
        num_players=2,
        search_space={},
        population=[],
        total_evaluations=10,
        generation=2,
        best_performance=0.95,
        best_architecture={"channels": 128},
    )

    monkeypatch.setattr(distributed_nas, "AI_SERVICE_ROOT", tmp_path)
    monkeypatch.setattr(distributed_nas.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        coord._print_final_results()

    assert best_file.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in out_dir.iterdir()] == ["best_architecture.json"]


def test_model_regression_tests_main_preserves_existing_output_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """model_regression_tests.main must preserve an existing --output JSON on write failure."""
    out_path = tmp_path / "regression.json"
    sentinel = '[{"all_passed": true}]\n'
    out_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        ["model_regression_tests.py", "--model", "m.pth", "--output", str(out_path)],
    )
    monkeypatch.setattr(
        model_regression_tests,
        "run_all_tests",
        lambda *_a, **_kw: {
            "model_path": "m.pth",
            "all_passed": True,
            "tests_passed": 1,
            "tests_total": 1,
        },
    )
    monkeypatch.setattr(model_regression_tests.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        model_regression_tests.main()

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["regression.json"]


def test_run_distributed_gpu_cmaes_preserves_checkpoint_and_final_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_distributed_cmaes must preserve checkpoint_gen001.json and final_results.json on failure."""
    ckpt_path = tmp_path / "checkpoint_gen001.json"
    ckpt_sentinel = '{"generation": 1, "best_fitness": 0.7}\n'
    ckpt_path.write_text(ckpt_sentinel, encoding="utf-8")

    final_path = tmp_path / "final_results.json"
    final_sentinel = '{"best_fitness": 0.8}\n'
    final_path.write_text(final_sentinel, encoding="utf-8")

    class _FakeCoordinator:
        def __init__(self, **_kw) -> None:
            self.total_games = 2

        def check_workers(self):
            return {"http://w1": {"status": "healthy"}}

        def evaluate_population(self, solutions):
            return [0.75 for _ in solutions], {"mean_fitness": 0.75, "games_per_second": 10.0}

    class _FakeES:
        def __init__(self, x0, *_a, **_kw) -> None:
            self._x0 = x0

        def ask(self):
            return [self._x0]

        def tell(self, *_a, **_kw) -> None:
            return None

        def stop(self) -> bool:
            return False

    monkeypatch.setitem(sys.modules, "cma", SimpleNamespace(CMAEvolutionStrategy=_FakeES))
    monkeypatch.setattr(run_distributed_gpu_cmaes, "require_cluster_auth_token", lambda: "tok")
    monkeypatch.setattr(run_distributed_gpu_cmaes, "DistributedCoordinator", _FakeCoordinator)

    # 1) Fail on checkpoint_gen001.json (call 1)
    monkeypatch.setattr(run_distributed_gpu_cmaes.json, "dump", _make_failing_json_dump(fail_on_call=1))
    with pytest.raises(OSError, match="simulated disk full"):
        run_distributed_gpu_cmaes.run_distributed_cmaes(
            worker_urls=["http://w1"],
            board_type="square8",
            num_players=2,
            generations=1,
            population_size=1,
            games_per_eval=1,
            output_dir=str(tmp_path),
        )
    assert ckpt_path.read_text(encoding="utf-8") == ckpt_sentinel

    # 2) Fail on final_results.json (call 2)
    monkeypatch.setattr(run_distributed_gpu_cmaes.json, "dump", _make_failing_json_dump(fail_on_call=2))
    with pytest.raises(OSError, match="simulated disk full"):
        run_distributed_gpu_cmaes.run_distributed_cmaes(
            worker_urls=["http://w1"],
            board_type="square8",
            num_players=2,
            generations=1,
            population_size=1,
            games_per_eval=1,
            output_dir=str(tmp_path),
        )
    assert final_path.read_text(encoding="utf-8") == final_sentinel
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "checkpoint_gen001.json",
        "final_results.json",
    ]


def test_model_regression_tests_standalone_atomic_write_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """model_regression_tests must still import and write atomically when app.utils.file_utils is unavailable."""
    script_path = Path(__file__).resolve().parents[3] / "scripts" / "model_regression_tests.py"
    monkeypatch.setitem(sys.modules, "app.utils.file_utils", None)

    spec = importlib.util.spec_from_file_location("standalone_model_regression_tests", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        out_path = tmp_path / "standalone_out.json"
        sentinel = '[{"all_passed": true}]\n'
        out_path.write_text(sentinel, encoding="utf-8")

        with pytest.raises(OSError, match="simulated disk full"), mod.atomic_write(out_path) as f:
            f.write('{"partial": ')
            raise OSError("simulated disk full")

        assert out_path.read_text(encoding="utf-8") == sentinel
        assert [p.name for p in tmp_path.iterdir()] == ["standalone_out.json"]

        with mod.atomic_write(out_path) as f:
            json.dump([{"all_passed": True, "fresh": True}], f)

        assert json.loads(out_path.read_text(encoding="utf-8")) == [
            {"all_passed": True, "fresh": True}
        ]
    finally:
        sys.modules.pop(spec.name, None)
