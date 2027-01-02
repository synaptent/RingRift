"""Regression tests for atomic JSON writes in checkpoint migration, pruning, multiconfig NNUE, and robust CMA-ES scripts."""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import (
    migrate_checkpoints,
    prune_weak_models,
    run_multiconfig_nnue_training,
    run_robust_cmaes,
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


def test_migrate_checkpoints_report_write_preserves_existing_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_dir = tmp_path / "models"
    input_dir.mkdir()
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    report_file = report_dir / "migration_report.json"
    prior_report = {"total_files": 1, "migrated_count": 1}
    report_file.write_text(json.dumps(prior_report), encoding="utf-8")

    fake_report = migrate_checkpoints.MigrationReport(
        total_files=2,
        legacy_files=1,
        versioned_files=1,
        migrated_count=1,
        skipped_count=1,
        error_count=0,
    )

    monkeypatch.setattr(migrate_checkpoints, "run_migration", lambda **_kwargs: fake_report)
    monkeypatch.setattr(
        sys,
        "argv",
        ["migrate_checkpoints.py", str(input_dir), "--dry-run", "--report", str(report_file)],
    )

    _patch_write_failure(monkeypatch, report_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        migrate_checkpoints.main()
    assert json.loads(report_file.read_text(encoding="utf-8")) == prior_report
    _assert_no_atomic_leftovers(report_dir)

    monkeypatch.undo()
    monkeypatch.setattr(migrate_checkpoints, "run_migration", lambda **_kwargs: fake_report)
    monkeypatch.setattr(
        sys,
        "argv",
        ["migrate_checkpoints.py", str(input_dir), "--dry-run", "--report", str(report_file)],
    )
    migrate_checkpoints.main()
    assert json.loads(report_file.read_text(encoding="utf-8"))["total_files"] == 2
    _assert_no_atomic_leftovers(report_dir)


def test_prune_weak_models_log_write_preserves_existing_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_dir = tmp_path / "data"
    log_dir.mkdir()
    prune_log = log_dir / "prune_log.json"
    prior_log = [{"name": "old.pth", "action": "deleted", "elo": 900.0}]
    prune_log.write_text(json.dumps(prior_log), encoding="utf-8")

    weak_a = tmp_path / "weak_a.pth"
    weak_a.write_bytes(b"weights")
    weak_b = tmp_path / "weak_b.pth"
    weak_b.write_bytes(b"weights")

    monkeypatch.setattr(prune_weak_models, "PRUNE_LOG", prune_log)
    _patch_write_failure(monkeypatch, log_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        prune_weak_models.prune_models(
            [(weak_a, {"elo": 950.0, "games": 50})],
            backup=False,
        )
    assert json.loads(prune_log.read_text(encoding="utf-8")) == prior_log
    _assert_no_atomic_leftovers(log_dir)

    monkeypatch.undo()
    monkeypatch.setattr(prune_weak_models, "PRUNE_LOG", prune_log)
    pruned = prune_weak_models.prune_models(
        [(weak_b, {"elo": 920.0, "games": 60})],
        backup=False,
    )
    assert pruned == 1
    saved = json.loads(prune_log.read_text(encoding="utf-8"))
    assert len(saved) == 2
    assert saved[1]["name"] == "weak_b.pth"
    _assert_no_atomic_leftovers(log_dir)


def test_run_multiconfig_nnue_training_report_write_preserves_existing_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    run_dir = tmp_path / "runs"
    run_dir.mkdir()
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    report_file = report_dir / "multiconfig_report.json"
    prior_report = {"configs_trained": 0, "successful": 0, "failed": 0}
    report_file.write_text(json.dumps(prior_report), encoding="utf-8")

    fake_status = run_multiconfig_nnue_training.ConfigTrainingStatus(
        board="square8",
        num_players=2,
        games_available=100,
        model_exists=True,
        model_path=str(tmp_path / "m.pt"),
        needs_training=False,
    )
    fake_report = {
        "configs_trained": 1,
        "successful": 1,
        "failed": 0,
        "models_ready": 1,
        "all_models_ready": False,
    }

    def _patch_common() -> None:
        monkeypatch.setattr(
            run_multiconfig_nnue_training,
            "get_all_training_status",
            lambda _g: [fake_status],
        )
        monkeypatch.setattr(
            run_multiconfig_nnue_training,
            "find_all_databases",
            lambda _g: [str(games_dir / "sq8.db")],
        )
        monkeypatch.setattr(
            run_multiconfig_nnue_training,
            "run_multiconfig_training",
            lambda **_kwargs: [],
        )
        monkeypatch.setattr(
            run_multiconfig_nnue_training,
            "generate_report",
            lambda *_args, **_kwargs: dict(fake_report),
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_multiconfig_nnue_training.py",
                "--games-dir",
                str(games_dir),
                "--run-dir",
                str(run_dir),
                "--output-json",
                str(report_file),
            ],
        )

    _patch_common()
    _patch_write_failure(monkeypatch, report_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        run_multiconfig_nnue_training.main()
    assert json.loads(report_file.read_text(encoding="utf-8")) == prior_report
    _assert_no_atomic_leftovers(report_dir)

    monkeypatch.undo()
    _patch_common()
    rc = run_multiconfig_nnue_training.main()
    assert rc == 0
    assert json.loads(report_file.read_text(encoding="utf-8"))["successful"] == 1
    _assert_no_atomic_leftovers(report_dir)


def test_run_robust_cmaes_atomic_writes_preserve_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "square8_2p"
    out_dir.mkdir(parents=True)
    ckpt_file = out_dir / "checkpoint_gen001.json"
    results_file = out_dir / "final_results.json"
    weights_file = out_dir / "optimized_weights.json"
    prior_ckpt = {"generation": 0, "fitness": 0.1}
    prior_results = {"generations_completed": 0, "best_fitness": 0.1}
    prior_weights = {"weights": {"a": 1.0}, "fitness": 0.1}
    ckpt_file.write_text(json.dumps(prior_ckpt), encoding="utf-8")
    results_file.write_text(json.dumps(prior_results), encoding="utf-8")
    weights_file.write_text(json.dumps(prior_weights), encoding="utf-8")

    class _FakeProblem:
        def __init__(self, _cfg):
            self.compute_device = "cpu"
            self.best_fitness = 0.78
            self.best_weights = {"weight_material": 1.25}
            self.best_per_opponent = {"random": 0.9}
            self.eval_count = 4
            self.elite_archive = SimpleNamespace(
                get_stats=lambda: {"size": 1},
                get_injection_candidates=lambda _n: [],
            )

    class _FakeSearcher:
        def __init__(self, _problem, **_kwargs):
            self.status = {"best_eval": 0.78, "mean_eval": 0.62, "stdev_max": 0.25}

        def step(self):
            return None

    cfg = run_robust_cmaes.RobustCMAESConfig(
        board_type="square8",
        num_players=2,
        generations=1,
        population_size=2,
        checkpoint_interval=1,
        output_dir=str(tmp_path),
    )

    def _patch_cmaes() -> None:
        monkeypatch.setattr(run_robust_cmaes, "MultiOpponentProblem", _FakeProblem)
        monkeypatch.setattr(run_robust_cmaes, "CMAES", _FakeSearcher)
        monkeypatch.setattr(run_robust_cmaes, "StdOutLogger", lambda _s: None)

    for fail_index, target_file, prior_data in (
        (1, ckpt_file, prior_ckpt),
        (2, results_file, prior_results),
        (3, weights_file, prior_weights),
    ):
        monkeypatch.undo()
        _patch_cmaes()
        _patch_write_failure(monkeypatch, out_dir, fail_on_write=fail_index)
        with pytest.raises(OSError, match="simulated disk full"):
            run_robust_cmaes.run_robust_cmaes(cfg)
        assert json.loads(target_file.read_text(encoding="utf-8")) == prior_data
        _assert_no_atomic_leftovers(out_dir)

    monkeypatch.undo()
    _patch_cmaes()
    result = run_robust_cmaes.run_robust_cmaes(cfg)
    assert result["best_fitness"] == pytest.approx(0.78)
    assert json.loads(ckpt_file.read_text(encoding="utf-8"))["generation"] == 1
    assert json.loads(results_file.read_text(encoding="utf-8"))["best_fitness"] == pytest.approx(0.78)
    assert json.loads(weights_file.read_text(encoding="utf-8"))["weights"] == {"weight_material": 1.25}
    _assert_no_atomic_leftovers(out_dir)
