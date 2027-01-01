"""Tests for atomic JSON writes in periodic_harvest, run_cmaes_optimization, and run_descent_vs_mcts_experiment."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from app.models import BoardType
from scripts import (
    periodic_harvest,
    run_cmaes_optimization,
    run_descent_vs_mcts_experiment,
)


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


def test_periodic_harvest_preserves_existing_result_json_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_periodic_harvest must preserve an existing result JSON on write failure."""
    result_path = tmp_path / "result_20270101_000000.json"
    sentinel = '{"harvested_games": 10}\n'
    result_path.write_text(sentinel, encoding="utf-8")

    class _FakeHarvester:
        def __init__(self, cfg: periodic_harvest.HarvestConfig) -> None:
            cfg.harvest_dir = tmp_path

        def run(self, trigger_training: bool = True) -> periodic_harvest.HarvestResult:
            return periodic_harvest.HarvestResult(
                hostname="local",
                timestamp="20270101_000000",
                config_key="square8_2p",
                existing_games=10,
                harvested_games=5,
                new_unique_games=5,
                total_accumulated=15,
                training_triggered=False,
                training_pid=None,
                error=None,
            )

    monkeypatch.setattr(periodic_harvest, "PeriodicHarvester", _FakeHarvester)
    monkeypatch.setattr(periodic_harvest.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        periodic_harvest.run_periodic_harvest(trigger_training=False)

    assert result_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["result_20270101_000000.json"]


def test_cmaes_save_weights_preserves_existing_file_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """save_weights_to_file must preserve an existing weights JSON on write failure."""
    out_path = tmp_path / "best_weights.json"
    sentinel = '{"weights": {"w": 1.0}}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(run_cmaes_optimization.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        run_cmaes_optimization.save_weights_to_file({"w": 2.0}, str(out_path), generation=1, fitness=0.8)

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["best_weights.json"]


def test_cmaes_update_trained_profiles_preserves_existing_config_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """update_trained_profiles_config must preserve TRAINED_PROFILES_PATH on write failure."""
    profiles_path = tmp_path / "trained_heuristic_profiles.json"
    sentinel = json.dumps(
        {
            "version": "1.0.0",
            "profiles": {"heuristic_v1_2p": {"w": 1.0}},
            "training_metadata": {"heuristic_v1_2p": {"fitness": 0.5, "iteration": 1}},
        }
    )
    profiles_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(run_cmaes_optimization, "TRAINED_PROFILES_PATH", str(profiles_path))
    monkeypatch.setattr(run_cmaes_optimization.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        run_cmaes_optimization.update_trained_profiles_config(
            weights={"w": 2.0},
            num_players=2,
            board_type="square8",
            run_id="run-1",
            fitness=0.9,
            generation=5,
        )

    assert profiles_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["trained_heuristic_profiles.json"]


def test_descent_vs_mcts_experiment_preserves_existing_config_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_experiment must preserve an existing config.json on write failure."""
    run_dir = tmp_path / "run_20270101_000000"
    run_dir.mkdir()
    config_path = run_dir / "config.json"
    sentinel = '{"num_games": 500}\n'
    config_path.write_text(sentinel, encoding="utf-8")

    class _FixedDatetime(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2027, 1, 1, 0, 0, 0, tzinfo=tz)

    monkeypatch.setattr(run_descent_vs_mcts_experiment, "datetime", _FixedDatetime)
    monkeypatch.setattr(run_descent_vs_mcts_experiment.json, "dump", _make_failing_json_dump(fail_on_call=1))

    with pytest.raises(OSError, match="simulated disk full"):
        run_descent_vs_mcts_experiment.run_experiment(
            num_games=1,
            epochs=1,
            eval_games=0,
            board_type=BoardType.SQUARE8,
            num_players=2,
            output_dir=str(tmp_path),
            allow_unchecked_games=True,
        )

    assert config_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in run_dir.iterdir()] == ["config.json"]
