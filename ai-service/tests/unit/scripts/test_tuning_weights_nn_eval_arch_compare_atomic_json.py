"""Tests for atomic JSON writes in hyperparameter_tuning, merge_trained_weights, evaluate_nn_models, and compare_architectures."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import (
    compare_architectures,
    evaluate_nn_models,
    hyperparameter_tuning,
    merge_trained_weights,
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


def test_hyperparameter_tuning_preserves_results_json_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_tuning must preserve an existing tuning_results JSON on write failure."""
    results_path = tmp_path / "tuning_results_square8_2p.json"
    sentinel = '{"previous": "results"}\n'
    results_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(hyperparameter_tuning.json, "dump", _make_failing_json_dump(fail_on_call=1))

    with pytest.raises(OSError, match="simulated disk full"):
        hyperparameter_tuning.run_tuning(
            strategy="random",
            search_space=[],
            db_paths=[],
            board_type="square8",
            num_players=2,
            max_trials=0,
            output_dir=tmp_path,
        )

    assert results_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["tuning_results_square8_2p.json"]


def test_hyperparameter_tuning_preserves_best_config_json_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_tuning must preserve an existing best_config JSON on write failure."""
    best_path = tmp_path / "best_config_square8_2p.json"
    sentinel = '{"best_metric": 0.9}\n'
    best_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(hyperparameter_tuning.json, "dump", _make_failing_json_dump(fail_on_call=2))

    with pytest.raises(OSError, match="simulated disk full"):
        hyperparameter_tuning.run_tuning(
            strategy="random",
            search_space=[],
            db_paths=[],
            board_type="square8",
            num_players=2,
            max_trials=0,
            output_dir=tmp_path,
        )

    assert best_path.read_text(encoding="utf-8") == sentinel
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "best_config_square8_2p.json",
        "tuning_results_square8_2p.json",
    ]


def test_merge_trained_weights_main_preserves_existing_output_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """merge_trained_weights.main must preserve an existing output JSON on write failure."""
    in_file = tmp_path / "run_2p_weights.json"
    in_file.write_text(
        json.dumps({"weights": {"w1": 1.0}, "num_players": 2, "fitness": 0.7}),
        encoding="utf-8",
    )
    out_path = tmp_path / "merged.json"
    sentinel = '{"weights": {"w1": 0.5}}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        ["merge_trained_weights.py", "--input", str(in_file), "--output", str(out_path)],
    )
    monkeypatch.setattr(
        merge_trained_weights,
        "merge_weights_average",
        lambda *_a, **_kw: ({"w1": 1.0}, 2, {"source_fitness": [0.7]}),
    )
    monkeypatch.setattr(merge_trained_weights.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        merge_trained_weights.main()

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert sorted(p.name for p in tmp_path.iterdir()) == ["merged.json", "run_2p_weights.json"]


def test_evaluate_nn_models_save_results_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """save_results must preserve an existing output JSON on write failure."""
    out_path = tmp_path / "eval_results.json"
    sentinel = '{"results": []}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(evaluate_nn_models.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        evaluate_nn_models.save_results([], str(out_path))

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["eval_results.json"]


def test_compare_architectures_save_report_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """save_report must preserve an existing architecture comparison JSON on write failure."""
    out_path = tmp_path / "arch_comparison.json"
    sentinel = '{"elo_ratings": {"v5": 1800}}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    dummy_report = SimpleNamespace(to_dict=lambda: {"elo_ratings": {"v5": 1900}})
    monkeypatch.setattr(compare_architectures.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        compare_architectures.save_report(dummy_report, str(out_path))

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["arch_comparison.json"]
