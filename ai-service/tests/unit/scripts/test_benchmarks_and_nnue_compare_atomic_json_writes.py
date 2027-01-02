"""Regression tests for atomic JSON writes in benchmark and NNUE comparison scripts."""

from __future__ import annotations

import builtins
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

from scripts import (
    benchmark_ai_algorithms,
    benchmark_policy,
    benchmark_search_algorithms,
    compare_nnue_models,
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


def test_compare_nnue_models_output_write_preserves_existing_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_a = tmp_path / "model_a.pt"
    model_b = tmp_path / "model_b.pt"
    model_a.write_bytes(b"a")
    model_b.write_bytes(b"b")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out_file = out_dir / "compare.json"
    prior_results = {"wins_a": 1, "wins_b": 1}
    out_file.write_text(json.dumps(prior_results), encoding="utf-8")

    def _patch_compare() -> None:
        monkeypatch.setattr(
            compare_nnue_models,
            "run_comparison",
            lambda *_args, **_kwargs: {"wins_a": 7, "wins_b": 3},
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "compare_nnue_models.py",
                "--model-a",
                str(model_a),
                "--model-b",
                str(model_b),
                "--games",
                "10",
                "--output",
                str(out_file),
            ],
        )

    _patch_compare()
    _patch_write_failure(monkeypatch, out_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        compare_nnue_models.main()
    assert json.loads(out_file.read_text(encoding="utf-8")) == prior_results
    _assert_no_atomic_leftovers(out_dir)

    monkeypatch.undo()
    _patch_compare()
    rc = compare_nnue_models.main()
    assert rc == 0
    assert json.loads(out_file.read_text(encoding="utf-8"))["wins_a"] == 7
    _assert_no_atomic_leftovers(out_dir)


def test_benchmark_ai_algorithms_save_results_preserves_existing_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FixedDatetime:
        @classmethod
        def now(cls):
            return datetime(2027, 1, 1, 6, 0, 0)

    target_file = tmp_path / "benchmark_square8_2p_20270101_060000.json"
    prior_results = {"timestamp": "20270101_060000", "rankings": []}
    target_file.write_text(json.dumps(prior_results), encoding="utf-8")

    stats = {
        "mcts_500": benchmark_ai_algorithms.AgentStats(
            agent_id="mcts_500",
            wins=6,
            losses=4,
            draws=0,
            total_moves=400,
            games_played=10,
            elo=1540.0,
        )
    }
    cfg = benchmark_ai_algorithms.BenchmarkConfig(
        board_type="square8",
        num_players=2,
        output_dir=tmp_path,
    )

    monkeypatch.setattr(benchmark_ai_algorithms, "datetime", _FixedDatetime)
    _patch_write_failure(monkeypatch, tmp_path, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        benchmark_ai_algorithms.save_results(stats, cfg)
    assert json.loads(target_file.read_text(encoding="utf-8")) == prior_results
    _assert_no_atomic_leftovers(tmp_path)

    monkeypatch.undo()
    monkeypatch.setattr(benchmark_ai_algorithms, "datetime", _FixedDatetime)
    written = benchmark_ai_algorithms.save_results(stats, cfg)
    assert written == target_file
    assert json.loads(target_file.read_text(encoding="utf-8"))["rankings"][0]["agent_id"] == "mcts_500"
    _assert_no_atomic_leftovers(tmp_path)


def test_benchmark_policy_report_write_preserves_existing_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "games.db"
    db_file.write_bytes(b"")
    run_dir = tmp_path / "policy_run"
    run_dir.mkdir()
    report_file = run_dir / "policy_benchmark_report.json"
    prior_report = {"total_positions": 1, "top_1_accuracy": 0.5}
    report_file.write_text(json.dumps(prior_report), encoding="utf-8")

    def _patch_policy() -> None:
        monkeypatch.setattr(
            benchmark_policy,
            "load_policy_model",
            lambda *_args, **_kwargs: object(),
        )
        monkeypatch.setattr(
            benchmark_policy,
            "benchmark_on_database",
            lambda *_args, **_kwargs: {
                "total_positions": 4,
                "top_1_correct": 3,
                "top_3_correct": 4,
                "top_5_correct": 4,
                "ranks": [1, 1, 1, 2],
                "by_phase": {"early": {"total": 4, "top_1": 3, "top_3": 4}},
                "by_move_type": {"place_ring": {"total": 4, "top_1": 3, "top_3": 4}},
            },
        )

    argv = ["--db", str(db_file), "--run-dir", str(run_dir)]

    _patch_policy()
    _patch_write_failure(monkeypatch, run_dir, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        benchmark_policy.main(argv)
    assert json.loads(report_file.read_text(encoding="utf-8")) == prior_report
    _assert_no_atomic_leftovers(run_dir)

    monkeypatch.undo()
    _patch_policy()
    rc = benchmark_policy.main(argv)
    assert rc == 0
    assert json.loads(report_file.read_text(encoding="utf-8"))["total_positions"] == 4
    _assert_no_atomic_leftovers(run_dir)


def test_benchmark_search_algorithms_save_results_preserves_existing_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_file = tmp_path / "search_results.json"
    prior_data = {"results": []}
    out_file.write_text(json.dumps(prior_data), encoding="utf-8")

    results = [
        benchmark_search_algorithms.BenchmarkResult(
            algo1="gumbel_mcts",
            algo2="mcts",
            think_time_ms=500,
            games_played=10,
            algo1_wins=7,
            algo2_wins=3,
            draws=0,
            algo1_win_rate=0.7,
            avg_game_length=42.0,
            avg_duration_sec=1.5,
        )
    ]

    _patch_write_failure(monkeypatch, tmp_path, fail_on_write=1)
    with pytest.raises(OSError, match="simulated disk full"):
        benchmark_search_algorithms.save_results(results, out_file)
    assert json.loads(out_file.read_text(encoding="utf-8")) == prior_data
    _assert_no_atomic_leftovers(tmp_path)

    monkeypatch.undo()
    benchmark_search_algorithms.save_results(results, out_file)
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(saved["results"]) == 1
    assert saved["results"][0]["algo1"] == "gumbel_mcts"
    _assert_no_atomic_leftovers(tmp_path)
