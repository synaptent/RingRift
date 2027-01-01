"""Tests for atomic report writes in analyze_game_statistics, analyze_recovery_across_games, and diagnose_policy_equivalence."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from scripts import (
    analyze_game_statistics,
    analyze_recovery_across_games,
    diagnose_policy_equivalence,
)


def _failing_json_dump(_obj, fp, *_args, **_kwargs) -> None:
    fp.write('{"partial": ')
    fp.flush()
    raise OSError("simulated disk full")


def test_analyze_game_statistics_json_report_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """analyze_game_statistics JSON report write must preserve an existing file on failure."""
    out_path = tmp_path / "stats_report.json"
    sentinel = '{"total_games": 100}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(analyze_game_statistics.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        analyze_game_statistics.main(
            [
                "--data-dir",
                str(tmp_path / "missing_dir"),
                "--allow-empty",
                "--format",
                "json",
                "--output",
                str(out_path),
                "--quiet",
            ]
        )

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["stats_report.json"]


def test_analyze_game_statistics_markdown_report_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """analyze_game_statistics markdown report write must preserve an existing file on failure."""
    out_path = tmp_path / "stats_report.md"
    sentinel = "# Previous Report\n"
    out_path.write_text(sentinel, encoding="utf-8")

    real_open = open

    class _FailingWriter:
        def __init__(self, inner) -> None:
            self._inner = inner

        def write(self, _text: str) -> int:
            self._inner.write("# Partial")
            self._inner.flush()
            raise OSError("simulated disk full")

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

    def _wrapped_open(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        if "w" in mode and tmp_path.resolve() in Path(file).resolve().parents:
            return _FailingWriter(handle)
        return handle

    monkeypatch.setattr("builtins.open", _wrapped_open)
    real_path_open = Path.open

    def _wrapped_path_open(self: Path, mode="r", *args, **kwargs):
        handle = real_path_open(self, mode, *args, **kwargs)
        if "w" in mode and tmp_path.resolve() in self.resolve().parents:
            return _FailingWriter(handle)
        return handle

    monkeypatch.setattr(Path, "open", _wrapped_path_open)

    with pytest.raises(OSError, match="simulated disk full"):
        analyze_game_statistics.main(
            [
                "--data-dir",
                str(tmp_path / "missing_dir"),
                "--allow-empty",
                "--format",
                "markdown",
                "--output",
                str(out_path),
                "--quiet",
            ]
        )

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["stats_report.md"]


def test_analyze_recovery_across_games_preserves_existing_output_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """analyze_recovery_across_games.main must preserve an existing JSON output on failure."""
    in_dir = tmp_path / "input"
    in_dir.mkdir()
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    out_path = out_dir / "recovery.json"
    sentinel = '{"total_games": 5}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze_recovery_across_games.py",
            "--input-dir",
            str(in_dir),
            "--output",
            str(out_path),
        ],
    )
    monkeypatch.setattr(analyze_recovery_across_games.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        analyze_recovery_across_games.main()

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in out_dir.iterdir()] == ["recovery.json"]


def test_diagnose_policy_equivalence_preserves_existing_output_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """diagnose_policy_equivalence.main must preserve an existing JSON summary on failure."""
    out_path = tmp_path / "policy_equiv.json"
    sentinel = '{"candidates": []}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(
        diagnose_policy_equivalence,
        "load_state_pool",
        lambda *_a, **_kw: [object()],
    )
    monkeypatch.setattr(
        diagnose_policy_equivalence,
        "load_candidate_profiles_from_files",
        lambda *_a, **_kw: [
            diagnose_policy_equivalence.CandidateProfile(
                id="cand-1",
                weights=dict(diagnose_policy_equivalence.BASE_V1_BALANCED_WEIGHTS),
                meta={},
            )
        ],
    )
    monkeypatch.setattr(
        diagnose_policy_equivalence,
        "compare_moves_on_states",
        lambda **_kw: {"diff_fraction": 0.0},
    )
    monkeypatch.setattr(diagnose_policy_equivalence.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        diagnose_policy_equivalence.main(
            [
                "--state-pool",
                str(tmp_path / "pool.jsonl"),
                "--candidate-weights",
                str(tmp_path / "cand.json"),
                "--output",
                str(out_path),
            ]
        )

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["policy_equiv.json"]
