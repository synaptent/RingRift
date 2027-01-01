"""Regression tests for atomic JSON/JSONL writes in parity and weight scripts."""

from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts import (
    classify_parity_structural_mismatches,
    fuzz_parity_matrix,
    generate_parity_vectors,
    validate_and_promote_weights,
)

_REAL_OPEN = builtins.open
_REAL_PATH_OPEN = Path.open


class _PartialFailStream:
    """Wrap a writable stream so the first write writes partial bytes then fails."""

    def __init__(self, inner: Any, message: str = "simulated disk full") -> None:
        self._inner = inner
        self._message = message

    def write(self, data: str) -> int:
        if data:
            self._inner.write(data[: min(len(data), 8)])
            self._inner.flush()
        raise OSError(self._message)

    def __enter__(self) -> _PartialFailStream:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        return self._inner.__exit__(exc_type, exc, tb)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _patch_mid_write_failure(
    monkeypatch: pytest.MonkeyPatch,
    target_dir: Path,
    *,
    fail_on_write_index: int = 1,
) -> None:
    """Fail the Nth write open inside target_dir (direct or .atomic-* staged)."""
    resolved_dir = target_dir.resolve()
    write_opens = {"count": 0}

    def _is_target_write(path_obj: Path, mode: str) -> bool:
        if "w" not in mode:
            return False
        resolved = path_obj.resolve()
        if resolved.parent == resolved_dir:
            return True
        return (
            resolved.parent.parent == resolved_dir
            and resolved.parent.name.startswith(".atomic-")
        )

    def _maybe_wrap(handle: Any, path_obj: Path, mode: str) -> Any:
        if isinstance(handle, _PartialFailStream):
            return handle
        if _is_target_write(path_obj, mode):
            write_opens["count"] += 1
            if write_opens["count"] == fail_on_write_index:
                return _PartialFailStream(handle)
        return handle

    def _patched_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        handle = _REAL_OPEN(file, mode, *args, **kwargs)
        if isinstance(file, (str, os.PathLike)):
            return _maybe_wrap(handle, Path(file), mode)
        return handle

    def _patched_path_open(
        self: Path, mode: str = "r", *args: Any, **kwargs: Any
    ) -> Any:
        handle = _REAL_PATH_OPEN(self, mode, *args, **kwargs)
        return _maybe_wrap(handle, self, mode)

    monkeypatch.setattr(builtins, "open", _patched_open)
    monkeypatch.setattr(Path, "open", _patched_path_open)


def _leftover_staging_entries(directory: Path) -> list[str]:
    return [p.name for p in directory.iterdir() if p.name.startswith(".atomic-")]


def test_classify_parity_structural_mismatches_atomic_write_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps({"semantic_divergences": []}), encoding="utf-8")
    dump_dir = tmp_path / "dumps"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    output_path = out_dir / "classification.json"
    original = {"entries": [{"game_id": "prev"}], "per_game_structural": {}}
    output_path.write_text(json.dumps(original), encoding="utf-8")

    _patch_mid_write_failure(monkeypatch, out_dir, fail_on_write_index=1)
    with pytest.raises(OSError, match="simulated disk full"):
        classify_parity_structural_mismatches.classify_structural_mismatches(
            summary_path=summary_path,
            dump_dir=dump_dir,
            output_path=output_path,
        )

    assert json.loads(output_path.read_text(encoding="utf-8")) == original
    assert _leftover_staging_entries(out_dir) == []

    monkeypatch.undo()
    classify_parity_structural_mismatches.classify_structural_mismatches(
        summary_path=summary_path,
        dump_dir=dump_dir,
        output_path=output_path,
    )
    assert json.loads(output_path.read_text(encoding="utf-8")) == {
        "entries": [],
        "per_game_structural": {},
    }
    assert _leftover_staging_entries(out_dir) == []


def test_classify_parity_structural_mismatches_runs_without_pythonpath(
    tmp_path: Path,
) -> None:
    ai_service_root = Path(__file__).resolve().parents[3]
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps({"semantic_divergences": []}), encoding="utf-8")
    dump_dir = tmp_path / "dumps"
    output_path = tmp_path / "classification.json"

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/classify_parity_structural_mismatches.py",
            "--summary",
            str(summary_path),
            "--dump-dir",
            str(dump_dir),
            "--output",
            str(output_path),
        ],
        cwd=str(ai_service_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert json.loads(output_path.read_text(encoding="utf-8")) == {
        "entries": [],
        "per_game_structural": {},
    }


def test_fuzz_parity_matrix_atomic_summary_and_mismatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "fuzz_out"
    out_dir.mkdir()
    summary_path = out_dir / "summary.json"
    mismatches_path = out_dir / "mismatches.jsonl"

    orig_summary = {"total_games": 99, "cells": []}
    orig_mismatches = '{"game_id": "prev"}\n'
    summary_path.write_text(json.dumps(orig_summary), encoding="utf-8")
    mismatches_path.write_text(orig_mismatches, encoding="utf-8")

    def _fake_run_cell(
        board: str,
        players: int,
        games: int,
        seed_base: int,
        max_moves: int,
        out_dir_arg: Path,
        timeout: int,
        engine_mode: str,
        swap_rule: str,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return (
            {
                "board": board,
                "players": players,
                "games": 1,
                "games_attempted": 1,
                "games_skipped": 0,
                "moves": 4,
                "divergent_games": 1,
                "errors": [],
                "seconds": 0.1,
                "coverage": fuzz_parity_matrix._empty_coverage(),
            },
            [{"board": board, "players": players, "game_id": "g-new"}],
        )

    monkeypatch.setattr(fuzz_parity_matrix, "run_cell", _fake_run_cell)

    # Failure during summary.json write preserves previous summary.json.
    _patch_mid_write_failure(monkeypatch, out_dir, fail_on_write_index=1)
    with pytest.raises(OSError, match="simulated disk full"):
        fuzz_parity_matrix.run_matrix(
            boards=["square8"],
            players=[2],
            games=1,
            seed_base=1,
            max_moves=10,
            out_dir=out_dir,
        )
    assert json.loads(summary_path.read_text(encoding="utf-8")) == orig_summary
    assert mismatches_path.read_text(encoding="utf-8") == orig_mismatches
    assert _leftover_staging_entries(out_dir) == []

    # Failure during mismatches.jsonl write preserves previous mismatches.jsonl.
    monkeypatch.undo()
    monkeypatch.setattr(fuzz_parity_matrix, "run_cell", _fake_run_cell)
    _patch_mid_write_failure(monkeypatch, out_dir, fail_on_write_index=2)
    with pytest.raises(OSError, match="simulated disk full"):
        fuzz_parity_matrix.run_matrix(
            boards=["square8"],
            players=[2],
            games=1,
            seed_base=1,
            max_moves=10,
            out_dir=out_dir,
        )
    assert mismatches_path.read_text(encoding="utf-8") == orig_mismatches
    assert _leftover_staging_entries(out_dir) == []

    # Positive path writes valid summary.json and mismatches.jsonl cleanly.
    monkeypatch.undo()
    monkeypatch.setattr(fuzz_parity_matrix, "run_cell", _fake_run_cell)
    summary = fuzz_parity_matrix.run_matrix(
        boards=["square8"],
        players=[2],
        games=1,
        seed_base=1,
        max_moves=10,
        out_dir=out_dir,
    )
    assert json.loads(summary_path.read_text(encoding="utf-8")) == summary
    lines = mismatches_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["game_id"] == "g-new"
    assert _leftover_staging_entries(out_dir) == []


def test_generate_parity_vectors_atomic_fixture_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "sample.db"
    db_path.write_bytes(b"placeholder")
    out_dir = tmp_path / "fixtures"
    out_dir.mkdir()
    fixture_path = out_dir / "sample__g1__k0.json"
    original_fixture = {"game_id": "g1", "move_number": 0, "preserved": True}
    fixture_path.write_text(json.dumps(original_fixture), encoding="utf-8")

    class _FakeDB:
        def __init__(self, _path: str) -> None:
            pass

        def __enter__(self) -> _FakeDB:
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            return False

        def query_games(self, **_kwargs: Any) -> list[dict[str, Any]]:
            return [{"game_id": "g1", "total_moves": 12}]

        def get_moves(self, _game_id: str) -> list[Any]:
            return []

    py_sum = generate_parity_vectors.StateSummary(
        move_index=0,
        current_player=1,
        current_phase="ring_placement",
        game_status="active",
        state_hash="py-hash",
    )
    ts_sum = generate_parity_vectors.StateSummary(
        move_index=0,
        current_player=1,
        current_phase="ring_placement",
        game_status="active",
        state_hash="ts-hash",
    )

    def _install_fakes() -> None:
        monkeypatch.setattr(generate_parity_vectors, "GameReplayDB", _FakeDB)
        monkeypatch.setattr(
            generate_parity_vectors,
            "run_ts_replay",
            lambda _db, _gid: (12, {0: ts_sum}),
        )
        monkeypatch.setattr(
            generate_parity_vectors,
            "sample_positions_uniform",
            lambda _total, _interval: [0],
        )
        monkeypatch.setattr(
            generate_parity_vectors,
            "summarize_python_initial_state",
            lambda _db, _gid: py_sum,
        )

    _install_fakes()
    _patch_mid_write_failure(monkeypatch, out_dir, fail_on_write_index=1)
    with pytest.raises(OSError, match="simulated disk full"):
        generate_parity_vectors.generate_vectors(
            db_path=str(db_path),
            output_dir=str(out_dir),
            min_moves=1,
            max_vectors=1,
        )
    assert json.loads(fixture_path.read_text(encoding="utf-8")) == original_fixture
    assert _leftover_staging_entries(out_dir) == []

    monkeypatch.undo()
    _install_fakes()
    generate_parity_vectors.generate_vectors(
        db_path=str(db_path),
        output_dir=str(out_dir),
        min_moves=1,
        max_vectors=1,
    )
    written = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert written["game_id"] == "g1"
    assert written["is_match"] is False
    assert written["mismatch_kinds"] == ["state_hash"]
    assert _leftover_staging_entries(out_dir) == []


def test_validate_and_promote_weights_atomic_promote_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(
        json.dumps({"weights": {"WEIGHT_STACK_CONTROL": 2.5}}),
        encoding="utf-8",
    )

    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir()
    profiles_path = profiles_dir / "trained_heuristic_profiles.json"
    orig_profiles = {
        "profiles": {"heuristic_v1_2p": {"WEIGHT_STACK_CONTROL": 1.0}},
        "metadata": {"updates": []},
    }
    profiles_path.write_text(json.dumps(orig_profiles), encoding="utf-8")

    # Mid-write failure in promote_weights preserves existing profiles JSON.
    _patch_mid_write_failure(monkeypatch, profiles_dir, fail_on_write_index=1)
    with pytest.raises(OSError, match="simulated disk full"):
        validate_and_promote_weights.promote_weights(
            str(candidate_path),
            "heuristic_v1_2p",
            str(profiles_path),
        )
    assert json.loads(profiles_path.read_text(encoding="utf-8")) == orig_profiles
    assert _leftover_staging_entries(profiles_dir) == []

    monkeypatch.undo()
    validate_and_promote_weights.promote_weights(
        str(candidate_path),
        "heuristic_v1_2p",
        str(profiles_path),
    )
    updated_profiles = json.loads(profiles_path.read_text(encoding="utf-8"))
    assert updated_profiles["profiles"]["heuristic_v1_2p"] == {
        "WEIGHT_STACK_CONTROL": 2.5
    }
    assert len(updated_profiles["metadata"]["updates"]) == 1
    assert _leftover_staging_entries(profiles_dir) == []

    # Mid-write failure in main(--report) preserves existing report JSON.
    report_dir = tmp_path / "reports"
    report_dir.mkdir()
    report_path = report_dir / "validation_report.json"
    orig_report = {"results": [{"candidate_path": "previous.json"}]}
    report_path.write_text(json.dumps(orig_report), encoding="utf-8")

    fake_result = validate_and_promote_weights.ValidationResult(
        candidate_path=str(candidate_path),
        num_players=2,
        games_played=10,
        candidate_wins=8,
        draws=0,
        default_wins=2,
        win_rate=0.8,
        is_significant=True,
        confidence=0.95,
        recommendation="PROMOTE",
    )

    argv = [
        "validate_and_promote_weights.py",
        "--candidate",
        str(candidate_path),
        "--games",
        "10",
        "--report",
        str(report_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        validate_and_promote_weights,
        "validate_weights",
        lambda *_args, **_kwargs: fake_result,
    )
    _patch_mid_write_failure(monkeypatch, report_dir, fail_on_write_index=1)
    with pytest.raises(OSError, match="simulated disk full"):
        validate_and_promote_weights.main()
    assert json.loads(report_path.read_text(encoding="utf-8")) == orig_report
    assert _leftover_staging_entries(report_dir) == []

    monkeypatch.undo()
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        validate_and_promote_weights,
        "validate_weights",
        lambda *_args, **_kwargs: fake_result,
    )
    with pytest.raises(SystemExit) as exc_info:
        validate_and_promote_weights.main()
    assert exc_info.value.code == 0
    written_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(written_report["results"]) == 1
    assert written_report["results"][0]["recommendation"] == "PROMOTE"
    assert _leftover_staging_entries(report_dir) == []
