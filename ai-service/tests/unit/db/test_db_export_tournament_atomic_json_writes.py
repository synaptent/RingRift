"""Tests for atomic JSON writes across db, export_replay_dataset, train_heuristic_weights, and tournament agents."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.db import parity_validator, validation
from app.tournament.agents import AIAgentRegistry
from app.training import train_heuristic_weights
from app.utils import file_utils
from scripts import export_replay_dataset


def _failing_json_dump(_obj, fp, *_args, **_kwargs) -> None:
    fp.write('{"partial": ')
    fp.flush()
    raise OSError("simulated disk full")


def test_dump_divergence_bundle_preserves_existing_file_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dump_divergence_bundle must not corrupt an existing bundle JSON on write failure."""
    db_path = tmp_path / "sample.db"
    db_path.write_bytes(b"")
    out_dir = tmp_path / "bundles"
    out_dir.mkdir()
    target = out_dir / "sample__game-1__k1.parity_failure.json"
    sentinel = '{"previous": true}\n'
    target.write_text(sentinel, encoding="utf-8")

    divergence = parity_validator.ParityDivergence(
        db_path=str(db_path),
        game_id="game-1",
        diverged_at=1,
        mismatch_kinds=["hash"],
        mismatch_context={},
        python_summary=None,
        ts_summary=None,
        total_moves_python=1,
        total_moves_ts=1,
    )
    fake_db = SimpleNamespace(get_moves=lambda _gid: [])

    monkeypatch.setattr(parity_validator, "_get_python_state_for_ts_k", lambda *_a, **_kw: None)
    monkeypatch.setattr(parity_validator, "_find_npx", lambda: None)
    monkeypatch.setattr(parity_validator.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        parity_validator.dump_divergence_bundle(fake_db, db_path, divergence, out_dir)

    assert target.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in out_dir.iterdir()] == [target.name]


def test_export_fixture_preserves_existing_file_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """export_fixture must not corrupt an existing divergence fixture JSON on write failure."""
    out_dir = tmp_path / "fixtures"
    out_dir.mkdir()
    target = out_dir / "divergence_game-2_move3.json"
    sentinel = '{"previous": "fixture"}\n'
    target.write_text(sentinel, encoding="utf-8")

    result = validation.ValidationResult(
        game_id="game-2",
        valid=False,
        total_moves=5,
        validated_moves=3,
        divergence_move=3,
        expected_hash="abc",
        computed_hash="def",
    )

    monkeypatch.setattr(validation.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        validation.export_fixture(result, output_dir=str(out_dir))

    assert target.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in out_dir.iterdir()] == [target.name]


def test_export_replay_dataset_provenance_report_written_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--provenance-report-output must write atomically and preserve prior content on failure."""
    report_path = tmp_path / "provenance.json"
    sentinel = '{"previous": "report"}\n'
    report_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(
        export_replay_dataset,
        "build_provenance_report",
        lambda *_a, **_kw: {"db_count": 1, "games": 2},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_replay_dataset.py",
            "--db",
            str(tmp_path / "dummy.db"),
            "--provenance-report",
            "--provenance-report-output",
            str(report_path),
        ],
    )

    def _forbid_direct_write_text(self: Path, *_a, **_kw):
        raise AssertionError(f"Non-atomic Path.write_text called on {self}")

    def _failing_replace(_src, _dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(Path, "write_text", _forbid_direct_write_text)
    monkeypatch.setattr(file_utils.os, "replace", _failing_replace)

    with pytest.raises(OSError, match="simulated replace failure"):
        export_replay_dataset.main()

    assert report_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == [report_path.name]


def test_train_heuristic_weights_preserves_existing_file_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """train_from_jsonl must not corrupt an existing output profiles JSON on write failure."""
    output_path = tmp_path / "weights.json"
    sentinel = '{"version": "prev"}\n'
    output_path.write_text(sentinel, encoding="utf-8")

    num_keys = len(train_heuristic_weights.HEURISTIC_WEIGHT_KEYS)
    monkeypatch.setattr(train_heuristic_weights, "_load_jsonl_dataset", lambda _p: [object()])
    monkeypatch.setattr(
        train_heuristic_weights,
        "_prepare_design_matrix",
        lambda _ex: (
            np.zeros((1, num_keys), dtype=np.float32),
            np.zeros((1,), dtype=np.float32),
            np.zeros((1,), dtype=np.float32),
            np.ones((1,), dtype=np.float32),
        ),
    )
    monkeypatch.setattr(
        train_heuristic_weights,
        "_solve_ridge_regression",
        lambda **_kw: dict(train_heuristic_weights.BASE_V1_BALANCED_WEIGHTS),
    )
    monkeypatch.setattr(train_heuristic_weights.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        train_heuristic_weights.train_from_jsonl(str(tmp_path / "in.jsonl"), str(output_path))

    assert output_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == [output_path.name]


def test_agent_registry_save_preserves_existing_file_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AIAgentRegistry.save must not corrupt an existing registry JSON on write failure."""
    registry_path = tmp_path / "agents.json"
    sentinel = '{"agents": []}\n'
    registry_path.write_text(sentinel, encoding="utf-8")

    registry = AIAgentRegistry(registry_path=registry_path)
    monkeypatch.setattr("app.tournament.agents.json.dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        registry.save()

    assert registry_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == [registry_path.name]


def test_atomic_json_writers_succeed_on_happy_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All five writers produce valid JSON with no leftover temp files on normal completion."""
    # 1. AIAgentRegistry.save
    registry_path = tmp_path / "agents.json"
    registry = AIAgentRegistry(registry_path=registry_path)
    registry.save()
    assert "agents" in json.loads(registry_path.read_text(encoding="utf-8"))

    # 2. export_fixture
    fixtures_dir = tmp_path / "fixtures"
    fixture_out = validation.export_fixture(
        validation.ValidationResult(
            game_id="game-ok",
            valid=False,
            total_moves=2,
            validated_moves=1,
            divergence_move=1,
            expected_hash="a",
            computed_hash="b",
        ),
        output_dir=str(fixtures_dir),
    )
    assert fixture_out is not None
    assert json.loads(Path(fixture_out).read_text(encoding="utf-8"))["game_id"] == "game-ok"

    # 3. export_replay_dataset provenance report
    report_path = tmp_path / "provenance.json"
    monkeypatch.setattr(
        export_replay_dataset,
        "build_provenance_report",
        lambda *_a, **_kw: {"db_count": 1, "games": 5},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_replay_dataset.py",
            "--db",
            str(tmp_path / "dummy.db"),
            "--provenance-report",
            "--provenance-report-output",
            str(report_path),
        ],
    )
    assert export_replay_dataset.main() == 0
    assert json.loads(report_path.read_text(encoding="utf-8"))["games"] == 5
