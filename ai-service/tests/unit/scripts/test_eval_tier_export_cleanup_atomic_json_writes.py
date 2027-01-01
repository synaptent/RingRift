"""Tests for atomic JSON writes in evaluate_ai_models, run_full_tier_gating, export_heuristic_weights, and cleanup_useless_replay_dbs."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import (
    cleanup_useless_replay_dbs,
    evaluate_ai_models,
    export_heuristic_weights,
    run_full_tier_gating,
)


def _failing_json_dump(_obj, fp, *_args, **_kwargs) -> None:
    fp.write('{"partial": ')
    fp.flush()
    raise OSError("simulated disk full")


def test_evaluate_ai_models_preserves_existing_output_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """evaluate_ai_models.main must preserve an existing output JSON on write failure."""
    out_path = tmp_path / "eval_out.json"
    sentinel = '{"previous": "eval"}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    fake_results = SimpleNamespace(failed_games=0)
    monkeypatch.setattr(evaluate_ai_models, "run_evaluation", lambda **_kw: fake_results)
    monkeypatch.setattr(evaluate_ai_models, "format_results_json", lambda _r: {"ok": True})
    monkeypatch.setattr(evaluate_ai_models.json, "dump", _failing_json_dump)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_ai_models.py",
            "--player1",
            "random",
            "--player2",
            "random",
            "--games",
            "1",
            "--quiet",
            "--output",
            str(out_path),
        ],
    )

    with pytest.raises(OSError, match="simulated disk full"):
        evaluate_ai_models.main()

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["eval_out.json"]


def test_run_full_tier_gating_update_status_preserves_existing_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_full_tier_gating._update_status_json must preserve an existing status.json on failure."""
    status_path = tmp_path / run_full_tier_gating.STATUS_NAME
    sentinel = '{"tier": "D2", "previous": true}\n'
    status_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(run_full_tier_gating.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        run_full_tier_gating._update_status_json(
            run_dir=str(tmp_path),
            tier="D2",
            board="square8",
            num_players=2,
            candidate_id="cand-1",
        )

    assert status_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == [run_full_tier_gating.STATUS_NAME]


def test_export_heuristic_weights_preserves_existing_files_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """export_profile and export_all_profiles must preserve existing JSON files on failure."""
    profile_path = tmp_path / "balanced.json"
    sentinel = '{"profile_id": "prev"}\n'
    profile_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(export_heuristic_weights, "load_trained_profiles_if_available", lambda: None)
    monkeypatch.setattr(export_heuristic_weights.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        export_heuristic_weights.export_profile("heuristic_v1_balanced", profile_path)

    assert profile_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["balanced.json"]


def test_cleanup_useless_replay_dbs_preserves_existing_summary_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cleanup_useless_replay_dbs.main must preserve an existing summary JSON on failure."""
    fake_db = tmp_path / "sample.db"
    fake_db.write_bytes(b"")
    summary_path = tmp_path / "summary.json"
    sentinel = '{"total_databases": 0}\n'
    summary_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(cleanup_useless_replay_dbs, "find_dbs", lambda: [fake_db])
    monkeypatch.setattr(cleanup_useless_replay_dbs, "_inspect_db", lambda *_a, **_kw: "skipped")
    monkeypatch.setattr(cleanup_useless_replay_dbs.json, "dump", _failing_json_dump)
    monkeypatch.setattr(
        sys,
        "argv",
        ["cleanup_useless_replay_dbs.py", "--summary-json", str(summary_path)],
    )

    with pytest.raises(OSError, match="simulated disk full"):
        cleanup_useless_replay_dbs.main()

    assert summary_path.read_text(encoding="utf-8") == sentinel
    assert sorted(p.name for p in tmp_path.iterdir()) == ["sample.db", "summary.json"]
