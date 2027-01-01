"""Tests for atomic JSON writes across tier-gate, tier-eval, sharded-gauntlet, evaluate-nnue, and elo_db_sync."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.utils import file_utils
from scripts import (
    elo_db_sync,
    evaluate_nnue,
    run_tier_evaluation,
    run_tier_gate,
    sharded_gauntlet,
)


def _failing_json_dump(_obj, fp, *_args, **_kwargs) -> None:
    fp.write('{"partial": ')
    fp.flush()
    raise OSError("simulated disk full")


def test_run_tier_gate_difficulty_mode_preserves_existing_json_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_tier_gate._run_difficulty_mode must preserve existing report and promotion plan JSONs."""
    report_path = tmp_path / "report.json"
    plan_path = tmp_path / "plan.json"
    report_sentinel = '{"previous": "report"}\n'
    plan_sentinel = '{"previous": "plan"}\n'
    report_path.write_text(report_sentinel, encoding="utf-8")
    plan_path.write_text(plan_sentinel, encoding="utf-8")

    fake_result = SimpleNamespace(
        overall_pass=True,
        metrics={"win_rate_vs_baseline": 0.75},
        to_dict=lambda: {"overall_pass": True, "metrics": {"win_rate_vs_baseline": 0.75}},
    )
    monkeypatch.setattr(run_tier_gate, "run_tier_evaluation", lambda **_kw: fake_result)
    monkeypatch.setattr(run_tier_gate, "_print_difficulty_summary", lambda *_a, **_kw: None)
    monkeypatch.setattr(run_tier_gate.json, "dump", _failing_json_dump)

    args = SimpleNamespace(
        tier="D2",
        candidate_model_id="cand-1",
        use_candidate_artifact=False,
        seed=1,
        num_games=2,
        output_json=str(report_path),
        promotion_plan_out=str(plan_path),
    )

    with pytest.raises(OSError, match="simulated disk full"):
        run_tier_gate._run_difficulty_mode(args)

    assert report_path.read_text(encoding="utf-8") == report_sentinel
    assert plan_path.read_text(encoding="utf-8") == plan_sentinel
    assert sorted(p.name for p in tmp_path.iterdir()) == ["plan.json", "report.json"]


def test_run_tier_gate_heuristic_mode_uses_atomic_write_and_preserves_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_tier_gate._run_heuristic_mode must write report atomically via write_atomic."""
    report_path = tmp_path / "heuristic_report.json"
    sentinel = '{"previous": "heuristic"}\n'
    report_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(
        run_tier_gate,
        "_get_heuristic_tier_spec",
        lambda _tid: SimpleNamespace(id="h1", name="H1", description="desc"),
    )
    monkeypatch.setattr(
        run_tier_gate,
        "run_heuristic_tier_eval",
        lambda **_kw: {"tier_id": "h1", "games_played": 2},
    )

    def _failing_replace(_src, _dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(file_utils.os, "replace", _failing_replace)

    args = SimpleNamespace(
        tier_id="h1",
        max_games=2,
        num_games=2,
        seed=1,
        max_moves=50,
        output_json=str(report_path),
    )

    with pytest.raises(OSError, match="simulated replace failure"):
        run_tier_gate._run_heuristic_mode(args)

    assert report_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["heuristic_report.json"]


def test_run_tier_evaluation_preserves_existing_output_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_tier_evaluation.main must preserve an existing summary JSON on write failure."""
    out_path = tmp_path / "tier_eval.json"
    sentinel = '{"previous": "tier_eval"}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    fake_result = SimpleNamespace(
        overall_pass=True,
        metrics={},
        to_dict=lambda: {"overall_pass": True},
    )
    monkeypatch.setattr(run_tier_evaluation, "run_tier_evaluation", lambda **_kw: fake_result)
    monkeypatch.setattr(run_tier_evaluation, "_print_human_summary", lambda _r: None)
    monkeypatch.setattr(run_tier_evaluation.json, "dump", _failing_json_dump)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_tier_evaluation.py",
            "--tier",
            "D2",
            "--candidate-config",
            "cand-1",
            "--output-json",
            str(out_path),
        ],
    )

    with pytest.raises(OSError, match="simulated disk full"):
        run_tier_evaluation.main()

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["tier_eval.json"]


def test_sharded_gauntlet_preserves_existing_output_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sharded_gauntlet.main must preserve an existing shard output JSON on write failure."""
    model_path = tmp_path / "model.pth"
    model_path.write_bytes(b"stub")
    out_path = tmp_path / "shard.json"
    sentinel = '{"wins": 1, "games_played": 2}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(
        sharded_gauntlet,
        "run_shard",
        lambda **_kw: {"wins": 2, "games_played": 2},
    )
    monkeypatch.setattr(sharded_gauntlet.json, "dump", _failing_json_dump)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sharded_gauntlet.py",
            "--model",
            str(model_path),
            "--output",
            str(out_path),
        ],
    )

    with pytest.raises(OSError, match="simulated disk full"):
        sharded_gauntlet.main()

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.pth", "shard.json"]


def test_evaluate_nnue_preserves_existing_output_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """evaluate_nnue.main must preserve an existing results JSON on write failure."""
    out_path = tmp_path / "nnue_eval.json"
    sentinel = '{"previous": "nnue"}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    fake_tr = evaluate_nnue.TournamentResult(
        name="t1",
        p1_label="nnue",
        p2_label="heur",
        p1_wins=1,
        p2_wins=0,
        draws=0,
        total_games=1,
        avg_moves=10.0,
        avg_duration_sec=0.1,
    )
    monkeypatch.setattr(evaluate_nnue, "run_tournament", lambda *_a, **_kw: fake_tr)
    monkeypatch.setattr(evaluate_nnue.json, "dump", _failing_json_dump)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_nnue.py",
            "--games",
            "1",
            "--output",
            str(out_path),
        ],
    )

    with pytest.raises(OSError, match="simulated disk full"):
        evaluate_nnue.main()

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["nnue_eval.json"]


def test_elo_db_sync_save_sync_timestamp_preserves_existing_state_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """elo_db_sync.save_sync_timestamp must preserve SYNC_STATE_FILE on write failure."""
    state_path = tmp_path / "elo_sync_state.json"
    sentinel = json.dumps({"last_sync_timestamp": 1234.5})
    state_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(elo_db_sync, "SYNC_STATE_FILE", state_path)
    monkeypatch.setattr(elo_db_sync.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        elo_db_sync.save_sync_timestamp(5678.9)

    assert state_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["elo_sync_state.json"]
