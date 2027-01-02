"""Tests for atomic JSON writes in elo_monitor, compare_models_elo, and run_crossboard_tier_gating."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import compare_models_elo, elo_monitor, run_crossboard_tier_gating


def _failing_json_dump(_obj, fp, *_args, **_kwargs) -> None:
    fp.write('{"partial": ')
    fp.flush()
    raise OSError("simulated disk full")


def test_elo_monitor_save_history_preserves_existing_file_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EloMonitor.save_history must preserve history_file and leave no temp files on failure."""
    history_path = tmp_path / "elo_history.json"
    sentinel = '{"configs": {"hex8_2p": []}}\n'
    history_path.write_text(sentinel, encoding="utf-8")

    monitor = elo_monitor.EloMonitor(history_file=history_path)
    monkeypatch.setattr(elo_monitor.json, "dump", _failing_json_dump)

    monitor.save_history()

    assert history_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["elo_history.json"]


def test_compare_models_elo_save_result_preserves_existing_file_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ComparisonReporter.save_result must preserve an existing output JSON on write failure."""
    out_path = tmp_path / "comparison.json"
    sentinel = '{"previous": "comparison"}\n'
    out_path.write_text(sentinel, encoding="utf-8")

    reporter = compare_models_elo.ComparisonReporter()
    result = compare_models_elo.ComparisonResult(
        model_a_path="a.pt",
        model_b_path="b.pt",
        board_type="square8",
        num_players=2,
        total_games=2,
        model_a_wins=1,
        model_b_wins=1,
        draws=0,
        model_a_win_rate=0.5,
        elo_difference=0.0,
        confidence_interval=(-10.0, 10.0),
        avg_game_length=20.0,
        total_time=1.0,
    )
    monkeypatch.setattr(compare_models_elo.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        reporter.save_result(result, out_path)

    assert out_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == ["comparison.json"]


def test_run_crossboard_tier_gating_preserves_existing_report_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_crossboard_tier_gating.main must preserve an existing crossboard report on failure."""
    report_path = tmp_path / run_crossboard_tier_gating.CROSSBOARD_GATE_FILENAME
    sentinel = '{"final_decision": "promote"}\n'
    report_path.write_text(sentinel, encoding="utf-8")

    monkeypatch.setattr(
        run_crossboard_tier_gating,
        "_run_parity_gate",
        lambda *_a, **_kw: {"overall_pass": True},
    )
    monkeypatch.setattr(
        run_crossboard_tier_gating,
        "_run_full_gate",
        lambda *_a, **_kw: {
            "tier": "D2",
            "board": "square8",
            "num_players": 2,
            "candidate_id": "cand-1",
            "evaluation": {"overall_pass": True},
            "perf": {"overall_pass": True},
            "final_decision": "promote",
        },
    )
    monkeypatch.setattr(run_crossboard_tier_gating.json, "dump", _failing_json_dump)

    with pytest.raises(OSError, match="simulated disk full"):
        run_crossboard_tier_gating.main(
            ["--tier", "D2", "--candidate-id", "cand-1", "--run-dir", str(tmp_path)]
        )

    assert report_path.read_text(encoding="utf-8") == sentinel
    assert [p.name for p in tmp_path.iterdir()] == [
        run_crossboard_tier_gating.CROSSBOARD_GATE_FILENAME
    ]
