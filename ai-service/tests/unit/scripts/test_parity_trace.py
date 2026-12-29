"""Tests for the one-game trace, independent of external databases and Node."""

import sys
from unittest.mock import Mock

import pytest

from scripts import check_ts_python_replay_parity as parity


@pytest.fixture
def trace(monkeypatch):
    db = Mock()
    db.get_game_metadata.return_value = {"total_moves": 2, "winner": 1, "game_status": "completed"}
    db.get_move_records.return_value = [{"moveNumber": n, "player": 1, "moveType": "place_ring"} for n in (1, 2)]
    database = Mock(return_value=db)
    initial = parity.StateSummary(0, 1, "ring_placement", "active", "start")
    final = parity.StateSummary(2, 2, "game_over", "completed", "end", winner=2)
    ts = Mock(return_value=(2, {0: initial, 1: initial, 2: final}, {}))
    unexpected = parity.StateSummary(1, 1, "ring_placement", "completed", "start", winner=1)
    py = Mock(return_value={0: unexpected, 1: final})
    monkeypatch.setattr(parity, "GameReplayDB", database)
    monkeypatch.setattr(parity, "classify_game_structure", lambda *_: ("fixture", None))
    monkeypatch.setattr(parity, "summarize_python_initial_state", lambda *_: initial)
    monkeypatch.setattr(parity, "run_ts_replay", ts)
    monkeypatch.setattr(parity, "replay_python_post_move_summaries", py)
    return database, ts, py


@pytest.mark.parametrize("engine", ["TS", "Python"])
def test_trace_command_fails_if_replay_cannot_run(monkeypatch, tmp_path, trace, capsys, engine):
    monkeypatch.setattr(parity, "find_dbs", lambda path: [tmp_path / "experimental_trace.db"])
    monkeypatch.setattr(parity, "replay_database_kind", lambda *args, **kwargs: "replay")
    monkeypatch.setattr(sys, "argv", ["checker", "--trace-game", "sample"])
    trace[1 if engine == "TS" else 2].side_effect = RuntimeError("unavailable")
    with pytest.raises(SystemExit) as end:
        parity.main()
    assert end.value.code == 1
    assert f"{engine} replay failed" in capsys.readouterr().err


def test_trace_requires_some_output_from_typescript(trace, tmp_path, capsys):
    trace[1].return_value = 0, {}, {}
    assert not parity.trace_game(tmp_path / "sample.db", "sample")
    assert "no states" in capsys.readouterr().err


def test_trace_includes_per_move_and_recorded_winner_disagreements(trace, tmp_path, capsys):
    assert parity.trace_game(tmp_path / "sample.db", "sample")
    lines = capsys.readouterr().out.splitlines()
    assert "winner" in lines[-2] and "move_after_game_over" in lines[-2]
    assert "game_status" in lines[-2]
    assert "recorded_winner" in lines[-1]
    database, ts, py = trace
    assert database.call_args.kwargs["enforce_canonical_history"] is True
    assert ts.call_args.kwargs["strict"] is py.call_args.kwargs["strict"] is True


def test_trace_limit_does_not_judge_a_prefix_as_the_final_result(trace, tmp_path, capsys):
    parity.trace_game(tmp_path / "sample.db", "sample", max_k=1)
    text = capsys.readouterr().out
    assert "move_after_game_over" in text and "recorded_winner" not in text
    assert trace[2].call_args.kwargs["limit_moves"] == 1


def test_legacy_trace_stays_diagnostic(trace, tmp_path, capsys):
    parity.trace_game(tmp_path / "sample.db", "sample", enforce_canonical_history=False)
    text = capsys.readouterr().out
    assert "game_status" in text
    assert "recorded_winner" not in text and "move_after_game_over" not in text
    database, ts, py = trace
    assert database.call_args.kwargs["enforce_canonical_history"] is False
    assert ts.call_args.kwargs["strict"] is py.call_args.kwargs["strict"] is False
