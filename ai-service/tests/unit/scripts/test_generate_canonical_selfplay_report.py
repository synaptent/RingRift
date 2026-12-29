"""Synthetic reports only. No game, SQLite connection or subprocess is started."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from scripts import generate_canonical_selfplay as generator


@pytest.mark.parametrize("num_games", [0, 1], ids=["parity-only", "soak-and-parity"])
@pytest.mark.parametrize(
    ("child_rc", "new_report", "should_pass"),
    [
        (0, {"passed_canonical_parity_gate": True}, True),
        (0, {"passed_canonical_parity_gate": False}, False),
        (0, {"passed_canonical_parity_gate": "false"}, False),
        (0, {"passed_canonical_parity_gate": 1}, False),
        (0, {"passed_canonical_parity_gate": True, "soak_returncode": 3}, False),
        (0, None, False),
        (124, None, False),
        (7, {"passed_canonical_parity_gate": True}, False),
        (0, [], False),
    ],
)
def test_only_a_fresh_successful_child_can_pass(monkeypatch, tmp_path, num_games, child_rc, new_report, should_pass):
    placeholder = tmp_path / "synthetic.db"
    placeholder.write_text("not a database", encoding="utf-8")
    public = tmp_path / "synthetic.db.parity_gate.json"
    previous = '{"passed_canonical_parity_gate": true, "attempt": "old"}'
    public.write_text(previous, encoding="utf-8")

    if num_games and isinstance(new_report, dict):
        new_report = {"stage": "complete", "soak_returncode": 0, **new_report}

    def fake_child(cmd, **kwargs):
        option = "--summary-json" if num_games == 0 else "--summary"
        output = Path(cmd[cmd.index(option) + 1])
        if new_report is not None:
            output.write_text(json.dumps(new_report), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, child_rc, stdout=None, stderr=None)

    monkeypatch.setattr(generator, "_run_cmd", fake_child)
    monkeypatch.setattr(generator, "_count_games_in_db_ro", lambda _: 1)
    result = generator.run_selfplay_and_parity(
        board_type="square8", num_games=num_games, db_path=placeholder, num_players=2
    )

    assert result["returncode"] == child_rc
    assert result.get("passed_canonical_parity_gate", False) is should_pass
    assert result.get("attempt") != "old"
    if new_report is None:
        assert public.read_text(encoding="utf-8") == previous
    elif should_pass:
        assert json.loads(public.read_text(encoding="utf-8")) == new_report


@pytest.mark.parametrize("failure", ["missing_state", "unreadable", "replay", "config"])
@pytest.mark.parametrize(
    ("limit", "fail_fast", "expected"),
    [(5, True, 2), (None, False, 3), (1, True, 1), (0, False, 0)],
)
def test_postcheck_reports_only_attempted_games(monkeypatch, tmp_path, failure, limit, fail_fast, expected):
    ids = ["valid", "invalid", "later"]
    db = MagicMock()
    conn = db._get_conn.return_value.__enter__.return_value
    conn.execute.return_value.fetchall.return_value = [{"game_id": gid} for gid in ids]
    monkeypatch.setattr(generator, "GameReplayDB", lambda _: db)
    visited = []

    def initial(gid):
        visited.append(gid)
        return None if gid == "invalid" and failure == "missing_state" else gid

    def moves(gid):
        if gid == "invalid" and failure == "unreadable":
            raise generator.UnreadableMovesError(gid, "broken row")
        return [object()] if gid == "invalid" and failure == "replay" else []

    def config(_db, gid):
        visited.append(gid)
        issue = SimpleNamespace(reason="wrong threshold", observed=1, expected=2)
        return SimpleNamespace(is_canonical=gid != "invalid", issues=[issue])

    def reject_move(*args, **kwargs):
        raise ValueError("invalid move")

    db.get_initial_state.side_effect = initial
    db.get_moves.side_effect = moves
    monkeypatch.setattr(generator, "GameEngine", SimpleNamespace(apply_move=reject_move))
    monkeypatch.setattr(generator, "validate_canonical_config_for_game", config)
    check = generator._run_canonical_config_check if failure == "config" else generator._run_canonical_history_check
    report = check(db_path=tmp_path / "synthetic.db", max_games=limit, stop_after_first_failure=fail_fast)
    assert visited == ids[:expected]
    assert report["games_checked"] == len(visited)
    assert report["non_canonical_games"] == int("invalid" in visited)
    assert list(report["sample_issues"]) == (["invalid"] if "invalid" in visited else [])
