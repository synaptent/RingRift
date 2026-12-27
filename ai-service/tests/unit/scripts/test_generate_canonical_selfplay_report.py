"""Synthetic child reports only. No game, SQLite connection or subprocess is started."""

import json
import subprocess
from pathlib import Path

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
def test_only_a_fresh_successful_child_can_pass(
    monkeypatch, tmp_path, num_games, child_rc, new_report, should_pass
):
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
