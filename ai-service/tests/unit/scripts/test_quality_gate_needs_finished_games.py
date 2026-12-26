"""The quality gate before CMA-ES doesn't pass on an evaluation that failed."""

import json
from types import SimpleNamespace

import pytest

from scripts import run_iterative_cmaes


@pytest.mark.parametrize(("exit_code", "expected"), [(0, True), (1, False)])
def test_quality_gate_needs_finished_games(tmp_path, monkeypatch, exit_code, expected):
    model = tmp_path / "network.pth"
    model.touch()

    def evaluate(cmd, **kwargs):
        with open(cmd[cmd.index("--output") + 1], "w", encoding="utf-8") as output:
            json.dump({"results": {"player1_win_rate": 0.9}}, output)
        return SimpleNamespace(returncode=exit_code, stdout="", stderr="1 of 20 games failed")

    monkeypatch.setattr(run_iterative_cmaes.subprocess, "run", evaluate)

    passed, win_rate = run_iterative_cmaes.check_nn_quality_gate(str(model), "square8", 2, 0.55)

    assert (passed, win_rate) == (expected, 0.9)
