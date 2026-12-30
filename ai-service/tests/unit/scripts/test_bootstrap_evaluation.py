"""Exercise bootstrap checkpoint handoff without a trainer, network or games."""

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.models import BoardType
from app.training import game_gauntlet
from scripts import bootstrap_v5_heavy as bootstrap


@pytest.fixture
def output(monkeypatch, tmp_path):
    monkeypatch.setattr(bootstrap, "AI_SERVICE_ROOT", tmp_path)
    (tmp_path / "models").mkdir()
    return tmp_path / "models" / "canonical_hex8_3p_v5-heavy.pth"


def test_train_passes_its_own_output_to_the_evaluator(output, monkeypatch, caplog):
    data = output.parent / "unused"
    data.touch()
    for name in ("ringrift_best_hex8_3p.pth", "canonical_hex8_3p.pth", "hex8_3p_v5heavy_bootstrap.pth"):
        (output.parent / name).touch()

    def train(command, **kwargs):
        assert Path(command[command.index("--save-path") + 1]) == output
        output.write_bytes(b"synthetic")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(bootstrap.subprocess, "run", train)
    assert bootstrap.step_train("hex8", 3, "hex8_3p", data, data, 1, False) == 0
    check = Mock(return_value=game_gauntlet.GauntletResult(
        total_games=20, opponent_results={"random": {"wins": 9, "games": 10}, "heuristic": {"wins": 6, "games": 10}},
    ))
    monkeypatch.setattr(game_gauntlet, "run_baseline_gauntlet", check)
    with caplog.at_level(logging.INFO):
        assert bootstrap.step_evaluate("hex8", 3, "hex8_3p", False) == {"passed": True}
    args = check.call_args.kwargs
    assert args["board_type"] == BoardType.HEX8 and args["num_players"] == 3
    assert Path(args["model_path"]) == output
    assert args["report_only"] and args["network_must_answer"]
    assert "vs heuristic: 6/10 (60.0%)" in caplog.text


@pytest.mark.parametrize("previous", [False, True])
def test_successful_subprocess_must_produce_a_checkpoint(output, monkeypatch, previous):
    if previous:
        output.write_bytes(b"stale")
    monkeypatch.setattr(bootstrap.subprocess, "run", Mock(return_value=SimpleNamespace(returncode=0)))
    data = output.parent / "input"
    data.touch()
    assert bootstrap.step_train("hex8", 3, "hex8_3p", data, data, 1, False) != 0


@pytest.mark.parametrize("failure", ["missing", "exception", "threshold", "incomplete", "no_games"])
def test_evaluation_cannot_pass_or_claim_a_skip(output, monkeypatch, failure):
    (output.parent / "canonical_hex8_3p.pth").touch()
    if failure != "missing":
        output.write_bytes(b"synthetic")
    result = game_gauntlet.GauntletResult(
        total_games=20, opponent_results={"random": {"wins": 10, "games": 10}, "heuristic": {"wins": 1, "games": 10}},
    )
    if failure == "threshold":
        result.passes_baseline_gating = False
    elif failure == "incomplete":
        result.opponent_results.pop("heuristic")
        result.total_games = 10
    elif failure == "no_games":
        result = game_gauntlet.GauntletResult(passed=False)
    check = Mock(return_value=result, side_effect=RuntimeError("load") if failure == "exception" else None)
    monkeypatch.setattr(game_gauntlet, "run_baseline_gauntlet", check)
    assert bootstrap.step_evaluate("hex8", 3, "hex8_3p", False) == {"passed": False}
    assert check.call_count == (0 if failure == "missing" else 1)


def test_dry_run_cannot_claim_training_completed(output, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["bootstrap", "--board-type", "hex8", "--num-players", "3", "--dry-run"])
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda *a, **k: pytest.fail("subprocess"))
    monkeypatch.setattr(game_gauntlet, "run_baseline_gauntlet", lambda **k: pytest.fail("evaluation"))
    assert bootstrap.main() == 0
    assert "COMPLETED" not in capsys.readouterr().out
    assert not list(output.parent.iterdir())


def test_export_is_eligible_for_training(output, monkeypatch):
    from app.training.training_exclusions import check_export_path
    from scripts.export_replay_dataset import _parse_args

    # Stop at the actual exporter policy boundary, before discovery or a worker.
    def inspect(command, **kwargs):
        args = _parse_args(command[2:])
        check_export_path(args.output, noncanonical=args.allow_noncanonical)
        assert args.strict and not args.allow_pending_gate and not args.allow_noncanonical
        assert args.encoder_version == "v3"
        assert args.skip_remote_check
        return SimpleNamespace(returncode=4)

    monkeypatch.setattr(bootstrap.subprocess, "run", inspect)
    with pytest.raises(RuntimeError, match="Export failed with exit code 4"):
        bootstrap.step_export("hex8", 3, "hex8_3p", False)
