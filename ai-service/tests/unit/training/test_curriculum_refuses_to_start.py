"""The curriculum neither trains nor tests its models yet, so it must not promote any."""

from __future__ import annotations

import sys
from unittest.mock import patch

import pytest

from app.training import train_cli
from app.training.curriculum import CurriculumConfig, CurriculumNotReadyError, CurriculumTrainer

MESSAGE = "real training.*real win rate.*no model was promoted"


def test_a_run_is_refused_before_a_game_or_a_folder_is_made(tmp_path):
    trainer = CurriculumTrainer(CurriculumConfig(output_dir=str(tmp_path / "runs")), "models/before.pth")
    with patch("subprocess.run") as started, pytest.raises(CurriculumNotReadyError, match=MESSAGE):
        trainer.run()
    started.assert_not_called()
    assert not (tmp_path / "runs").exists()
    assert trainer.current_model == "models/before.pth"


@pytest.mark.parametrize("step", ["_train_generation", "_evaluate_generation"])
@pytest.mark.parametrize("generation", [0, 1])
def test_a_missing_step_gives_no_number(tmp_path, step, generation):
    trainer = CurriculumTrainer(CurriculumConfig(output_dir=str(tmp_path)), "models/before.pth")
    with pytest.raises(NotImplementedError):
        getattr(trainer, step)(generation)


def test_the_command_ends_with_the_reason_and_an_error_code(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "runs"
    monkeypatch.setattr(sys, "argv", ["train", "--curriculum", "--curriculum-output-dir", str(folder)])
    with patch("subprocess.run") as started, pytest.raises(SystemExit, match=MESSAGE) as ended:
        train_cli.main()
    assert isinstance(ended.value.code, str)  # Python prints it and ends with code 1
    started.assert_not_called()
    assert "COMPLETE" not in capsys.readouterr().out
    assert not folder.exists()
