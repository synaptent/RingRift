"""Two programs lost the module that played their games. They say so and stop.

Their old code is kept on purpose for a repair, so nothing may reach it until then.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import ab_test_gpu_training_quality, weekly_gauntlet

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


def run(script: str, *options: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Start a script the way its help says, without PYTHONPATH."""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), *options],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=120,
    )


@pytest.mark.parametrize("options", [[], ["--config", "hex8_2p", "--games", "30"], ["--db", "missing.db"]])
def test_weekly_gauntlet_names_the_replacement_and_fails(tmp_path: Path, options: list[str]) -> None:
    result = run("weekly_gauntlet.py", *options, cwd=tmp_path)

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.startswith("weekly_gauntlet.py can't play games")
    assert "scripts/baseline_gauntlet.py" in result.stderr


def test_weekly_report_still_works(tmp_path: Path) -> None:
    result = run("weekly_gauntlet.py", "--report", "--db", str(tmp_path / "missing.db"), cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert "RingRift AI Weekly Progress Report" in result.stdout
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--quick"],
        ["--num-games", "10", "--board-type", "square8", "--num-players", "2", "--seed", "1"],
        ["--validate-existing", "somewhere"],
    ],
)
def test_gpu_comparison_stops_before_it_creates_a_folder(monkeypatch, tmp_path, capsys, options) -> None:
    data_dir = tmp_path / "ab_test"
    monkeypatch.setattr(sys, "argv", ["ab_test", "--data-dir", str(data_dir), *options])

    assert ab_test_gpu_training_quality.main() == 2
    message = capsys.readouterr().err
    assert message.startswith("ab_test_gpu_training_quality.py can't generate games")
    assert "--skip-generation" in message
    assert not data_dir.exists()


def test_gpu_comparison_still_compares_existing_statistics(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["ab_test", "--skip-generation", "--data-dir", str(tmp_path)])
    assert ab_test_gpu_training_quality.main() == 1, "without statistics"

    def write(folder: str, territory: int, stalemate: int) -> None:
        stats = {
            "total_games": 10,
            "wins_by_player": {"1": 5, "2": 5},
            "victory_type_counts": {"territory": territory, "stalemate": stalemate},
        }
        (tmp_path / folder).mkdir(exist_ok=True)
        (tmp_path / folder / "stats.json").write_text(json.dumps(stats), encoding="utf-8")

    write("random_baseline", 2, 4)
    write("hybrid_gpu", 8, 0)
    assert ab_test_gpu_training_quality.main() == 0
    report = json.loads((tmp_path / "comparison_report.json").read_text(encoding="utf-8"))
    assert report["hybrid_territory_victory_rate"] == 0.8

    write("hybrid_gpu", 4, 2)
    assert ab_test_gpu_training_quality.main() == 1, "too few territory victories"


def every_option(program, monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """All options that a program knows, each with a value that it accepts."""
    parsers: list[argparse.ArgumentParser] = []
    with monkeypatch.context() as patch:
        patch.setattr(argparse.ArgumentParser, "parse_args", lambda self: sys.exit(parsers.append(self)))
        with pytest.raises(SystemExit):
            program.main()
    options = []
    for action in parsers[0]._actions:
        if action.dest == "help":
            continue
        value = action.choices[0] if action.choices else 1 if action.type is int else "hex8_2p"
        options.append(action.option_strings[:1] + ([] if action.nargs == 0 else [str(value)]))
    return options


@pytest.mark.parametrize(
    ("program", "kept", "works"),
    [
        (weekly_gauntlet, "run_gauntlet", "--report"),
        (ab_test_gpu_training_quality, "run_selfplay", "--skip-generation"),
    ],
)
def test_no_option_reaches_the_kept_code(monkeypatch, tmp_path, program, kept: str, works: str) -> None:
    # With a model in place, the old gauntlet would start.
    model = tmp_path / weekly_gauntlet.CANONICAL_MODELS["hex8_2p"]
    model.parent.mkdir()
    model.touch()
    monkeypatch.chdir(tmp_path)
    for name in ("get_elo_data", "get_elo_history"):  # Not the ratings of this computer
        monkeypatch.setattr(weekly_gauntlet, name, lambda *_args, **_kwargs: {})
    started: list[str] = []
    monkeypatch.setattr(program, kept, lambda *_args, **_kwargs: started.append(kept))
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: started.append("a process"))

    options = every_option(program, monkeypatch)
    assert [works] in options and len(options) >= 4
    for chosen in itertools.product((False, True), repeat=len(options)):
        call = [word for option, use in zip(options, chosen, strict=True) if use for word in option]
        monkeypatch.setattr(sys, "argv", [kept, *call])
        assert (program.main() == 2) == (works not in call), call
        assert not started, call
    assert sorted(path.name for path in tmp_path.iterdir()) == ["models"]
