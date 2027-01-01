"""The head-to-head comparison scripts seat two networks, so they must refuse games with more players."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from scripts import cli, compare_architectures, compare_models_elo


@pytest.fixture
def model_files(tmp_path: Path) -> tuple[str, str]:
    paths = (tmp_path / "a.pt", tmp_path / "b.pt")
    for path in paths:
        path.write_bytes(b"")
    return str(paths[0]), str(paths[1])


@pytest.fixture
def games_run(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replace the games of both scripts and collect the player count they were started with."""
    started: list[int] = []

    def run(self: compare_models_elo.ModelComparator, _num_games: int) -> compare_models_elo.ComparisonResult:
        started.append(self.num_players)
        return self._compute_statistics(
            [compare_models_elo.MatchResult(game_id=0, winner=1, moves=10, time_seconds=0.1, model_a_color=1)], 0.1
        )

    def run_matchup(
        arch_a: str, arch_b: str, _path_a: str, _path_b: str, config: compare_architectures.ComparisonConfig
    ) -> compare_architectures.MatchupResult:
        started.append(config.num_players)
        return compare_architectures.MatchupResult(arch_a, arch_b, wins_a=1, wins_b=0, draws=0, games_played=1)

    monkeypatch.setattr(compare_models_elo.ModelComparator, "run", run)
    monkeypatch.setattr(compare_architectures, "run_matchup", run_matchup)
    monkeypatch.setattr(compare_models_elo, "setup_script_logging", lambda **_kwargs: None)
    monkeypatch.setattr("scripts.lib.logging_config.setup_script_logging", lambda **_kwargs: None)
    return started


def _run(monkeypatch: pytest.MonkeyPatch, main, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["script", *args])
    try:
        return main() or 0
    except SystemExit as stop:
        return int(stop.code or 0)


def _arguments(script: str, models: tuple[str, str], output: Path, num_players: int) -> tuple:
    players = ("--num-players", str(num_players), "--output", str(output))
    if script == "compare_architectures":
        return (compare_architectures.main, "run", "--architectures", "v3", "v5",
                "--model", f"v3={models[0]}", "--model", f"v5={models[1]}", *players)
    compare = ("--model-a", models[0], "--model-b", models[1], *players)
    return (cli.main, "compare", *compare) if script == "cli" else (compare_models_elo.main, *compare)


@pytest.mark.parametrize("script", ["compare_models_elo", "cli", "compare_architectures"])
@pytest.mark.parametrize("num_players", [3, 4])
def test_refuses_more_than_two_players(
    script: str, num_players: int, model_files: tuple[str, str], games_run: list[int], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture,
) -> None:
    output = tmp_path / "result.json"

    code = _run(monkeypatch, *_arguments(script, model_files, output, num_players))

    assert games_run == []
    assert code != 0
    assert not output.exists()
    message = capsys.readouterr().err + caplog.text
    assert f"two-player games only, got {num_players} players" in message
    assert "Traceback" not in message


@pytest.mark.parametrize("num_players", [3, 4])
def test_imported_architecture_comparison_refuses_more_than_two_players(
    num_players: int, model_files: tuple[str, str], games_run: list[int]
) -> None:
    config = compare_architectures.ComparisonConfig(
        architectures=["v3", "v5"], num_players=num_players, model_paths={"v3": model_files[0], "v5": model_files[1]}
    )

    with pytest.raises(ValueError, match=f"two-player games only, got {num_players} players"):
        compare_architectures.run_comparison(config)
    assert games_run == []


@pytest.mark.parametrize("script", ["compare_models_elo", "cli", "compare_architectures"])
def test_still_compares_with_two_players(
    script: str, model_files: tuple[str, str], games_run: list[int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "result.json"

    assert _run(monkeypatch, *_arguments(script, model_files, output, 2)) == 0
    assert games_run == [2]
    assert output.exists()


def test_saved_report_with_more_players_can_still_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    saved = compare_architectures.ComparisonReport(
        config=compare_architectures.ComparisonConfig(num_players=3), matchups=[], elo_ratings={}
    )
    path = tmp_path / "old.json"
    path.write_text(json.dumps(saved.to_dict()), encoding="utf-8")

    assert _run(monkeypatch, compare_architectures.main, "report", "--input", str(path)) == 0
    assert "Players: 3" in capsys.readouterr().out
