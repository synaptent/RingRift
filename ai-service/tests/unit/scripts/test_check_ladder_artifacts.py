"""Regression tests for scripts/check_ladder_artifacts.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.models import BoardType
from scripts import check_ladder_artifacts as checker


def test_parse_board_and_cli_accept_hex8(capsys: pytest.CaptureFixture[str]) -> None:
    """hex8 is a primary release board and must be accepted by _parse_board and --board-type."""
    assert checker._parse_board("hex8") == BoardType.HEX8
    assert checker._parse_board("HEX8") == BoardType.HEX8

    rc = checker.main(["--board-type", "hex8", "--num-players", "2", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["filters"] == {"board_type": "hex8", "num_players": 2, "difficulty": None}
    assert payload["summary"]["tiers"] == 10


@pytest.mark.parametrize("difficulty", [1, 5])
def test_difficulty_filter_summary_tiers_matches_verbose_and_non_verbose(
    capsys: pytest.CaptureFixture[str], difficulty: int
) -> None:
    """summary['tiers'] must reflect --difficulty whether or not --verbose is passed."""
    rc_plain = checker.main(
        ["--board-type", "square8", "--num-players", "2", "--difficulty", str(difficulty), "--json"]
    )
    assert rc_plain == 0
    plain = json.loads(capsys.readouterr().out)

    rc_verbose = checker.main(
        [
            "--board-type",
            "square8",
            "--num-players",
            "2",
            "--difficulty",
            str(difficulty),
            "--verbose",
            "--json",
        ]
    )
    assert rc_verbose == 0
    verbose = json.loads(capsys.readouterr().out)

    assert plain["summary"]["tiers"] == 1
    assert verbose["summary"]["tiers"] == 1
    assert len(verbose["tiers"]) == 1
    assert verbose["tiers"][0]["difficulty"] == difficulty


def test_directory_nnue_path_is_counted_as_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A directory at the expected NNUE checkpoint path must not be counted as an existing model."""
    fake_nnue_dir = tmp_path / "nnue_square8_2p.pt"
    fake_nnue_dir.mkdir()
    monkeypatch.setattr(checker, "get_nnue_model_path", lambda **_kwargs: fake_nnue_dir)

    rc = checker.main(
        [
            "--board-type",
            "square8",
            "--num-players",
            "2",
            "--difficulty",
            "4",
            "--fail-on-missing",
            "--verbose",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 2
    assert payload["summary"]["missing_nnue_checkpoints"] == 1
    assert payload["tiers"][0]["artifacts"]["nnue"]["exists"] is False


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["--board-type", "invalid_board"],
        ["--num-players", "5"],
        ["--difficulty", "0"],
        ["--difficulty", "11"],
    ],
)
def test_invalid_cli_filters_exit_2_cleanly(bad_argv: list[str]) -> None:
    """Invalid filter arguments must exit with code 2 via argparse instead of raw ValueError."""
    with pytest.raises(SystemExit) as exc:
        checker.main(bad_argv)
    assert exc.value.code == 2
