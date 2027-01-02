"""Tests for scripts/gauntlet_to_elo.py."""

import json
import logging
import subprocess
import sys

import pytest

from app.tournament import EloDatabase
from scripts import gauntlet_to_elo


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("models/hex8_2p_iter5.pth", ("hex8", 2)),
        ("models/ringrift_v5_hex8_3p_best.pth", ("hex8", 3)),
        ("models/hexagonal_4p_v2.pth", ("hexagonal", 4)),
        ("models/sq8_2p_nn_baseline.pth", ("square8", 2)),
        ("models/square8_2player_v3.pth", ("square8", 2)),
    ],
)
def test_config_from_path(path, expected):
    assert gauntlet_to_elo.parse_config_from_path(path) == expected


def test_losing_every_game_is_not_the_same_as_playing_none():
    assert gauntlet_to_elo.calibrate_elo_from_gauntlet(None, None, None) == 1500
    assert gauntlet_to_elo.calibrate_elo_from_gauntlet(0.0, 0.0, None) < 500


def test_results_are_stored_with_their_wins_and_losses(tmp_path):
    db = EloDatabase(tmp_path / "elo.db")
    summary = gauntlet_to_elo.process_gauntlet_results(
        [
            # As baseline_gauntlet.py writes it: MCTS isn't played, and its rate is 0.0
            {"model_path": "a_hex8_2p.pth", "vs_random": 0.9, "vs_heuristic": 0.5, "vs_mcts": 0.0, "games_played": 20},
            {"model_path": "b_hex8_2p.pth", "vs_random": 0.0, "vs_heuristic": 0.0, "vs_mcts": 0.0, "games_played": 20},
            {"model_path": "c_hex8_2p.pth", "vs_random": 0.0, "vs_heuristic": 0.0, "vs_mcts": 0.0, "games_played": 0},
        ],
        db=db,
        dry_run=False,
    )

    assert (summary["processed"], summary["skipped"], summary["errors"]) == (2, 1, 0)
    a, b = (db.get_rating(f"model_{name}_hex8_2p", "hex8", 2) for name in "ab")
    assert (a.wins, a.losses, a.games_played) == (14, 6, 20)
    assert (b.wins, b.losses, b.games_played) == (0, 20, 20)
    assert a.rating == pytest.approx(gauntlet_to_elo.calibrate_elo_from_gauntlet(0.9, 0.5, None))
    assert b.rating < a.rating


@pytest.mark.parametrize("mode", ["--process", "--dry-run"])
@pytest.mark.parametrize("rate", [float("nan"), float("inf"), float("-inf"), "0.9"])
@pytest.mark.parametrize(
    ("field", "opponent"), [("vs_random", "random"), ("vs_heuristic", "heuristic"), ("vs_mcts", "mcts")]
)
def test_win_rate_that_is_not_a_number_is_an_error(
    tmp_path, monkeypatch, caplog, capsys, field, opponent, rate, mode
):
    valid = {"vs_random": 0.9, "vs_heuristic": 0.5, "vs_mcts": 0.4, "games_played": 20}
    source, database = tmp_path / "results.json", tmp_path / "elo.db"
    source.write_text(json.dumps({"results": [
        {"model_path": "models/faulty_hex8_2p.pth", **valid, field: rate},
        {"model_path": "models/good_hex8_2p.pth", **valid},
    ]}), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["gauntlet_to_elo.py", mode, "--input", str(source), "--db", str(database)])

    gauntlet_to_elo.main()

    (message,) = [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]
    for part in (str(source), "models/faulty_hex8_2p.pth", f"against {opponent}", "not a number"):
        assert part in message
    printed = capsys.readouterr().out
    assert "Processed: 1\n" in printed
    assert "Errors: 1\n" in printed
    assert "faulty_hex8_2p" not in printed
    assert ("good_hex8_2p" in printed) == (mode == "--dry-run")
    db = EloDatabase(database)
    assert db.get_rating("model_faulty_hex8_2p", "hex8", 2).games_played == 0
    good = db.get_rating("model_good_hex8_2p", "hex8", 2)
    if mode == "--process":
        assert good.games_played == 20
        assert good.rating == pytest.approx(gauntlet_to_elo.calibrate_elo_from_gauntlet(0.9, 0.5, 0.4))
    else:
        assert good.games_played == 0


@pytest.mark.parametrize("mode", ["--process", "--dry-run"])
@pytest.mark.parametrize(("rate", "exit_code"), [(0.9, 0), (float("nan"), 1)])
def test_exit_code_tells_whether_there_were_errors(tmp_path, rate, exit_code, mode):
    source = tmp_path / "results.json"
    result = {"model_path": "models/a_hex8_2p.pth", "vs_random": rate, "vs_heuristic": 0.5, "games_played": 20}
    source.write_text(json.dumps({"results": [result]}), encoding="utf-8")

    ended = subprocess.run(
        [sys.executable, gauntlet_to_elo.__file__, mode, "--input", str(source), "--db", str(tmp_path / "elo.db")],
        capture_output=True, text=True, timeout=60,
    )

    assert f"Errors: {exit_code}\n" in ended.stdout
    assert ended.returncode == exit_code


def test_model_that_cannot_be_stored_is_an_error(tmp_path, monkeypatch, capsys):
    source, database = tmp_path / "results.json", tmp_path / "elo.db"
    rates = {"vs_random": 0.9, "vs_heuristic": 0.5}
    source.write_text(json.dumps({"results": [
        {"model_path": "models/faulty_hex8_2p.pth", **rates, "games_played": "20"},
        {"model_path": "models/good_hex8_2p.pth", **rates, "games_played": 20},
    ]}), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["gauntlet_to_elo.py", "--process", "--input", str(source), "--db", str(database)])

    assert gauntlet_to_elo.main() == 1

    assert "Processed: 1\nSkipped: 0\nErrors: 1\n" in capsys.readouterr().out
    db = EloDatabase(database)
    assert db.get_rating("model_faulty_hex8_2p", "hex8", 2).games_played == 0
    assert db.get_rating("model_good_hex8_2p", "hex8", 2).games_played == 20


def test_dry_run_shows_a_missing_win_rate_as_missing(tmp_path, monkeypatch, capsys):
    def saved(name, vs_mcts, games_played):
        return {
            "model_path": f"models/{name}_hex8_2p.pth", "model_type": "nn", "vs_random": 0.9, "vs_heuristic": 0.5,
            "vs_mcts": vs_mcts, "games_played": games_played, "score": 1.9, "timestamp": "2025-12-01T12:00:00",
        }

    source, database = tmp_path / "baseline_gauntlet_results.json", tmp_path / "elo.db"
    # baseline_gauntlet.py saved 0.0 for MCTS when it hadn't played it
    results = [saved("without_mcts", 0.0, 20), saved("with_mcts", 0.4, 30)]
    source.write_text(
        json.dumps({"timestamp": "2025-12-01T12:00:00", "num_models": 2, "results": results}), encoding="utf-8"
    )
    monkeypatch.setattr("sys.argv", ["gauntlet_to_elo.py", "--dry-run", "--input", str(source), "--db", str(database)])

    gauntlet_to_elo.main()

    lines = capsys.readouterr().out.splitlines()
    shown = {name: lines[i + 1].strip() for i, line in enumerate(lines) for name in ("without_mcts", "with_mcts")
             if line.strip().startswith(f"model_{name}")}
    assert shown == {
        "without_mcts": "vs_random: 90.0%  vs_heuristic: 50.0%  vs_mcts: missing",
        "with_mcts": "vs_random: 90.0%  vs_heuristic: 50.0%  vs_mcts: 40.0%",
    }
    db = EloDatabase(database)
    assert [db.get_rating(f"model_{name}_hex8_2p", "hex8", 2).games_played for name in shown] == [0, 0]
