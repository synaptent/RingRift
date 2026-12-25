"""The options for the number of games and the first seed."""

import json
import runpy
import sys

import pytest

from scripts import generate_py_differential_fixture as generator


def test_chosen_games_and_seeds(tmp_path) -> None:
    out = tmp_path / "games.json"
    generator.main(str(out), games_each=2, first_seed=700000, boards=("square8",))
    games = json.loads(out.read_text())
    assert [(g["board"], g["players"], g["seed"]) for g in games] == [
        ("square8", players, seed) for players in (2, 3, 4) for seed in (700000, 700001)
    ]
    assert all(g["states"][-1][2] == "completed" for g in games)
    with pytest.raises(FileExistsError):
        generator.main(str(out), games_each=1, first_seed=700000, boards=("square8",))


def test_the_command_from_the_description(tmp_path, monkeypatch) -> None:
    [command] = [line.split() for line in generator.__doc__.splitlines() if "--games 100" in line]
    out = tmp_path / "games.json"
    arguments = [{"OUT.json": str(out), "100": "1", "hex8": "square8"}.get(word, word) for word in command[2:]]
    monkeypatch.setattr(sys, "argv", ["generate_py_differential_fixture.py", *arguments])
    runpy.run_path(generator.__file__, run_name="__main__")
    assert {g["seed"] for g in json.loads(out.read_text())} == {700000}


def test_an_unfinished_game_keeps_the_batch(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(generator, "MAX_ACTIONS", 5)
    out = tmp_path / "games.json"
    generator.main(str(out), games_each=1, first_seed=700000, boards=("hex8",))
    assert [len(g["moves"]) for g in json.loads(out.read_text())] == [5, 5, 5]
    assert capsys.readouterr().out.count("Game did not finish") == 3


def test_drawing_the_type_first_gives_rare_types_more_often(tmp_path) -> None:
    placements = []
    for by_type in (False, True):
        out = tmp_path / f"{by_type}.json"
        generator.main(str(out), games_each=1, first_seed=700000, boards=("square8",), by_type=by_type)
        types = [m["type"] for g in json.loads(out.read_text()) for m in g["moves"]]
        placements.append(types.count("place_ring") / (types.count("place_ring") + types.count("skip_placement")))
    assert placements[0] > 0.8 > 0.65 > placements[1]


def test_the_two_options_go_together(tmp_path) -> None:
    with pytest.raises(ValueError, match="go together"):
        generator.main(str(tmp_path / "games.json"), games_each=1)
