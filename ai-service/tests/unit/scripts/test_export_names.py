"""An export names the player, the input version and, if it refuses a database, the game."""

import random
import sqlite3
from contextlib import closing

import pytest

from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.training.initial_state import create_initial_state
from app.training.search_policy import policy_moves
from app.training.source_weighting import get_quality_tier
from app.utils.numpy_utils import safe_load_npz


@pytest.fixture(scope="module")
def games():
    played = []
    for seed in (21, 22):
        rng = random.Random(seed)
        start = state = create_initial_state(BoardType.HEX8, num_players=2)
        moves = []
        while state.game_status == GameStatus.ACTIVE:
            moves.append(rng.choice(policy_moves(state)))
            state = GameEngine.apply_move(state, moves[-1])
        played.append((start, moves, state))
    return played


@pytest.fixture(autouse=True)
def _no_cluster_manifest(monkeypatch):
    def no_manifest():
        raise RuntimeError("tests must not touch the real cluster manifest")

    monkeypatch.setattr("app.distributed.cluster_manifest.get_cluster_manifest", no_manifest)


def _store(path, game, game_id, source="selfplay"):
    start, moves, final = game
    db = GameReplayDB(str(path))
    db.store_game(
        game_id=game_id, initial_state=start, final_state=final, moves=moves,
        metadata={"source": source, "termination_reason": "territory"}, store_history_entries=False,
    )
    db.close()
    return path


def _export(databases, out, *extra):
    from scripts.export_replay_dataset import main

    return main([
        *(part for path in databases for part in ("--db", str(path))),
        "--board-type", "hex8", "--num-players", "2", "--output", str(out), "--board-aware-encoding",
        "--single-threaded", "--allow-noncanonical", "--no-strict", "--min-moves", "2", *extra,
    ])


def test_the_whole_turn_player_has_a_name_and_the_weight_it_had(tmp_path, games):
    database = _store(tmp_path / "a.db", games[0], "whole", source="whole_turn_selfplay")
    _store(database, games[1], "other")
    out = tmp_path / "experimental_out.npz"
    assert _export([database], out, "--encoder-version", "v2") == 0
    with safe_load_npz(out) as data:
        for column in ("engine_modes", "opponent_types"):
            names = {(str(game), str(name)) for game, name in zip(data["game_ids"], data[column], strict=True)}
            assert names == {("whole", "whole_turn"), ("other", "unknown")}
    assert get_quality_tier("whole_turn") == get_quality_tier("unknown") == "unknown"


@pytest.mark.parametrize("given", [None, "v2", "v3"])
def test_an_input_version_nobody_chose_is_announced(tmp_path, games, capsys, monkeypatch, given):
    database = _store(tmp_path / "a.db", games[0], "g")
    monkeypatch.chdir(tmp_path)  # No canonical model here
    out = tmp_path / "experimental_out.npz"
    assert _export([database], out, *(("--encoder-version", given) if given else ())) == 0
    with safe_load_npz(out) as data:
        assert str(data["encoder_version"]) == (given or "v3")
    assert ("[ENCODER WARNING]" in capsys.readouterr().out) == (given is None)


@pytest.mark.parametrize("policy, reason", [
    ("{", "Malformed move_probs"),
    ("{}", "Expected nonempty move_probs"),
    ('{"x": -1}', "Bad move_probs"),
    ('{"x": 1}', "Unmapped or ambiguous move_probs"),
])
def test_a_refused_database_and_its_game_are_named(tmp_path, games, policy, reason):
    good = _store(tmp_path / "good.db", games[0], "good-game")
    bad = _store(tmp_path / "bad.db", games[1], "bad-game")
    with closing(sqlite3.connect(bad)) as connection:
        connection.execute("UPDATE game_moves SET move_probs = ? WHERE move_number = 2", (policy,))
        connection.commit()
    with pytest.raises(ValueError, match=reason) as refusal:
        _export([good, bad], tmp_path / "experimental_out.npz", "--encoder-version", "v2")
    assert "bad.db: game bad-game: " in str(refusal.value)
    assert "good-game" not in str(refusal.value)


def test_a_gap_in_the_numbers_names_the_first_game_and_counts_the_others(tmp_path, games):
    database = _store(tmp_path / "a.db", games[0], "one")
    _store(database, games[1], "two")
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("UPDATE game_moves SET move_probs = '{\"x\": 1}' WHERE move_number = 2")
        connection.execute("DELETE FROM game_moves WHERE move_number = 1")
        connection.commit()
    with pytest.raises(ValueError, match=r"a\.db: game one \(and 1 more\): Non-contiguous move numbers"):
        GameReplayDB(str(database)).get_move_probs_batch(["two", "one"])
