"""A recorded rating game tells which network and which built-in player sat in which seat."""

from __future__ import annotations

import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest

import app.training.background_eval as background_eval
import app.training.game_gauntlet as game_gauntlet
from app.ai.factory import AIFactory
from app.ai.harness import HarnessType
from app.ai.inference_evidence import record_fallback
from app.ai.random_ai import RandomAI
from app.db.game_replay import GameReplayDB
from app.db.move_data_validator import MIN_MOVES_REQUIRED
from app.db.unified_recording import RecordingConfig
from app.models import AIType, BoardType
from app.training.game_gauntlet import BaselineOpponent, create_baseline_ai, run_baseline_gauntlet


@pytest.fixture(autouse=True)
def short_games_without_a_network(monkeypatch):
    """The network's seat gets a random player: only the record matters here."""
    monkeypatch.setattr("app.db.unified_recording.is_recording_enabled", lambda: True)
    monkeypatch.setattr(game_gauntlet, "effective_move_cap", lambda *_: MIN_MOVES_REQUIRED)
    monkeypatch.setattr(game_gauntlet, "verify_model_architecture", lambda *_: (True, ""))
    monkeypatch.setattr("app.training.elo_recording.record_gauntlet_match", lambda **_: None)
    monkeypatch.setattr(
        game_gauntlet, "create_neural_ai",
        lambda player, board_type, **_: create_baseline_ai(BaselineOpponent.RANDOM, player, board_type))


def seats(database):
    """(kind, name) of each seat, one list per game."""
    with sqlite3.connect(database) as connection:
        rows = connection.execute(
            "SELECT game_id, ai_type, ai_profile_id FROM game_players ORDER BY game_id, player_number").fetchall()
    games: dict[str, list] = {}
    for game, *seat in rows:
        games.setdefault(game, []).append(tuple(seat))
    return sorted(games.values())


def rate(database, players, **options):
    settings = RecordingConfig("square8", players, source="gauntlet", db_path=str(database))
    result = run_baseline_gauntlet(
        board_type=BoardType.SQUARE8, num_players=players, games_per_opponent=players, store_results=False,
        opponents=[BaselineOpponent.HEURISTIC], recording_config=settings, early_stopping=False, **options)
    assert settings.model_id is None  # The caller's settings stay as they were
    assert result.total_games == players


@pytest.mark.parametrize("games_at_once", [1, 2])
@pytest.mark.parametrize("players", [2, 3, 4])
def test_every_seat_is_named(tmp_path, players, games_at_once):
    rate(tmp_path / "games.db", players, parallel_games=games_at_once, model_path="models/my_network.pth")
    network, built_in = ("random", "my_network"), ("heuristic", "heuristic")
    assert seats(tmp_path / "games.db") == sorted(
        [network if seat == own else built_in for seat in range(players)] for own in range(players))


def test_a_network_from_memory_is_named_by_its_training(tmp_path, monkeypatch):
    seen = {}

    def run(**options):
        seen.update(options)
        raise ValueError("enough")

    monkeypatch.setattr(game_gauntlet, "run_baseline_gauntlet", run)
    monkeypatch.setattr(background_eval, "HAS_GAME_DISCOVERY", False)
    config = background_eval.EvalConfig(checkpoint_dir=str(tmp_path / "run 7"))
    check = background_eval.BackgroundEvaluator(lambda: {"state_dict": {}}, config, BoardType.SQUARE8, use_real_games=True)
    with pytest.raises(RuntimeError, match="enough"):
        check._run_evaluation(1000)
    assert seen["network_name"] == "run 7, training step 1000"

    rate(tmp_path / "games.db", 2, parallel_games=1, model_getter=dict, network_name=seen["network_name"])
    assert ("random", seen["network_name"]) in seats(tmp_path / "games.db")[0]


@pytest.mark.parametrize("reports", [True, False])
def test_a_stand_in_doesnt_play_under_the_bare_name(tmp_path, monkeypatch, reports):
    def fails_at_first(self, state):
        if not getattr(self, "failed", False):
            self.failed = True
            if reports:
                record_fallback()
            else:  # Like a player whose small network is missing
                self.using_heuristic_fallback = True
        return choose(self, state)

    choose = RandomAI.select_move
    monkeypatch.setattr(RandomAI, "select_move", fails_at_first)
    rate(tmp_path / "games.db", 2, parallel_games=1, model_path="models/my_network.pth")
    network, built_in = ("random", "my_network-with-fallback"), ("heuristic", "heuristic")
    assert seats(tmp_path / "games.db") == sorted([[network, built_in], [built_in, network]])


@pytest.mark.parametrize("games_at_once", [1, 2])
def test_a_game_too_short_to_be_stored_still_counts(tmp_path, monkeypatch, games_at_once):
    monkeypatch.setattr(game_gauntlet, "effective_move_cap", lambda *_: MIN_MOVES_REQUIRED - 1)
    rate(tmp_path / "games.db", 2, parallel_games=games_at_once, model_path="models/my_network.pth")
    assert seats(tmp_path / "games.db") == []


def fail(monkeypatch, step, error, when=lambda **_: True):
    """Let one step of the game database fail."""
    work = getattr(GameReplayDB, step)

    def attempt(self, *args, **details):
        if when(**details):
            raise error
        return work(self, *args, **details)

    monkeypatch.setattr(GameReplayDB, step, attempt)


def rows(database):
    with sqlite3.connect(database) as connection:
        return [connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in ("games", "game_moves")]


@pytest.mark.parametrize("games_at_once", [1, 2])
@pytest.mark.parametrize("error", [sqlite3.OperationalError("disk I/O error"), TypeError("not JSON")])
@pytest.mark.parametrize("step", ["__init__", "_store_initial_state_conn", "_store_move_conn", "_store_history_entry_conn", "_finalize_game_conn"])
def test_a_game_that_cannot_be_stored_counts_and_leaves_nothing(tmp_path, monkeypatch, caplog, step, error, games_at_once):
    GameReplayDB(str(tmp_path / "games.db"))
    # Only the third move fails: the later ones could be stored again
    fail(monkeypatch, step, error, when=lambda move_number=2, **_: move_number == 2)
    rate(tmp_path / "games.db", 2, parallel_games=games_at_once, model_path="models/my_network.pth")
    assert rows(tmp_path / "games.db") == [0, 0]
    assert [m for m in caplog.messages if "isn't stored" in m] == [
        f"The result counts, but the game isn't stored: {type(error).__name__}: {error}"] * 2


def test_games_that_start_together_find_all_tables(tmp_path, monkeypatch):
    main, together, is_new = threading.current_thread(), threading.Barrier(2, timeout=60), []
    create_tables = GameReplayDB._init_schema

    def slowly(self):
        if threading.current_thread() is not main:
            together.wait()  # Both games open the database at the same moment
        is_new.append(not self._db_path.exists())
        time.sleep(0.2)
        create_tables(self)

    monkeypatch.setattr(GameReplayDB, "_init_schema", slowly)
    rate(tmp_path / "games.db", 2, parallel_games=2, model_path="models/my_network.pth")
    assert is_new == [True, False, False]
    assert len(seats(tmp_path / "games.db")) == 2


def test_an_unfinished_game_that_cannot_be_removed_is_reported(tmp_path, monkeypatch, caplog):
    fail(monkeypatch, "_store_move_conn", sqlite3.OperationalError("disk I/O error"), when=lambda move_number, **_: move_number == 2)
    fail(monkeypatch, "_delete_game", sqlite3.OperationalError("disk I/O error"))
    rate(tmp_path / "games.db", 2, parallel_games=1, model_path="models/my_network.pth")
    assert sum("is still in the database" in m for m in caplog.messages) == 2
    with sqlite3.connect(tmp_path / "games.db") as connection:  # Not taken for finished games
        assert connection.execute("SELECT game_status, total_moves FROM games").fetchall() == [("active", 0)] * 2


@pytest.mark.parametrize(("program", "kind"), game_gauntlet._KINDS.items())
def test_the_kinds_are_those_of_the_factory(program, kind):
    assert AIFactory._get_ai_class(AIType(kind)).__name__ == program


def test_players_that_the_factory_doesnt_know():
    class NewAI:
        pass

    harness = SimpleNamespace(config=SimpleNamespace(harness_type=HarnessType.GPU_GUMBEL))
    players = {1: game_gauntlet._HarnessToAIWrapper(harness, 1), 2: NewAI()}
    assert game_gauntlet._who_sat_where(players, {1: "gpu_gumbel"}) == {
        "player_1_ai_type": "gpu_gumbel", "player_1_profile_id": "gpu_gumbel", "player_2_ai_type": "NewAI"}
