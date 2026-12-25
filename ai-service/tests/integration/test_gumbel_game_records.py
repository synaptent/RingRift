"""Games saved by generate_gumbel_selfplay.py must be whole games under the rules.

A made-up player picks legal moves by lot. No network, search or graphics card is used.
"""

from __future__ import annotations

import json
import random
import threading
from collections import Counter
from types import SimpleNamespace

import pytest

from app.ai.canonical_move_encoding import encode_move_for_board
from app.ai.inference_evidence import record_fallback
from app.ai.neural_net import RingRiftCNN_v3
from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus, MoveType
from app.training.env import TrainingEnvConfig, make_env
from app.training.model_versioning import ModelVersionManager
from app.training.replay_filter import stored_game_problem
from app.training.search_policy import policy_moves, policy_slots, search_key
from app.utils.program_version import program_version
from scripts import generate_gumbel_selfplay as program

AUTOMATIC = {"no_placement_action", "no_movement_action", "no_line_action", "no_territory_action", "forced_elimination"}


class PlayerByLot:
    """Stands in for GumbelMCTSAI. Reports two searched moves where there is a choice."""

    _last_root_value = 0.25
    neural_net = SimpleNamespace(
        loaded_checkpoint_path="models/other.pth", loaded_checkpoint_sha256="abc", model=SimpleNamespace(num_players=2),
    )

    def reset_for_new_game(self, rng_seed: int) -> None:
        self.rng = random.Random(rng_seed)

    def select_move(self, state):
        moves = GameEngine.get_valid_moves(state, state.current_player)
        move = self.rng.choice(moves)
        other = next((m for m in moves if m != move), None)
        visits = [(move, 3)] + ([(other, 1)] if other else [])
        self._last_search_actions = [SimpleNamespace(move=m, visit_count=n) for m, n in visits]
        return move


def play(board: BoardType, players: int = 2, seed: int = 7):
    env = make_env(TrainingEnvConfig(board_type=board, num_players=players))
    config = program.GumbelSelfplayConfig(board_type=board.value, num_players=players, seed=seed)
    return program.generate_game(env, {p: PlayerByLot() for p in range(1, players + 1)}, config, 0)


def without_times(moves: list[dict]) -> list[dict]:
    return [{k: v for k, v in move.items() if k != "timestamp"} for move in moves]


@pytest.mark.parametrize("board", [BoardType.SQUARE8, BoardType.HEX8])
def test_saved_game_passes_the_export_check(board, tmp_path, monkeypatch):
    monkeypatch.setattr(program, "STALEMATE_THRESHOLD", 10_000)
    result = play(board)
    assert result.status == GameStatus.COMPLETED.value
    assert result.winner == result.final_state.winner

    path = tmp_path / "games.db"
    db = GameReplayDB(str(path), enforce_canonical_history=True)
    config = program.GumbelSelfplayConfig(simulation_budget=64, nn_model_id="made-up")
    program.save_game_to_db(result, db, config=config)
    metadata = json.loads(db.get_game_metadata(result.game_id)["metadata_json"])
    assert metadata["seed"] == result.seed
    assert (metadata["simulation_budget"], metadata["model_ref"]) == (64, "made-up")
    # The file that was loaded, which can be another one than the one asked for
    assert (metadata["model_path"], metadata["model_sha"]) == ("models/other.pth", "abc")
    assert metadata["stopped"] is None
    assert metadata["move_selection"] == "gumbel-search"
    assert program_version().items() <= metadata.items()
    program.save_game_to_jsonl(result, tmp_path / "games.jsonl", config=config)
    stored = json.loads((tmp_path / "games.jsonl").read_text())
    assert stored["provenance"]["move_selection"] == "gumbel-search"
    assert program_version().items() <= stored["provenance"].items()
    initial, moves = db.get_initial_state(result.game_id), db.get_moves(result.game_id)
    assert len(moves) == len(result.moves) == result.num_moves == len(metadata["move_origins"])
    assert stored_game_problem(path, result.game_id, initial, moves) is None

    # Every searched move must be found again among the legal moves, as the export does
    state, searched = initial, Counter()
    probabilities = db.get_move_probs_batch([result.game_id])[result.game_id]
    for index, move in enumerate(moves):
        if index in probabilities:
            slots = policy_slots((m, encode_move_for_board(m, state.board)) for m in policy_moves(state))
            assert all(slots[key, None] >= 0 for key in probabilities[index])
            searched[move.type] += 1
        state = GameEngine.apply_move(state, move, trace_mode=True)
    assert searched[MoveType.PLACE_RING] and searched[MoveType.MOVE_STACK]

    # What was saved before: only the chosen moves
    short = [move for move in moves if move.type.value not in AUTOMATIC]
    assert len(short) < len(moves)
    assert stored_game_problem(path, result.game_id, initial, short) is not None


def test_only_forced_eliminations_may_have_a_count_of_0():
    moves = play(BoardType.HEX8).final_state.move_history
    placed = next(move for move in moves if move.type == MoveType.PLACE_RING)
    zero = {"placement_count": 0}
    forced = placed.model_copy(update={**zero, "type": MoveType.FORCED_ELIMINATION})
    assert search_key(forced).startswith("forced_elimination_")
    with pytest.raises(ValueError, match="placement count"):
        search_key(placed.model_copy(update=zero))


def test_automatic_steps_are_no_policy_target():
    moves = play(BoardType.SQUARE8).moves
    assert [move["moveNumber"] for move in moves] == list(range(1, len(moves) + 1))
    automatic = [move for move in moves if move["type"] in AUTOMATIC]
    assert automatic
    for move in automatic:
        assert move["policy_target"] is False
        assert "mcts_policy" not in move and "value" not in move
        assert move["phase"]
    assert Counter(move["policy_target"] for move in moves)[True] > 0


@pytest.mark.parametrize(
    ("setting", "value", "reason"),
    [("STALEMATE_THRESHOLD", 1, "no_progress"), ("GAME_TIMEOUT_SECONDS", -1, "time_limit")],
)
def test_a_game_that_was_stopped_early_has_no_winner(setting, value, reason, monkeypatch):
    monkeypatch.setattr(program, setting, value)
    result = play(BoardType.SQUARE8)
    assert (result.status, result.winner, result.stopped) == (GameStatus.ACTIVE.value, None, reason)


def test_the_export_refuses_a_game_that_was_stopped_early(tmp_path, monkeypatch):
    monkeypatch.setattr(program, "get_max_moves", lambda *_: 20)
    result = play(BoardType.SQUARE8)
    assert (result.status, result.winner, result.stopped) == (GameStatus.ACTIVE.value, None, "move_limit")

    path = tmp_path / "games.db"
    db = GameReplayDB(str(path), enforce_canonical_history=True)
    program.save_game_to_db(result, db)
    initial, moves = db.get_initial_state(result.game_id), db.get_moves(result.game_id)
    assert stored_game_problem(path, result.game_id, initial, moves) is not None


def test_an_illegal_choice_stops_the_game(monkeypatch):
    first = play(BoardType.SQUARE8).final_state.move_history[0]
    illegal = first.model_copy(update={"player": 2})
    monkeypatch.setattr(program, "EXPLORATION_NOISE_PROB", 0.0)
    monkeypatch.setattr(PlayerByLot, "select_move", lambda self, state: illegal)
    result = play(BoardType.SQUARE8)
    assert (result.moves, result.winner, result.stopped) == ([], None, "illegal_choice")


@pytest.mark.parametrize("network", [
    None,
    SimpleNamespace(loaded_checkpoint_path=None, loaded_checkpoint_sha256=None),  # Random weights
])
def test_no_games_without_a_trained_network(network, tmp_path, monkeypatch):
    monkeypatch.setattr(program, "create_gumbel_ai", lambda *_: SimpleNamespace(neural_net=network))
    output = tmp_path / "games.jsonl"
    config = program.GumbelSelfplayConfig(num_games=1, output_path=str(output), allow_fresh_weights=True)
    with pytest.raises(RuntimeError, match="No trained network"):
        program.run_selfplay(config)
    assert not output.exists()


def test_the_player_never_gets_random_weights(monkeypatch):
    """The network class would record a file that doesn't fit as loaded, so it must refuse it itself."""
    monkeypatch.setattr("app.ai.gumbel_mcts_ai.GumbelMCTSAI", lambda player, ai_config, board: ai_config)
    config = program.GumbelSelfplayConfig(allow_fresh_weights=True)
    assert program.create_gumbel_ai(1, BoardType.SQUARE8, config).allow_fresh_weights is False


@pytest.mark.parametrize("players", [2, 3, 4])
def test_the_player_looks_for_the_network_of_its_number_of_players(players, monkeypatch):
    monkeypatch.setattr("app.ai.gumbel_mcts_ai.GumbelMCTSAI", lambda player, ai_config, board: ai_config)
    config = program.GumbelSelfplayConfig(num_players=players)
    assert program.create_gumbel_ai(1, BoardType.SQUARE8, config).num_players == players


@pytest.mark.parametrize(("made_for", "players"), [(2, 2), (3, 3), (2, 3), (4, 2)])
def test_a_network_only_plays_with_the_number_of_players_it_was_made_for(made_for, players, tmp_path, monkeypatch):
    monkeypatch.setenv("RINGRIFT_FORCE_CPU", "1")
    path = tmp_path / "network.pth"  # The name doesn't give the number away
    model = RingRiftCNN_v3(
        board_size=8, in_channels=14, global_features=20, num_res_blocks=2, num_filters=24, history_length=3,
        num_players=made_for,
    )
    manager = ModelVersionManager()
    manager.save_checkpoint(model, manager.create_metadata(model), str(path))
    config = program.GumbelSelfplayConfig(
        num_players=players, num_games=0, nn_model_id=str(path), use_gpu_tree=False,
        output_path=str(tmp_path / "games.jsonl"),
    )
    if made_for == players:
        assert program.run_selfplay(config) == []
    else:
        with pytest.raises(RuntimeError, match=f"has {made_for} value outputs, but the game has {players} players"):
            program.run_selfplay(config)


def test_the_run_makes_no_more_games_when_a_search_does_not_return(tmp_path, monkeypatch):
    """The search goes on in its thread and would change the player during the next game."""
    release = threading.Event()

    def never_returns(self, state):
        release.wait(60)

    monkeypatch.setattr(PlayerByLot, "select_move", never_returns)
    monkeypatch.setattr(program, "create_gumbel_ai", lambda *_: PlayerByLot())
    monkeypatch.setattr(program, "_emit_gumbel_selfplay_complete", lambda **_: None)
    monkeypatch.setattr(program, "EXPLORATION_NOISE_PROB", 0.0)
    monkeypatch.setattr(program, "MOVE_TIMEOUT_SECONDS", 0.1)
    config = program.GumbelSelfplayConfig(num_games=3, output_path=str(tmp_path / "games.jsonl"))
    try:
        results = program.run_selfplay(config)
    finally:
        release.set()
    assert [(result.stopped, result.winner) for result in results] == [("search_time_limit", None)]


def test_every_move_says_how_it_was_chosen(monkeypatch):
    monkeypatch.setattr(program, "EXPLORATION_NOISE_PROB", 0.5)
    result = play(BoardType.SQUARE8)
    assert len(result.move_origins) == len(result.moves)
    assert {"search", "random", "forced"} <= set(result.move_origins)
    for move, origin in zip(result.moves, result.move_origins, strict=True):
        assert move["policy_target"] is (origin == "search")
        if origin == "random":
            assert "mcts_policy" not in move


def test_a_failed_search_is_not_taught(monkeypatch):
    choose = PlayerByLot.select_move

    def choose_after_a_failure(self, state):
        record_fallback()
        return choose(self, state)

    monkeypatch.setattr(program, "EXPLORATION_NOISE_PROB", 0.0)
    monkeypatch.setattr(PlayerByLot, "select_move", choose_after_a_failure)
    result = play(BoardType.SQUARE8)
    assert set(result.move_origins) == {"fallback", "forced"}
    assert not any(move["policy_target"] for move in result.moves)


def test_a_seed_repeats_the_random_moves(monkeypatch):
    monkeypatch.setattr(program, "EXPLORATION_NOISE_PROB", 1.0)
    monkeypatch.setattr(program, "STALEMATE_THRESHOLD", 10_000)
    first = without_times(play(BoardType.SQUARE8, seed=7).moves)
    random.seed(123)  # Other users of the shared generator must not matter
    assert without_times(play(BoardType.SQUARE8, seed=7).moves) == first
    assert without_times(play(BoardType.SQUARE8, seed=8).moves) != first
