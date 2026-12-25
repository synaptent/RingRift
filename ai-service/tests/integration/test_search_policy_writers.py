"""Drive the five writers without weights, external games, services or training."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.ai.canonical_move_encoding import encode_move_for_board
from app.ai.multi_game_gumbel import MultiGameGumbelRunner
from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, GameStatus, MoveType
from app.training.initial_state import create_initial_state
from app.training.search_policy import action_policy, recording_policies, search_key, visit_policy
from scripts.jsonl_to_npz import _policy_target


def choices(state):
    moves = GameEngine.get_valid_moves(state, state.current_player)
    # Pick a non-origin cell. List ordinals 0 and 1 must not become policy slots.
    target = moves[-1].to
    by_count = {m.placement_count: m for m in moves if m.to == target}
    return by_count[1], by_count[2]


def fake_ai(state, reverse=False):
    one, two = choices(state)
    visits = [(one, 1), (one, 2), (two, 1)]
    if reverse:
        visits.reverse()
    ai = MagicMock()
    ai.select_move.return_value = one
    ai.get_visit_distribution.return_value = tuple(zip(*visits, strict=True))
    ai._last_search_actions = [SimpleNamespace(move=m, visit_count=w) for m, w in visits]
    return ai


def assert_policy(policy, state):
    one, two = choices(state)
    assert len(policy) == 2
    indices, weights = _policy_target({"mcts_policy": policy}, state)
    assert dict(zip(indices, weights, strict=True)) == {
        encode_move_for_board(one, state.board): 0.75,
        encode_move_for_board(two, state.board): 0.25,
    }


@pytest.mark.parametrize("board", [BoardType.SQUARE8, BoardType.SQUARE19, BoardType.HEX8, BoardType.HEXAGONAL])
@pytest.mark.parametrize("reverse", [True, False])
def test_gumbel_policy_survives_both_key_orders(board, reverse):
    from scripts.generate_gumbel_selfplay import extract_policy_from_gumbel, serialize_move

    state = create_initial_state(board, 3)
    ai = fake_ai(state, reverse)
    policy = extract_policy_from_gumbel(ai, GameEngine.get_valid_moves(state, 1))
    move = serialize_move(choices(state)[0], policy, policy_target=True)
    assert_policy(json.loads(json.dumps(move))["mcts_policy"], state)
    assert policy == visit_policy(ai)
    named, indexed = recording_policies(ai, state.board)
    assert named == policy
    assert_policy(json.loads(json.dumps(indexed)), state)


@pytest.mark.parametrize("gpu_path", [False, True])
def test_multi_game_writer(gpu_path):
    state = create_initial_state(BoardType.SQUARE8, 2)
    runner = MultiGameGumbelRunner(
        num_games=1, board_type=state.board.type, num_players=2, neural_net=None, device="cpu"
    )
    game = runner._init_game_search(0, state)
    actions = fake_ai(state)._last_search_actions
    if gpu_path:
        # Inject the search result. No GPU, search, or fallback to the CPU path.
        runner._gpu_searcher = MagicMock()
        runner._gpu_searcher.search_batch.return_value = ([actions[0].move], [action_policy(actions)])
        runner._run_gpu_tree_search([game])
    else:
        game.actions = actions
        game.remaining_actions = actions[:1]
        runner._apply_best_move(game)
    assert_policy(game.moves_played[0]["mcts_policy"], state)


@pytest.mark.parametrize("board", [BoardType.SQUARE8, BoardType.SQUARE19, BoardType.HEX8, BoardType.HEXAGONAL])
@pytest.mark.parametrize("tensor", [False, True])
def test_required_bookkeeping_policy_is_phase_specific(board, tensor):
    from app.ai.tensor_gumbel_tree import MultiTreeMCTS, MultiTreeMCTSConfig

    initial = create_initial_state(board, 2)
    line = initial.model_copy(update={"current_phase": GamePhase.LINE_PROCESSING})
    territory = initial.model_copy(update={"current_phase": GamePhase.TERRITORY_PROCESSING})
    assert not GameEngine.get_valid_moves(line, line.current_player)
    runner = MultiGameGumbelRunner(num_games=1, board_type=board, num_players=2, neural_net=None, device="cpu")
    game = runner._init_game_search(0, line)
    if tensor:
        # The real tensor singleton branch runs without search or an accelerator.
        runner._gpu_searcher = MultiTreeMCTS(MultiTreeMCTSConfig(device="cpu"))
        runner._run_gpu_tree_search([game])
    else:
        runner._run_synchronized_search([game])
        runner._apply_best_move(game)
    [record] = game.moves_played
    assert record["type"] == MoveType.NO_LINE_ACTION.value
    required = GameEngine.synthesize_bookkeeping_move(GameEngine.get_phase_requirement(line, 1), line)
    assert record["mcts_policy"] == {search_key(required): 1.0}
    indices, weights = _policy_target(record, line)
    assert indices.tolist() == [encode_move_for_board(required, line.board)]
    assert weights.tolist() == [1.0]

    other = GameEngine.synthesize_bookkeeping_move(GameEngine.get_phase_requirement(territory, 1), territory)
    assert other.type == MoveType.NO_TERRITORY_ACTION
    if board in (BoardType.HEX8, BoardType.HEXAGONAL):
        # The shared special slot alone cannot establish legality.
        assert encode_move_for_board(other, line.board) == indices[0]
    wrong = dict(record, mcts_policy={search_key(required): 0.5, search_key(other): 0.5})
    with pytest.raises(ValueError, match="Unmapped"):
        _policy_target(wrong, line)
    for invalid in (initial, territory, line.model_copy(update={"game_status": GameStatus.COMPLETED})):
        with pytest.raises(ValueError, match="Unmapped"):
            _policy_target(record, invalid)


@pytest.mark.parametrize("width", [1, 2])
def test_no_search_has_no_fabricated_multi_action_target(width):
    state = create_initial_state(BoardType.SQUARE8, 2)
    runner = MultiGameGumbelRunner(
        num_games=1, board_type=state.board.type, num_players=2, neural_net=None, device="cpu"
    )
    game = runner._init_game_search(0, state)
    game.actions = [SimpleNamespace(move=m, visit_count=0) for m in choices(state)[:width]]
    game.remaining_actions = game.actions[:1]
    runner._apply_best_move(game)
    assert game.moves_played[0]["policy_target"] is False
    assert "mcts_policy" not in game.moves_played[0]


@pytest.mark.parametrize("fallback", [False, True])
def test_gumbel_runner_records_current_root_only(fallback, monkeypatch):
    from app.training.selfplay_runner import GumbelMCTSSelfplayRunner, SelfplayConfig

    state = create_initial_state(BoardType.SQUARE8, 2)
    ai = fake_ai(state)
    if fallback:
        ai.select_move.return_value = None
    runner = GumbelMCTSSelfplayRunner(
        SelfplayConfig(board_type="square8", num_players=2, max_moves=1, allow_early_cutoff=True)
    )
    runner._mcts_instances = {1: ai}
    runner._base_budget = runner._current_budget = 32
    runner._promotion_difficulty_boost = runner._curriculum_difficulty = 1.0
    monkeypatch.setattr(runner, "_get_pfsp_context", lambda: (None, None))
    result = runner.run_game(0)
    if fallback:
        ai.get_visit_distribution.assert_not_called()
        assert result.move_probs == [None]
    else:
        assert_policy(result.move_probs[0], state)


@pytest.fixture
def recorder(monkeypatch):
    from app.db import unified_recording

    record = MagicMock()
    record.__enter__.return_value = record
    monkeypatch.setattr(unified_recording, "is_recording_enabled", lambda: True)
    monkeypatch.setattr(unified_recording, "UnifiedGameRecorder", lambda *args, **kw: record)
    return record


@pytest.mark.parametrize("agent_type", ["MCTS", "DESCENT"])
def test_tournament_wrapper_records_both_placements(recorder, monkeypatch, agent_type):
    from app.tournament.runner import AgentType, TournamentRunner

    state = create_initial_state(BoardType.SQUARE8, 2)
    ai = fake_ai(state)
    target = "app.ai.mcts_ai.MCTSAI" if agent_type == "MCTS" else "app.ai.descent_ai.DescentAI"
    monkeypatch.setattr(target, lambda **kwargs: ai)
    runner = object.__new__(TournamentRunner)
    runner.scheduler = MagicMock()
    runner.recording_options = MagicMock(enabled=True)
    runner.max_moves = 1
    monkeypatch.setattr(runner, "_resolve_difficulty", lambda *a, **kw: 5)
    agent = SimpleNamespace(agent_type=getattr(AgentType, agent_type), mcts_simulations=1)
    match = SimpleNamespace(match_id="fixture", board_type=BoardType.SQUARE8, num_players=2, agent_ids=["a", "b"])

    class StopAfterWrite(Exception):
        pass

    recorder.add_move.side_effect = StopAfterWrite
    with pytest.raises(StopAfterWrite):
        runner._execute_match_local(match, {"a": agent, "b": agent})
    assert_policy(recorder.add_move.call_args.kwargs["move_probs"], state)


@pytest.mark.parametrize("mode", ["search", "bookkeeping", "invalid"])
def test_p2p_records_one_snapshot_for_both_destinations(recorder, monkeypatch, tmp_path, mode):
    import sys

    from app.models.game_record import GameRecord
    from scripts.p2p.handlers.evaluation_play import EvaluationPlayHandlersMixin

    state = create_initial_state(BoardType.SQUARE8, 2)
    ai = fake_ai(state)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr("random.seed", lambda *a: None)
    monkeypatch.setattr("random.randint", lambda *_: 42)
    monkeypatch.setattr("app.ai.mcts_ai.MCTSAI", lambda *a, **kw: ai)
    if mode == "invalid":
        ai.get_visit_distribution.side_effect = [ai.get_visit_distribution.return_value, (choices(state), [1.0])]
    done = state.model_copy(update={"game_status": GameStatus.COMPLETED, "winner": 1})
    phases = {"bookkeeping": [1, None, 1], "invalid": [None, None], "search": [None]}[mode]
    states = iter([state] * (len(phases) - 1) + [done])
    requirements = iter(phases)
    monkeypatch.setattr(GameEngine, "apply_move", staticmethod(lambda *a, **kw: next(states)))
    monkeypatch.setattr(GameEngine, "get_phase_requirement", staticmethod(lambda *a: next(requirements)))
    monkeypatch.setattr(GameEngine, "synthesize_bookkeeping_move", staticmethod(lambda *a: choices(state)[0]))
    handler = EvaluationPlayHandlersMixin()
    handler.node_id = "fixture"
    monkeypatch.setattr(handler, "_get_ai_service_path", lambda: tmp_path, raising=False)
    result = handler._play_elo_match_sync([{"ai_type": "mcts"}] * 2, "square8", 2, "fixture")
    assert ai.get_visit_distribution.call_count == phases.count(None)
    if mode == "invalid":
        assert result is None
        recorder.add_move.assert_called_once()
        recorder.finalize.assert_not_called()
        assert recorder.__exit__.call_args.args[0] is ValueError
        assert not list(tmp_path.rglob("*.jsonl"))
        return
    assert result["game_length"] == (3 if mode == "bookkeeping" else 1)
    recorder.finalize.assert_called_once()
    record = GameRecord.from_jsonl_line(next(tmp_path.rglob("*.jsonl")).read_text())
    for i, (call, row) in enumerate(zip(recorder.add_move.call_args_list, record.moves, strict=True)):
        if mode == "bookkeeping" and i != 1:
            assert call.kwargs["move_probs"] is None
            assert row.mcts_policy is None
        else:
            assert_policy(call.kwargs["move_probs"], state)
            assert_policy(json.loads(json.dumps(row.mcts_policy)), state)


def test_invalid_and_partial_distributions_are_not_saved():
    state = create_initial_state(BoardType.SQUARE8, 2)
    one, two = choices(state)
    ai = fake_ai(state)
    for weights in ([1.0], [0, 10**400], [1.0, float("nan")], [True, 1], [1, -0.1], [np.inf, 0]):
        ai.get_visit_distribution.return_value = ([one, two], weights)
        with pytest.raises(ValueError):
            visit_policy(ai)
    ai.get_visit_distribution.return_value = ([one, two], [0, 0])
    assert visit_policy(ai) is None
    assert visit_policy(object()) is None


def test_non_coordinate_decisions_remain_distinct():
    from app.models import MoveType

    move = choices(create_initial_state(BoardType.SQUARE8, 2))[0]
    line = move.model_copy(update={"type": MoveType.PROCESS_LINE, "to": None, "placement_count": None})
    assert search_key(line.model_copy(update={"line_index": 0})) != search_key(
        line.model_copy(update={"line_index": 1})
    )


def test_descent_no_search_clears_previous_policy(monkeypatch):
    from app.ai.descent_ai import DescentAI

    state = create_initial_state(BoardType.SQUARE8, 2)
    move = choices(state)[0]
    ai = object.__new__(DescentAI)
    ai._last_root_state_key = 123
    ai.collect_training_data = False
    ai.move_count = 0
    monkeypatch.setattr(ai, "get_valid_moves", lambda _: [move])
    monkeypatch.setattr(ai, "maybe_select_swap_move", lambda *_: None)
    assert ai.select_move(state) == move
    assert ai.get_visit_distribution() == ([], [])


def test_gpu_batch_rejects_bad_policy_before_advancing_any_game():
    state = create_initial_state(BoardType.SQUARE8, 2)
    runner = MultiGameGumbelRunner(
        num_games=2, board_type=state.board.type, num_players=2, neural_net=None, device="cpu"
    )
    games = [runner._init_game_search(i, state) for i in range(2)]
    move = choices(state)[0]
    key = search_key(move)
    runner._gpu_searcher = MagicMock()
    runner._gpu_searcher.search_batch.return_value = ([move, move], [{key: 1.0}, {key: -0.1}])
    with pytest.raises(ValueError, match="weight"):
        runner._run_gpu_tree_search(games)
    assert all(game.move_count == 0 and not game.moves_played for game in games)
