"""Legacy MCTS (difficulty 7-10) must back up the result of a finished game.

With a network, finished leaves were sent to the network like any other
position, so a move that wins at once was valued at the network's guess.
"""
import numpy as np
import pytest

from app.ai.mcts_ai import MCTSAI
from app.ai.mcts_tree import MCTSNode
from app.models import AIConfig, BoardType
from app.training.env import RingRiftEnv


class _PessimisticNN:
    """Says every position is lost for the side to move."""

    device = "cpu"

    def __init__(self):
        self.states_seen = []

    def evaluate_batch(self, states, value_head=None):
        self.states_seen.extend(states)
        return [-0.9 for _ in states], np.full((len(states), 8), 1 / 8, dtype=np.float32)

    def encode_move(self, move, board):
        return 0


def _ai_and_state(player=None):
    env = RingRiftEnv(board_type=BoardType.SQUARE8, num_players=2, default_seed=3)
    state = env.reset(seed=3)
    if player is not None:
        state = state.model_copy(update={"current_player": player})
    ai = MCTSAI(
        state.current_player,
        AIConfig(difficulty=7, think_time=10, randomness=0.0, rngSeed=1, use_neural_net=False),
    )
    ai.nnue_policy_model = None
    ai._pending_nnue_policy_init = False
    ai.neural_net = _PessimisticNN()
    ai.enable_async_nn_eval = False
    return ai, state


def _finished(state, winner, to_move):
    return state.model_copy(
        update={"game_status": "completed", "winner": winner, "current_player": to_move}
    )


def _tree_with_leaf(ai, state, leaf_state):
    move = ai.rules_engine.get_valid_moves(state, state.current_player)[0]
    root = MCTSNode(state)
    root.to_move_is_root = True
    root.untried_moves = [move]
    child = root.add_child(move, leaf_state)
    child.to_move_is_root = leaf_state.current_player == ai.player_number
    return root, child, move


@pytest.mark.parametrize("player", [1, 2])
@pytest.mark.parametrize("root_wins", [True, False, None])
@pytest.mark.parametrize("next_to_move_is_root", [True, False])
@pytest.mark.parametrize("path", ["sync", "async"])
def test_finished_leaf_backs_up_the_game_result(player, root_wins, next_to_move_is_root, path):
    ai, state = _ai_and_state(player)
    me = ai.player_number
    other = 2 if me == 1 else 1
    leaf_state = _finished(
        state,
        winner=None if root_wins is None else me if root_wins else other,
        to_move=me if next_to_move_is_root else other,
    )
    root, child, move = _tree_with_leaf(ai, state, leaf_state)
    leaves = [(child, leaf_state, [move])]

    if path == "sync":
        ai._evaluate_leaves_legacy(leaves, root)
    else:
        batch, future = ai._prepare_leaf_evaluation_legacy(leaves)
        ai._finish_leaf_evaluation_legacy(batch, future)

    # Value stored for the leaf's side; seen from the root it is the result.
    root_value = 0.0 if root_wins is None else 1.0 if root_wins else -1.0
    leaf_value = root_value if next_to_move_is_root else -root_value
    assert child.visits == 1
    assert child.wins == pytest.approx(leaf_value)
    assert root.visits == 1
    assert root.wins == pytest.approx(root_value)
    # The finished position was never sent to the network.
    assert ai.neural_net.states_seen == []


def test_unfinished_leaf_still_uses_the_network():
    ai, state = _ai_and_state()
    move = ai.rules_engine.get_valid_moves(state, state.current_player)[0]
    leaf_state = ai.rules_engine.apply_move(state, move)
    root, child, move = _tree_with_leaf(ai, state, leaf_state)

    ai._evaluate_leaves_legacy([(child, leaf_state, [move])], root)

    assert len(ai.neural_net.states_seen) == 1
    assert child.visits == 1
    assert abs(child.wins) == pytest.approx(0.9)


def test_root_picks_the_immediate_win_over_a_more_visited_move(monkeypatch):
    ai, state = _ai_and_state()
    moves = ai.rules_engine.get_valid_moves(state, state.current_player)[:2]
    slow, win = moves
    won_state = _finished(state, winner=ai.player_number, to_move=ai.player_number)
    real_apply = ai.rules_engine.apply_move

    def apply(s, m):
        if s is state and str(m) == str(win):
            return won_state
        return real_apply(s, m)

    monkeypatch.setattr(ai.rules_engine, "apply_move", apply)
    root = MCTSNode(state)
    root.untried_moves = list(moves)
    slow_child = root.add_child(slow, real_apply(state, slow))
    win_child = root.add_child(win, won_state)
    slow_child.visits, slow_child.wins = 60, 59.0
    win_child.visits, win_child.wins = 40, 40.0

    selected, _policy = ai._select_best_move_legacy(root, moves, state)

    assert str(selected) == str(win)


def test_stale_stored_win_is_not_trusted(monkeypatch):
    """A child whose stored state says 'won' but whose move no longer wins."""
    ai, state = _ai_and_state()
    moves = ai.rules_engine.get_valid_moves(state, state.current_player)[:2]
    slow, fake = moves
    root = MCTSNode(state)
    root.untried_moves = list(moves)
    slow_child = root.add_child(slow, ai.rules_engine.apply_move(state, slow))
    fake_child = root.add_child(
        fake, _finished(state, winner=ai.player_number, to_move=ai.player_number)
    )
    slow_child.visits, slow_child.wins = 60, 30.0
    fake_child.visits, fake_child.wins = 40, 40.0

    selected, _policy = ai._select_best_move_legacy(root, moves, state)

    assert str(selected) == str(slow)


@pytest.mark.parametrize("suffix", ["payment", "other-choice", "other-seat", "loss"])
def test_payment_finish_is_rechecked_on_the_current_board(suffix, monkeypatch):
    """Hex8 121643, after action 106. Taking territory and paying wins immediately."""
    import random

    from app.evaluation.search_pairs import legal
    from app.game_engine import GameEngine
    from app.models import MoveType
    from app.training.initial_state import create_initial_state
    from scripts.generate_py_differential_fixture import digest

    rng = random.Random(121643)
    state = create_initial_state(BoardType.HEX8, 2)
    for _ in range(106):
        opts = GameEngine.get_valid_moves(state, state.current_player)
        state = GameEngine.apply_move(state, rng.choice(opts) if opts else legal(state)[0])
    assert digest(state) == "9200a9cfabd99b39" and state.current_player == 1
    ai = MCTSAI(1, AIConfig(difficulty=7, rngSeed=1, randomness=0., use_neural_net=False))
    rules = ai.rules_engine
    moves = rules.get_valid_moves(state, 1)
    award, skip = moves
    assert award.type == MoveType.CHOOSE_TERRITORY_OPTION and skip.type == MoveType.SKIP_TERRITORY_PROCESSING
    pending = rules.apply_move(state, award)
    payment, = rules.get_valid_moves(pending, 1)
    won = rules.apply_move(pending, payment)
    assert won.winner == 1 and won.game_status == "completed"
    root = MCTSNode(state)
    root.untried_moves = list(moves)
    win = root.add_child(award, pending)
    win.untried_moves = [payment]
    win.add_child(payment, won)
    slow = root.add_child(skip, rules.apply_move(state, skip))
    slow.visits, win.visits = 60, 40

    apply = rules.apply_move
    if suffix == "other-choice":
        monkeypatch.setattr(rules, "get_valid_moves", lambda *_: [payment, skip])
    elif suffix == "other-seat":
        monkeypatch.setattr(rules, "apply_move", lambda *args: pending.model_copy(update={"current_player": 2}))
    elif suffix == "loss":
        monkeypatch.setattr(rules, "apply_move",
                            lambda s, m: won.model_copy(update={"winner": 2}) if m == payment else apply(s, m))
    selected, policy = ai._select_best_move_legacy(root, moves, state)
    assert selected == (award if suffix == "payment" else skip)
    assert policy[str(skip)] == pytest.approx(0.6)
