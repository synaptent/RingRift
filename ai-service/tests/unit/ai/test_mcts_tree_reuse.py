"""Legacy MCTS (difficulty 7-10) tree reuse between moves.

``last_root`` is the node after our own move, but the lookup searched its
children for the last move played, so reuse never fired when we moved again
(e.g. place a ring, then move the stack) or when several moves were played
since (a whole opponent turn is 2-4 moves). A reused root must be the
current position.
"""
import random
from datetime import timedelta

import pytest

from app.ai.mcts_ai import MCTSAI
from app.ai.mcts_tree import MCTSNode, MCTSNodeLite
from app.models import AIConfig, BoardType, MoveType
from app.training.env import RingRiftEnv


def _ai(player: int, think_time: int = 30) -> MCTSAI:
    ai = MCTSAI(
        player,
        AIConfig(difficulty=7, think_time=think_time, randomness=0.0, rngSeed=1, use_neural_net=False),
    )
    ai.nnue_policy_model = None
    ai._pending_nnue_policy_init = False
    return ai


def _start():
    env = RingRiftEnv(board_type=BoardType.SQUARE8, num_players=2, default_seed=2)
    return env.reset(seed=2)


def _as_received(state):
    """The same position as a server would send it: another timestamp."""
    return state.model_copy(update={"last_move_at": state.last_move_at + timedelta(seconds=3)})


def _line(ai, state, plies, seed=4):
    rng = random.Random(seed)
    states = [state]
    for _ in range(plies):
        moves = ai.rules_engine.get_valid_moves(states[-1], states[-1].current_player)
        states.append(ai.rules_engine.apply_move(states[-1], rng.choice(moves)))
    return states


def _chain(states, visits=5):
    """A tree path through ``states``: one child per node."""
    root = MCTSNode(states[0])
    node = root
    for st in states[1:]:
        child = MCTSNode(st, parent=node, move=st.move_history[-1])
        child.visits, child.wins = visits, 0.0
        node.children.append(child)
        node = child
    root.visits = visits
    return root, node


def test_reuses_last_root_when_we_move_again():
    s0 = _start()
    ai = _ai(s0.current_player)
    move = ai.select_move(s0)
    previous = ai.last_root
    assert previous is not None
    s1 = _as_received(ai.rules_engine.apply_move(s0, move))
    assert s1.current_player == ai.player_number  # placement, then movement
    inherited = previous.visits

    selected = ai.select_move(s1)

    assert ai._training_root is previous
    assert ai._training_root.visits > inherited
    valid = ai.get_valid_moves(s1)
    assert any(selected is m for m in valid)


def test_follows_several_moves_played_since():
    s0 = _start()
    ai = _ai(s0.current_player)
    # Our place + move, our two forced steps, then a whole opponent turn.
    states = _line(ai, s0, 8)
    assert states[8].current_player == ai.player_number
    last_root, end = _chain(states[2:])
    end.untried_moves = ai.get_valid_moves(states[8])  # an evaluated leaf
    ai.last_root = last_root

    ai._search_legacy(_as_received(states[8]), ai.get_valid_moves(states[8]))

    assert ai._training_root is end


def test_node_for_a_different_position_is_not_reused():
    s0 = _start()
    ai = _ai(s0.current_player)
    states = _line(ai, s0, 8)
    current = states[8]
    # The child for the last move played holds a different position.
    tampered_players = [p.model_copy() for p in current.players]
    tampered_players[0] = tampered_players[0].model_copy(
        update={"rings_in_hand": tampered_players[0].rings_in_hand + 1}
    )
    wrong = current.model_copy(update={"players": tampered_players})
    last_root = MCTSNode(states[7])
    child = MCTSNode(wrong, parent=last_root, move=current.move_history[-1])
    child.visits = 5
    child.untried_moves = ai.get_valid_moves(current)
    last_root.children.append(child)
    last_root.visits = 5
    ai.last_root = last_root

    ai._search_legacy(_as_received(current), ai.get_valid_moves(current))

    assert ai._training_root is not child
    assert ai._training_root.game_state is not wrong


@pytest.mark.parametrize("change", ["game", "swap", "pie", "line", "lps", "trail", "action"])
def test_same_material_is_insufficient_for_reuse(change):
    state = _start()
    ai = _ai(state.current_player)
    state = _line(ai, state, 1)[-1]
    ai.last_root = MCTSNode(state)
    incoming = _as_received(state).model_copy(deep=True)
    if change == "game":
        incoming.id += "-new"
    elif change == "swap":
        first, second = incoming.players
        first.id, second.id = second.id, first.id
    elif change == "pie":
        incoming.rules_options = {"swapRuleEnabled": True, "ringsPerPlayer": 20}
    elif change == "line":
        incoming.pending_line_reward_elimination = True
    elif change == "lps":
        incoming.lps_rounds_required += 1
    elif change == "action":
        incoming.move_history[0] = incoming.move_history[0].model_copy(
            update={"type": MoveType.SWAP_SIDES}
        )
    else:
        incoming.move_history = []
    assert ai._reusable_root_legacy(incoming) is None


def test_clear_search_tree_releases_legacy_root():
    state = _start()
    ai = _ai(state.current_player)
    ai.last_root = MCTSNode(state)
    ai.clear_search_tree()
    assert ai.last_root is None


def test_forced_first_move_of_new_game_clears_both_trees(monkeypatch):
    state = _start()
    ai = _ai(state.current_player)
    ai._search_session = ai._session_key(state)
    ai.last_root = MCTSNode(state)
    ai.last_root_lite = MCTSNodeLite()
    forced = ai.get_valid_moves(state)[0]
    monkeypatch.setattr(ai, "get_valid_moves", lambda _: [forced])
    assert ai.select_move(state.model_copy(update={"id": "new-game"})) is forced
    assert ai.last_root is None and ai.last_root_lite is None
