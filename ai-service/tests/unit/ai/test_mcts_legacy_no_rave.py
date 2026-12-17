"""Legacy MCTS (difficulty 7-10) selects without RAVE.

Backprop credits each node's AMAF with its own move, which is always on the
path, so AMAF equals Q for visited children and is 0 for unvisited ones.
Mixing it in (beta 0.5-0.9) only cancelled first-play reduction and
weakened virtual loss.
"""
from app.ai.mcts_ai import MCTSAI
from app.ai.mcts_tree import MCTSNode
from app.models import AIConfig, BoardType
from app.training.env import RingRiftEnv


def _ai_and_state():
    env = RingRiftEnv(board_type=BoardType.SQUARE8, num_players=2, default_seed=6)
    state = env.reset(seed=6)
    ai = MCTSAI(
        state.current_player,
        AIConfig(difficulty=7, think_time=400, randomness=0.0, rngSeed=1, use_neural_net=False),
    )
    ai.nnue_policy_model = None
    ai._pending_nnue_policy_init = False
    return ai, state


def test_backprop_makes_amaf_a_copy_of_q():
    ai, state = _ai_and_state()
    moves = ai.rules_engine.get_valid_moves(state, state.current_player)[:2]
    root = MCTSNode(state)
    root.untried_moves = list(moves)
    child = root.add_child(moves[0], ai.rules_engine.apply_move(state, moves[0]))
    for value in (0.5, -0.25, 1.0):
        child.update(value, [moves[0]])
    assert child.amaf_visits == child.visits
    assert child.amaf_wins == child.wins


def test_legacy_selection_passes_no_rave(monkeypatch):
    ai, state = _ai_and_state()
    seen: list[float] = []
    original = MCTSNode.uct_select_child

    def record(self, *, c_puct=1.0, rave_k=1000.0, fpu_reduction=0.0):
        seen.append(rave_k)
        return original(self, c_puct=c_puct, rave_k=rave_k, fpu_reduction=fpu_reduction)

    monkeypatch.setattr(MCTSNode, "uct_select_child", record)
    monkeypatch.setattr(ai, "_heuristic_rollout_legacy", lambda s: 0.0)
    moves = ai.rules_engine.get_valid_moves(state, state.current_player)[:3]

    ai._search_legacy(state, moves)

    assert seen  # the selection loop ran
    assert all(k == 0.0 for k in seen)
