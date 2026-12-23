"""ImprovedMCTSAI must read GameState.current_player (not current_player_number)."""

from app.ai.improved_mcts_ai import ImprovedMCTSAI, RingRiftGameStateAdapter
import pytest

from app.models import AIConfig, BoardType
from app.rules.default_engine import DefaultRulesEngine
from app.training.initial_state import create_initial_state


def test_adapter_reads_current_player():
    state = create_initial_state(BoardType.SQUARE8, 2)
    rules = DefaultRulesEngine()
    adapter = RingRiftGameStateAdapter(state, rules, 1, {}, {})
    assert adapter.get_legal_moves()
    assert adapter.current_player() == state.current_player - 1
    assert adapter.hash().startswith(f"t{state.current_player}")


def test_select_move_returns_legal_move():
    state = create_initial_state(BoardType.SQUARE8, 2)
    ai = ImprovedMCTSAI(1, AIConfig(difficulty=1, think_time=300, randomness=0.0, rng_seed=1))
    move = ai.select_move(state)
    legal = DefaultRulesEngine().get_valid_moves(state, state.current_player)
    assert move is not None
    assert any(move.type == m.type and move.to == m.to and move.from_pos == m.from_pos for m in legal)


def _full(move):
    return move.model_dump(mode="json", exclude={"id", "timestamp", "think_time", "move_number"})


def _playout_positions(num_players, target, seed):
    import random

    rng = random.Random(seed)
    rules = DefaultRulesEngine()
    out = []
    while len(out) < target:
        state = create_initial_state(BoardType.SQUARE8, num_players)
        for _ in range(200):
            moves = rules.get_valid_moves(state, state.current_player)
            if not moves or state.game_status.value != "active":
                break
            out.append(state)
            if len(out) >= target:
                break
            state = rules.apply_move(state, rng.choice(moves))
    return out




@pytest.mark.parametrize("num_players,seed", [(2, 11), (3, 12)])
def test_move_keys_unique_and_moves_are_positions_own(num_players, seed):
    rules = DefaultRulesEngine()
    ai = ImprovedMCTSAI(1, AIConfig(difficulty=1, think_time=100, rng_seed=1))
    positions = _playout_positions(num_players, 200, seed)
    collisions = 0
    for st in positions:
        ad = RingRiftGameStateAdapter(st, rules, 1, {}, {})
        legal = rules.get_valid_moves(st, st.current_player)
        keys = [ad._move_key(m) for m in legal]
        collisions += len(keys) - len(set(keys))
        acts = ad.get_legal_moves()
        assert len(acts) == len(legal)
        for a, m in zip(acts, legal):
            # the position's own Move, not a stale one (incl. placed_on_stack)
            assert _full(ad.legal_move(a)) == _full(m)
        if st.game_status.value == "active" and acts:
            ad.apply_move(acts[-1])  # applies this position's own move without error
    assert collisions == 0


def test_adapter_get_outcome_respects_requested_player_argument():
    """get_outcome(player) must evaluate from the requested 0-indexed player, not fixed root seat."""
    from app.models import GameStatus

    state = create_initial_state(BoardType.SQUARE8, 2)
    state = state.model_copy(update={"game_status": GameStatus.COMPLETED, "winner": 2})
    rules = DefaultRulesEngine()
    # Adapter rooted at P1 (1-indexed), but P2 won
    adapter = RingRiftGameStateAdapter(state, rules, player_number=1, move_to_index={}, index_to_move={})

    assert adapter.get_outcome(0) == -1.0  # P1 (0-indexed 0) lost
    assert adapter.get_outcome(1) == 1.0   # P2 (0-indexed 1) won


def test_adapter_hash_distinguishes_markers_collapsed_and_rings_in_hand():
    """TT hash must distinguish states that differ in markers, collapsed spaces, or rings in hand."""
    from app.models import MarkerInfo, Position

    rules = DefaultRulesEngine()
    base = create_initial_state(BoardType.SQUARE8, 2)

    # 1. Differing marker
    with_marker = base.model_copy(deep=True)
    with_marker.board.markers["2,2"] = MarkerInfo(player=1, position=Position(x=2, y=2), type="regular")

    # 2. Differing collapsed space
    with_collapsed = base.model_copy(deep=True)
    with_collapsed.board.collapsed_spaces["3,3"] = 1

    # 3. Differing rings_in_hand
    with_fewer_rings = base.model_copy(deep=True)
    with_fewer_rings.players[0].rings_in_hand -= 2

    h_base = RingRiftGameStateAdapter(base, rules, 1, {}, {}).hash()
    h_marker = RingRiftGameStateAdapter(with_marker, rules, 1, {}, {}).hash()
    h_collapsed = RingRiftGameStateAdapter(with_collapsed, rules, 1, {}, {}).hash()
    h_rings = RingRiftGameStateAdapter(with_fewer_rings, rules, 1, {}, {}).hash()

    assert h_base != h_marker
    assert h_base != h_collapsed
    assert h_base != h_rings


def test_heuristic_evaluate_uses_current_player_perspective_not_root_seat():
    """_heuristic_evaluate must evaluate from state.current_player, flipping sign on opponent turns."""
    from app.ai.improved_mcts_ai import RingRiftNNAdapter
    from app.models import Position, RingStack

    class _SeatSpyEvaluator:
        def __init__(self, player_number: int):
            self.player_number = player_number
            self.seen_players: list[int] = []

        def evaluate_position(self, game_state):
            self.seen_players.append(self.player_number)
            # Positive if this player controls the center stack, negative otherwise
            stack = game_state.board.stacks.get("3,3")
            return 500.0 if (stack and stack.controlling_player == self.player_number) else -500.0

    rules = DefaultRulesEngine()
    state = create_initial_state(BoardType.SQUARE8, 2)
    state.board.stacks["3,3"] = RingStack(
        position=Position(x=3, y=3), rings=[1, 1], stack_height=2, cap_height=2, controlling_player=1
    )
    # Opponent (P2) to move while P1 holds the big center stack
    state = state.model_copy(update={"current_player": 2})
    adapter_state = RingRiftGameStateAdapter(state, rules, player_number=1, move_to_index={}, index_to_move={})

    spy = _SeatSpyEvaluator(player_number=1)
    nn_adapter = RingRiftNNAdapter(
        model=None, move_to_index={}, index_to_move={}, rules_engine=rules, fallback_evaluator=spy
    )
    _policy, value = nn_adapter.evaluate(adapter_state)

    assert spy.seen_players == [2], f"Expected evaluation from current_player=2, got {spy.seen_players}"
    assert spy.player_number == 1, "Fallback evaluator player_number must be restored after call"
    assert value < 0.0, f"Expected negative value for P2 when P1 dominates center, got {value}"


def test_nn_adapter_evaluates_nnue_with_policy_and_ranks_preferred_move():
    """RingRiftNNAdapter._nn_evaluate must support RingRiftNNUEWithPolicy (3-tuple) and map Move.to."""
    import torch
    import torch.nn as nn

    from app.ai.improved_mcts_ai import RingRiftNNAdapter

    class _FakeNNUEPolicy(nn.Module):
        def __init__(self, target_idx: int):
            super().__init__()
            self.from_head = nn.Linear(1, 1)
            self.to_head = nn.Linear(1, 1)
            self.target_idx = target_idx
            self.calls = 0

        def forward(self, features: torch.Tensor, return_policy: bool = False):
            assert return_policy, "the real model returns only the value without return_policy=True"
            self.calls += 1
            b = features.shape[0]
            val = torch.full((b, 1), 0.75, dtype=torch.float32)
            from_logits = torch.zeros((b, 64), dtype=torch.float32)
            to_logits = torch.full((b, 64), -5.0, dtype=torch.float32)
            to_logits[:, self.target_idx] = 10.0
            return val, from_logits, to_logits

    rules = DefaultRulesEngine()
    state = create_initial_state(BoardType.SQUARE8, 2)
    adapter_state = RingRiftGameStateAdapter(state, rules, player_number=1, move_to_index={}, index_to_move={})
    # Cell (4, 2) -> flat index 2 * 8 + 4 = 20
    model = _FakeNNUEPolicy(target_idx=2 * 8 + 4)
    nn_adapter = RingRiftNNAdapter(
        model=model,
        move_to_index={},
        index_to_move={},
        rules_engine=rules,
        fallback_evaluator=None,
        board_type=BoardType.SQUARE8,
    )

    policy, value = nn_adapter.evaluate(adapter_state)

    assert model.calls == 1, "NNUEWithPolicy model was not invoked (silent fallback to uniform heuristic)"
    assert value == pytest.approx(0.75)
    best_action = max(range(len(policy)), key=lambda i: policy[i])
    best_move = adapter_state.legal_move(best_action)
    assert best_move.to.x == 4 and best_move.to.y == 2

