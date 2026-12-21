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
