"""Rebuilt-per-move AIs draw a fresh random choice each move.

Heuristic/random AIs are rebuilt on every move. Seeded with the game seed
alone, their first draw repeated every move, so a level-2 game was either
all random moves or none.
"""

import random
from types import SimpleNamespace

import pytest

from app import main
from app.training.initial_state import create_initial_state

from app.ai.heuristic_ai import HeuristicAI
from app.main import _per_move_seed
from app.models import AIConfig


def _random_share(seed: int, plies: int = 40, randomness: float = 0.3) -> float:
    hits = 0
    for ply in range(plies):
        state = SimpleNamespace(move_history=[None] * ply)
        cfg = AIConfig(difficulty=2, randomness=randomness, rngSeed=_per_move_seed(seed, state, 1 + ply % 2))
        hits += HeuristicAI(1 + ply % 2, cfg).should_pick_random_move()
    return hits / plies


def test_random_share_per_game_is_near_the_configured_rate():
    shares = [_random_share(seed) for seed in range(1, 21)]
    assert all(0.0 < s < 1.0 for s in shares), shares  # never all-or-nothing
    assert 0.2 < sum(shares) / len(shares) < 0.4


def test_seed_is_deterministic_per_position():
    state = SimpleNamespace(move_history=[None] * 7)
    assert _per_move_seed(5, state, 2) == _per_move_seed(5, state, 2)
    assert _per_move_seed(5, state, 2) != _per_move_seed(5, SimpleNamespace(move_history=[None] * 8), 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [main.AIType.MINIMAX, main.AIType.MCTS, main.AIType.DESCENT, main.AIType.GUMBEL_MCTS])
async def test_search_draws_are_per_decision_on_hits_misses_and_eviction(monkeypatch, kind):
    """The game seed identifies the tree. The decision seed identifies the random stream."""
    monkeypatch.setattr(main, "AI_INSTANCE_CACHE_ENABLED", True)
    monkeypatch.setattr(main, "ai_instances", {})

    class Slot:
        cache_keys = set()

        async def run(self, fn, ai_type, seat, config, **kwargs):
            return SimpleNamespace(rng=random.Random(config.rng_seed), config=config)

    state = create_initial_state()
    config = AIConfig(difficulty=4, randomness=0.08, rngSeed=31)
    slot = Slot()

    async def draw(seat, ply):
        request = SimpleNamespace(
            player_number=seat, game_state=state.model_copy(update={"move_history": [None] * ply})
        )
        ai = await main._move_ai(request, slot, kind, config, None)
        return ai, ai.rng.random()

    first, a = await draw(1, 0)
    second, b = await draw(1, 3)
    assert first is second and len(slot.cache_keys) == 1
    assert first.config.rng_seed == 31
    assert a != b
    main.ai_instances.clear()
    fresh, retry = await draw(1, 3)
    assert fresh is not first
    assert retry == b
    assert (await draw(1, 3))[1] == b
    assert (await draw(2, 3))[1] != b
    assert len(slot.cache_keys) == 2
