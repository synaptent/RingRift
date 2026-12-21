"""AIFactory must forward board_type to Gumbel MCTS (hex boards otherwise load the square8 model class)."""

import pytest

from app.ai.factory import AIFactory
from app.models import AIConfig, AIType, BoardType

PY = pytest.importorskip("torch")


def _cfg(bt: str) -> AIConfig:
    return AIConfig(
        difficulty=8, think_time=0, randomness=0.0, rng_seed=1,
        nn_model_id=f"canonical_{bt}_2p", use_neural_net=True,
        gumbel_simulation_budget=16, num_players=2,
    )


def _build(fn):
    try:
        return fn()
    except (FileNotFoundError, OSError) as exc:  # model file absent
        pytest.skip(f"model file absent: {exc}")


@pytest.mark.parametrize("bt", ["hex8", "square8"])
def test_create_forwards_board_type(bt):
    ai = _build(lambda: AIFactory.create(AIType.GUMBEL_MCTS, 1, _cfg(bt), board_type=bt))
    assert ai.board_type == BoardType(bt)


def test_create_from_difficulty_forwards_board_type_hex8():
    ai = _build(
        lambda: AIFactory.create_from_difficulty(
            8, 1, num_players=2, board_type="hex8", think_time_override=1, rng_seed=1
        )
    )
    assert ai.board_type == BoardType.HEX8


def test_create_without_board_type_unchanged():
    ai = _build(lambda: AIFactory.create(AIType.GUMBEL_MCTS, 1, _cfg("square8")))
    assert ai.board_type == BoardType.SQUARE8
