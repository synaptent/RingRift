"""Two AI players could not find a function they need, and failed when it was their turn."""

from app.ai.descent_ai import DescentAI
from app.ai.harness.base_harness import HarnessType
from app.ai.harness.harness_registry import create_harness
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType
from app.training.initial_state import create_initial_state


def test_the_random_player_makes_a_legal_move():
    state = create_initial_state(BoardType.SQUARE8, 2)
    harness = create_harness(HarnessType.RANDOM, board_type=BoardType.SQUARE8, num_players=2)

    move, _ = harness.evaluate(state, player_number=1)

    assert move in GameEngine.get_valid_moves(state, 1)


def test_descent_evaluates_positions_together(monkeypatch):
    monkeypatch.setattr("app.ai.gpu_batch.get_device", lambda *_, **__: "cpu")
    state = create_initial_state(BoardType.SQUARE8, 2)
    after_moves = [GameEngine.apply_move(state, move) for move in GameEngine.get_valid_moves(state, 1)[:4]]
    ai = DescentAI(1, AIConfig(difficulty=5, use_neural_net=False))

    values = ai._gpu_batch_heuristic_eval(after_moves)

    assert len(values) == 4
    assert all(-1 < value < 1 for value in values)
