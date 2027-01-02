import torch

from app.ai.gpu_parallel_games import GameStatus, ParallelGameRunner


def test_gpu_run_games_max_moves_is_move_count_limit() -> None:
    """Regression guard: max_moves should apply to recorded move_count, not phase steps."""
    device = torch.device("cpu")
    runner = ParallelGameRunner(
        batch_size=4,
        board_size=8,
        num_players=2,
        device=device,
        shadow_validation=False,
        state_validation=False,
        swap_enabled=False,
    )

    max_moves = 5
    results = runner.run_games(allow_early_cutoff=True, max_moves=max_moves)

    assert len(results["status"]) == runner.batch_size
    assert len(results["move_counts"]) == runner.batch_size

    # At least one game should hit the move limit at this small threshold.
    assert any(status == GameStatus.MAX_MOVES for status in results["status"])

    for status, move_count in zip(results["status"], results["move_counts"], strict=False):
        if status == GameStatus.MAX_MOVES:
            assert move_count >= max_moves

