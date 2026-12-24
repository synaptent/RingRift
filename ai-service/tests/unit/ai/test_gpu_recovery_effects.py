"""A simulated recovery must leave the board the rules engine leaves (RR-CANON-R110 to R115).

The move bundles everything it causes: the line it completes collapses at once, and
a stack-strike always costs a second ring. Neither is a separate record.
"""

from __future__ import annotations

import pytest
import torch

from app.ai.gpu_batch_state import BatchGameState
from app.ai.gpu_canonical_export import convert_gpu_history_to_canonical
from app.ai.gpu_game_types import GamePhase, MoveType
from app.ai.gpu_move_application import apply_recovery_moves_vectorized
from app.ai.gpu_move_generation import generate_recovery_moves_batch
from app.ai.gpu_parallel_games import ParallelGameRunner
from app.models import BoardType, MarkerInfo, Position, RingStack
from app.models.core import GamePhase as EnginePhase
from app.rules.recovery import apply_recovery_slide, get_expanded_recovery_moves
from app.training.initial_state import create_initial_state

CPU = torch.device("cpu")
GAME = torch.tensor([True])
SIZES = {"square8": 8, "hex8": 9}


def _fill(state: BatchGameState, stacks: dict, markers: dict) -> BatchGameState:
    """Player 1 to move without rings in hand. ``stacks``: (row, column) -> rings, bottom to top."""
    state.current_player[0] = 1
    state.rings_in_hand[0, 1] = 0
    for (y, x), rings in stacks.items():
        cap = next((i for i, ring in enumerate(reversed(rings)) if ring != rings[-1]), len(rings))
        state.stack_owner[0, y, x] = rings[-1]
        state.stack_height[0, y, x] = len(rings)
        state.cap_height[0, y, x] = cap
        state.ring_under_cap[0, y, x] = rings[-1 - cap] if cap < len(rings) else 0
        for level, ring in enumerate(rings):
            state.ring_stack[0, y, x, level] = ring
            if level < len(rings) - cap:
                state.buried_at[0, ring, y, x] += 1
                state.buried_rings[0, ring] += 1
    for (y, x), owner in markers.items():
        state.marker_owner[0, y, x] = owner
    return state


def _batch(board: str, num_players: int, stacks: dict, markers: dict) -> BatchGameState:
    state = BatchGameState.create_batch(
        batch_size=1, board_size=SIZES[board], num_players=num_players, device=CPU, board_type=board
    )
    return _fill(state, stacks, markers)


def _key(board: str, y: int, x: int) -> str:
    return f"{x - 4},{y - 4},{8 - x - y}" if board == "hex8" else f"{x},{y}"


def _slide(state: BatchGameState, start: tuple[int, int], end: tuple[int, int]) -> None:
    moves = generate_recovery_moves_batch(state, GAME)
    ways = list(zip(moves.from_y.tolist(), moves.from_x.tolist(), moves.to_y.tolist(), moves.to_x.tolist(), strict=True))
    apply_recovery_moves_vectorized(state, torch.tensor([ways.index((*start, *end))]), moves, GAME)


def _simulated_board(state: BatchGameState, board: str) -> dict[str, str]:
    cells = {}
    size = SIZES[board]
    for y in range(size):
        for x in range(size):
            height = int(state.stack_height[0, y, x])
            if height:
                cells[_key(board, y, x)] = "".join(map(str, state.ring_stack[0, y, x, :height].tolist()))
            elif int(state.marker_owner[0, y, x]):
                cells[_key(board, y, x)] = f"m{int(state.marker_owner[0, y, x])}"
            elif int(state.territory_owner[0, y, x]):
                cells[_key(board, y, x)] = f"#{int(state.territory_owner[0, y, x])}"
    return cells


def _engine_result(board: str, num_players: int, stacks: dict, markers: dict, record: dict) -> tuple[dict, int, int]:
    """Board, eliminated rings and territory of player 1 after the engine applies the recorded recovery."""

    def position(y: int, x: int) -> Position:
        return Position(**dict(zip("xyz", map(int, _key(board, y, x).split(",")), strict=False)))

    # A slide that completes several lines is one engine move per line. The record
    # names no line, and importing it takes the first engine move that fits.
    game = create_initial_state(board_type=BoardType(board), num_players=num_players)
    game.players[0].rings_in_hand = 0
    game.current_phase = EnginePhase.MOVEMENT
    for (y, x), rings in stacks.items():
        cap = next((i for i, ring in enumerate(reversed(rings)) if ring != rings[-1]), len(rings))
        game.board.stacks[_key(board, y, x)] = RingStack(
            position=position(y, x), rings=list(rings), stackHeight=len(rings), capHeight=cap, controllingPlayer=rings[-1]
        )
    for (y, x), owner in markers.items():
        game.board.markers[_key(board, y, x)] = MarkerInfo(position=position(y, x), player=owner, type="regular")

    move, *_ = [
        move
        for move in get_expanded_recovery_moves(game, 1)
        if move.type.value == "recovery_slide"
        and move.from_pos.to_key() == ",".join(str(record["from"][c]) for c in "xyz" if c in record["from"])
        and move.to.to_key() == ",".join(str(record["to"][c]) for c in "xyz" if c in record["to"])
        and list(move.extraction_stacks or ()) == record["extractionStacks"]
    ]
    unnamed = game.model_copy(deep=True)
    assert apply_recovery_slide(game, move).success
    # Replaying the record as it stands must collapse the same line.
    assert apply_recovery_slide(unnamed, move.model_copy(update={"collapse_positions": None})).success
    assert unnamed.board.collapsed_spaces == game.board.collapsed_spaces
    cells = {key: "".join(map(str, stack.rings)) for key, stack in game.board.stacks.items()}
    cells.update({key: f"m{marker.player}" for key, marker in game.board.markers.items()})
    cells.update({key: f"#{owner}" for key, owner in game.board.collapsed_spaces.items()})
    return cells, game.players[0].eliminated_rings, game.players[0].territory_spaces


# name: board, players, stacks, markers, slide from, slide to, rings paid, spaces gained
CASES = {
    "strike uncovers the only buried ring, which leaves the stack empty": (
        "hex8", 4, {(4, 4): [1, 3]}, {(4, 5): 1}, (4, 5), (4, 4), 2, 0),
    "strike uncovers the only buried ring, above another player's": (
        "square8", 3, {(4, 4): [3, 1, 2]}, {(4, 5): 1}, (4, 5), (4, 4), 2, 0),
    "strike uncovers two rings and one of them pays": (
        "square8", 2, {(4, 4): [1, 1, 2]}, {(4, 5): 1}, (4, 5), (4, 4), 2, 0),
    "strike uncovers one buried ring and another pays": (
        "square8", 2, {(4, 4): [1, 2], (0, 0): [1, 2]}, {(4, 5): 1}, (4, 5), (4, 4), 2, 0),
    "slide completes an exact line": (
        "square8", 2, {(0, 0): [1, 2]}, {(4, 1): 1, (4, 2): 1, (4, 3): 1, (5, 4): 1}, (5, 4), (4, 4), 1, 4),
    "slide joins two halves into an overlength line": (
        "square8", 3, {(0, 0): [1, 2]}, {(4, 1): 1, (4, 2): 1, (4, 4): 1, (4, 5): 1, (5, 3): 1}, (5, 3), (4, 3), 1, 5),
    "slide completes a hex line": (
        "hex8", 2, {(0, 6): [1, 2]}, {(5, 3): 1, (6, 2): 1, (3, 5): 1, (4, 5): 1}, (4, 5), (4, 4), 1, 4),
    "first of two crossing lines collapses though the other is longer": (
        "square8", 3, {(0, 0): [1, 2]},
        {(4, 1): 1, (4, 2): 1, (1, 3): 1, (2, 3): 1, (3, 3): 1, (5, 4): 1}, (5, 4), (4, 3), 1, 3),
    "equal crossing lines on a square board": (
        "square8", 3, {(0, 7): [1, 2]},
        {(2, 1): 1, (3, 2): 1, (2, 3): 1, (3, 3): 1, (5, 4): 1}, (5, 4), (4, 3), 1, 3),
    "equal crossing lines on a hex board": (
        "hex8", 3, {(0, 6): [1, 2]},
        {(2, 4): 1, (3, 4): 1, (5, 3): 1, (6, 2): 1, (4, 5): 1}, (4, 5), (4, 4), 1, 3),
}


@pytest.mark.parametrize("name", CASES)
def test_recovery_leaves_the_engines_board(name: str) -> None:
    board, num_players, stacks, markers, start, end, rings, spaces = CASES[name]
    state = _batch(board, num_players, stacks, markers)
    _slide(state, start, end)

    (record,) = convert_gpu_history_to_canonical(state, 0, board)
    expected = _engine_result(board, num_players, stacks, markers, record)
    assert (
        _simulated_board(state, board),
        int(state.rings_caused_eliminated[0, 1]),
        int(state.territory_count[0, 1]),
    ) == expected
    assert expected[1:] == (rings, spaces)


def test_recovery_line_is_not_recorded_again_in_the_line_phase() -> None:
    """RR-CANON-R115: after the slide the line phase records only that nothing is left."""
    runner = ParallelGameRunner(batch_size=1, board_size=8, num_players=2, device=CPU, swap_enabled=False)
    _fill(runner.state, {(0, 0): [1, 2]}, {(4, 1): 1, (4, 2): 1, (4, 3): 1, (5, 4): 1})
    runner.state.current_phase[0] = GamePhase.MOVEMENT
    for _ in range(2):  # movement, then lines
        runner._step_games()

    kinds = runner.state.move_history[0, : int(runner.state.move_count[0]), 0].tolist()
    assert kinds == [MoveType.RECOVERY_SLIDE, MoveType.NO_LINE_ACTION]
    assert int(runner.state.territory_count[0, 1]) == 4
    assert int(runner.state.rings_caused_eliminated[0, 1]) == 1
