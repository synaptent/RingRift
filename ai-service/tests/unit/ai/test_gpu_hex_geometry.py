"""The GPU simulator must play hex boards on hex geometry.

Hex boards sit on a square canvas (row, column), so only six of a cell's eight
canvas neighbours are neighbours on the board: the two diagonals (1, 1) and
(-1, -1) are not. The corners of the canvas are not part of the board either.
"""

from __future__ import annotations

import pytest
import torch

import scripts.import_gpu_selfplay_to_db as importer
from app.ai.gpu_batch_state import BatchGameState
from app.ai.gpu_canonical_export import convert_gpu_history_to_canonical, export_game_to_canonical_dict
from app.ai.gpu_game_types import (
    GamePhase,
    MoveType,
    get_board_cell_count,
    get_movement_directions,
    get_required_line_length,
)
from app.ai.gpu_line_detection import detect_lines_vectorized, detect_lines_with_metadata, process_lines_batch
from app.ai.gpu_move_application import apply_recovery_moves_vectorized
from app.ai.gpu_move_generation import (
    _generate_capture_moves_batch_legacy,
    _generate_movement_moves_batch_legacy,
    generate_capture_moves_batch_vectorized,
    generate_chain_capture_moves_from_position,
    generate_movement_moves_batch_vectorized,
    generate_placement_moves_batch,
    generate_recovery_moves_batch,
)
from app.ai.gpu_parallel_games import ParallelGameRunner
from app.ai.gpu_territory import _get_neighbors, compute_territory_batch
from app.models import BoardType
from app.rules.core import get_effective_line_length, get_territory_victory_minimum
from app.training.initial_state import create_initial_state

CPU = torch.device("cpu")
GAME = torch.tensor([True])
SIX = {(0, 1), (0, -1), (1, 0), (-1, 0), (1, -1), (-1, 1)}
CENTRE = (4, 4)
AROUND = [(4 + dy, 4 + dx) for dy, dx in SIX]


def _on_hex8(y: int, x: int) -> bool:
    return 0 <= y < 9 and 0 <= x < 9 and abs(y + x - 8) <= 4


def _hex8(num_players: int = 2, stacks: dict | None = None, markers: dict | None = None) -> BatchGameState:
    """One hex8 game, player 1 to move. ``stacks``: (row, column) -> rings, bottom to top."""
    state = BatchGameState.create_batch(
        batch_size=1, board_size=9, num_players=num_players, device=CPU, board_type="hex8"
    )
    state.current_player[0] = 1
    for (y, x), rings in (stacks or {}).items():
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
    for (y, x), owner in (markers or {}).items():
        state.marker_owner[0, y, x] = owner
    return state


def _destinations(moves) -> set[tuple[int, int]]:
    return set(zip(moves.to_y.tolist(), moves.to_x.tolist(), strict=True))


def _rays(start: tuple[int, int], nearest: int) -> set[tuple[int, int]]:
    """Every hex8 cell in a straight line from ``start``, at least ``nearest`` steps away."""
    return {
        (start[0] + dy * n, start[1] + dx * n)
        for dy, dx in SIX
        for n in range(nearest, 9)
        if _on_hex8(start[0] + dy * n, start[1] + dx * n)
    }


@pytest.mark.parametrize("board_size", [9, 25])
def test_hex_boards_have_six_directions(board_size):
    assert set(get_movement_directions(board_size)) == SIX
    assert len(get_movement_directions(board_size)) == 6


@pytest.mark.parametrize("board_size", [8, 19])
def test_square_boards_keep_eight_directions(board_size):
    assert len(set(get_movement_directions(board_size))) == 8


@pytest.mark.parametrize("board_type", ["hex8", "hexagonal", None])
@pytest.mark.parametrize(("board_size", "cells"), [(9, 61), (25, 469)])
def test_only_the_board_cells_are_open(board_size, cells, board_type):
    if board_type not in (None, {9: "hex8", 25: "hexagonal"}[board_size]):
        pytest.skip("board type belongs to the other size")
    state = BatchGameState.create_batch(
        batch_size=1, board_size=board_size, num_players=2, device=CPU, board_type=board_type
    )
    assert int((~state.is_collapsed[0]).sum()) == cells == get_board_cell_count(board_size)


@pytest.mark.parametrize(
    "generate", [generate_movement_moves_batch_vectorized, _generate_movement_moves_batch_legacy]
)
def test_stack_moves_in_six_directions(generate):
    state = _hex8(stacks={CENTRE: [1, 1]})
    assert _destinations(generate(state, GAME)) == _rays(CENTRE, nearest=2)


def test_placement_needs_a_move_along_a_hex_direction():
    """Open cells on the canvas diagonal do not make a placement legal."""
    state = _hex8()
    state.is_collapsed[0] = True
    for y, x in [CENTRE, (5, 5), (3, 3)]:
        state.is_collapsed[0, y, x] = False
    assert generate_placement_moves_batch(state, GAME).total_moves == 0

    state.is_collapsed[0, 5, 3] = False
    moves = generate_placement_moves_batch(state, GAME)
    placed = set(zip(moves.from_y.tolist(), moves.from_x.tolist(), strict=True))
    assert {CENTRE, (5, 3)} <= placed
    assert (3, 3) not in placed


@pytest.mark.parametrize(
    "generate", [generate_capture_moves_batch_vectorized, _generate_capture_moves_batch_legacy]
)
def test_captures_follow_six_directions(generate):
    assert generate(_hex8(stacks={CENTRE: [1], (5, 5): [2]}), GAME).total_moves == 0

    state = _hex8(stacks={CENTRE: [1], (5, 3): [2]})
    assert _destinations(generate(state, GAME)) == {(6, 2), (7, 1), (8, 0)}


def test_chain_captures_follow_six_directions():
    diagonal = _hex8(stacks={CENTRE: [1], (5, 5): [2]})
    assert generate_chain_capture_moves_from_position(diagonal, 0, *CENTRE) == []

    state = _hex8(stacks={CENTRE: [1], (5, 3): [2]})
    assert set(generate_chain_capture_moves_from_position(state, 0, *CENTRE)) == {(6, 2), (7, 1), (8, 0)}


def test_recovery_slides_to_the_six_neighbours():
    state = _hex8(stacks={(0, 6): [1, 2]}, markers={CENTRE: 1})
    assert _destinations(generate_recovery_moves_batch(state, GAME)) == set(AROUND)


def test_recovery_records_the_stack_that_paid():
    """The engine lets the player choose, so a replay has to know (RR-CANON-R113)."""
    state = _hex8(stacks={(0, 6): [1, 2], (6, 1): [1, 2]}, markers={CENTRE: 1})
    moves = generate_recovery_moves_batch(state, GAME)
    apply_recovery_moves_vectorized(state, torch.tensor([0]), moves, GAME)

    paid = [cell for cell in [(0, 6), (6, 1)] if int(state.stack_height[0][cell]) == 1]
    assert len(paid) == 1
    y, x = paid[0]
    (record,) = convert_gpu_history_to_canonical(state, 0, "hex8")
    assert record["extractionStacks"] == [f"{x - 4},{y - 4},{8 - x - y}"]
    assert "captureTarget" not in record
    assert state.extract_move_history(0)[0]["extraction_stack"] == (y, x)

    parsed = importer.parse_move(record, 1, "2026-01-01T00:00:00", BoardType.HEX8)
    assert parsed.extraction_stacks == tuple(record["extractionStacks"])
    raw = importer.parse_move(state.extract_move_history(0)[0], 1, "2026-01-01T00:00:00", BoardType.HEX8)
    assert raw.extraction_stacks == parsed.extraction_stacks


@pytest.mark.parametrize(
    ("step", "is_line"), [((0, 1), True), ((1, 0), True), ((1, -1), True), ((1, 1), False)]
)
def test_lines_run_along_the_three_hex_axes(step, is_line):
    cells = [(4 + step[0] * n, 4 + step[1] * n) for n in range(-2, 2)]
    assert all(_on_hex8(y, x) for y, x in cells)
    state = _hex8(markers=dict.fromkeys(cells, 1))

    in_line, _ = detect_lines_vectorized(state, 1)
    found = detect_lines_with_metadata(state, 1)[0]
    assert in_line[0].nonzero().tolist() == (sorted(map(list, cells)) if is_line else [])
    assert [set(line.positions) for line in found] == ([set(cells)] if is_line else [])


@pytest.mark.parametrize(
    ("step", "first"),
    [((0, 1), (4, 2)), ((1, 0), (5, 4)), ((1, -1), (5, 3))],
)
def test_line_record_names_the_cell_the_engine_starts_from(step, first):
    cells = [(4 + step[0] * n, 4 + step[1] * n) for n in range(-2, 2)]
    state = _hex8(markers=dict.fromkeys(cells, 1))
    assert process_lines_batch(state, GAME)[0] == first


@pytest.mark.parametrize("num_players", [2, 3, 4])
@pytest.mark.parametrize(
    ("board_type", "board_size"),
    [(BoardType.SQUARE8, 8), (BoardType.HEX8, 9), (BoardType.SQUARE19, 19), (BoardType.HEXAGONAL, 25)],
)
def test_line_length_matches_the_rules(board_type, board_size, num_players):
    assert get_required_line_length(board_size, num_players) == get_effective_line_length(board_type, num_players)


@pytest.mark.parametrize("cell", [(4, 4), (5, 4)])
def test_territory_neighbours_do_not_depend_on_the_row(cell):
    assert set(_get_neighbors(*cell, 9, True)) == {(cell[0] + dy, cell[1] + dx) for dy, dx in SIX}


@pytest.mark.parametrize("centre", [(4, 4), (5, 4)])
def test_six_markers_enclose_a_cell(centre):
    markers = {(centre[0] + dy, centre[1] + dx): 1 for dy, dx in SIX}
    own, other = (0, 6), (0, 8)
    state = _hex8(stacks={own: [1], other: [2], centre: [2]}, markers=markers)
    state.current_phase[0] = GamePhase.TERRITORY_PROCESSING

    compute_territory_batch(state, GAME, current_player_only=True)

    claimed = {tuple(cell) for cell in (state.territory_owner[0] == 1).nonzero().tolist()}
    assert claimed == {centre, *markers}


@pytest.mark.parametrize("num_players", [2, 3, 4])
@pytest.mark.parametrize(("board_type", "board_size"), [(BoardType.HEX8, 9), (BoardType.HEXAGONAL, 25)])
def test_territory_win_counts_board_cells_only(board_type, board_size, num_players):
    runner = ParallelGameRunner(
        batch_size=1, board_size=board_size, num_players=num_players, device=CPU, board_type=board_type.value
    )
    needed = get_territory_victory_minimum(board_type, num_players)
    runner.state.current_player[0] = 1
    runner.state.territory_count[0, 1] = needed - 1
    assert not runner._check_territory_victory(GAME)[0]
    runner.state.territory_count[0, 1] = needed
    assert runner._check_territory_victory(GAME)[0]


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_simulated_hex8_games_replay_through_the_rules_engine(num_players, capsys):
    torch.manual_seed(12)
    games = 24
    runner = ParallelGameRunner(
        batch_size=games, board_size=9, num_players=num_players, device=CPU, swap_enabled=False, board_type="hex8"
    )
    runner.run_games(emit_events=False)
    state = runner.state

    travelling = {
        int(kind)
        for kind in (
            MoveType.MOVEMENT,
            MoveType.CAPTURE,
            MoveType.RECOVERY_SLIDE,
            MoveType.OVERTAKING_CAPTURE,
            MoveType.CONTINUE_CAPTURE_SEGMENT,
        )
    }
    same_winner = 0
    for game in range(games):
        for kind, _, y, x, to_y, to_x, *_ in state.move_history[game, : int(state.move_count[game])].tolist():
            if kind in travelling:
                dy, dx = to_y - y, to_x - x
                assert dy == 0 or dx == 0 or dy == -dx, f"game {game} moves from {(y, x)} to {(to_y, to_x)}"
                assert _on_hex8(to_y, to_x)

        record = export_game_to_canonical_dict(state, game, "hex8", num_players)
        moves = [
            importer.parse_move(move, number, record["timestamp"], BoardType.HEX8)
            for number, move in enumerate(record["moves"], start=1)
        ]
        start = create_initial_state(board_type=BoardType.HEX8, num_players=num_players)
        try:
            _, final = importer.expand_gpu_jsonl_moves_to_canonical(moves, start)
        except RuntimeError:
            continue  # The engine and the simulator can still end a game at different turns
        same_winner += final.winner == int(state.winner[game])
    assert same_winner >= 0.8 * games
