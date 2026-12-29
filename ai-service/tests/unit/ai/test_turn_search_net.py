"""The small network inside the compiled whole-turn search, against a plain numpy copy of what it should compute."""

import random
import struct

import numpy as np
import pytest

from app.ai import fast_turn_search as fts
from app.ai.native import build
from app.ai.turn_race import WEIGHTS
from app.game_engine import GameEngine
from app.models import BoardType, GameState
from app.training.initial_state import create_initial_state

CHANNELS, LAYERS, HIDDEN = 6, 2, 5
SCALE = np.array([1, 1, 1, 1, 1, 1, 1 / 3, 1 / 3, 1 / 6, 1 / 6, 1 / 3, 1 / 3])


@pytest.fixture(scope="module")
def core(tmp_path_factory) -> fts.Core:
    if build.find_compiler() is None:
        pytest.skip("no C++ compiler")
    return fts.Core(build.build(tmp_path_factory.mktemp("native") / "_turn_search.so"))


@pytest.fixture(scope="module")
def network(tmp_path_factory):
    c, h, rng = CHANNELS, HIDDEN, np.random.default_rng(3)
    shapes = [(108, c), (c,), (18, c)] + [(9 * c, c), (c,)] * LAYERS + [(2 * c + 18, h), (h,), (h,), (1,)]
    weights = [rng.normal(0, 0.3, shape).astype(np.float32) for shape in shapes]
    path = tmp_path_factory.mktemp("net") / "small.bin"
    path.write_bytes(struct.pack("<3i", c, LAYERS, h) + b"".join(w.tobytes() for w in weights))
    return path, weights


def start(board=BoardType.SQUARE8, points=True) -> GameState:
    state = create_initial_state(board, 2)
    options = {"swapRuleEnabled": False, "ringsPerPlayer": 24}
    if points:
        options |= {"scoring": "multiplier", "pointsTarget": 48, "territoryClaim": "keep-a-stack"}
    return GameState.model_validate({**state.model_dump(by_alias=True), "rulesOptions": options})


def turn_starts(seed: int, turns: int, board=BoardType.SQUARE8) -> list[fts.RtState]:
    """Positions at the start of a turn of one random game."""
    rng, state, found, last = random.Random(seed), start(board), [], 0
    while state.game_status == "active" and len(found) < turns:
        if state.current_player != last:
            found.append(fts.encode(state))
            last = state.current_player
        moves = GameEngine.get_valid_moves(state, last)
        if not moves:
            needed = GameEngine.get_phase_requirement(state, last)
            moves = [GameEngine.synthesize_bookkeeping_move(needed, state)]
        state = GameEngine.apply_move(state, rng.choice(moves))
    return found


HEX = [(x, y) for x in range(-4, 5) for y in range(-4, 5) if abs(x + y) <= 4]
HEX_STEPS = [(0, 0), (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]


def expected(s: fts.RtState, weights, hexagon=False) -> float:
    me = s.player - 1
    cells, half = (61, 31) if hexagon else (64, 33)
    planes = np.zeros((64, 12))
    held, rings_on = [0, 0], [0, 0]
    markers = [0, 0]
    for i in range(s.n_markers):
        side = (s.marker_owner[i] - 1) ^ me
        planes[s.marker_cell[i], side] = 1
        markers[side] += 1
    land = [bin(s.collapsed[me ^ side]).count("1") for side in (0, 1)]
    for cell in range(64):
        for side in (0, 1):
            planes[cell, 2 + side] = s.collapsed[me ^ side] >> cell & 1
    for i in range(s.n_stacks):
        cell, height = s.stack_cell[i], s.stack_height[i]
        stack = [(s.stack_rings[i] >> k & 1) ^ me for k in range(height)]  # bottom to top, 0: the mover's
        side = stack[-1]
        cap = next((k for k, ring in enumerate(reversed(stack)) if ring != side), height)
        count = [stack.count(0), stack.count(1)]
        held[side] += 1
        planes[cell, 4 + side], planes[cell, 6 + side] = 1, min(cap, 15)
        planes[cell, 8 + side] = min(height, 24)
        for p in (0, 1):
            rings_on[p] += count[p]
            planes[cell, 10 + p] = min(count[p] - (cap if p == side else 0), 15)
    you = me ^ 1
    free = cells - s.n_stacks - s.n_markers - sum(land)
    numbers = np.minimum(2, [
        s.points[me] / s.points_target, s.points[you] / s.points_target, land[0] / half, land[1] / half,
        s.hand[me] / s.ring_cap, s.hand[you] / s.ring_cap, rings_on[0] / s.ring_cap, rings_on[1] / s.ring_cap,
        held[0] / 8, held[1] / 8, s.points_target / 72, s.ring_cap / 36, 0, s.keep_stack,
        markers[0] / 20, markers[1] / 20, free / cells, 1])

    def around(x):
        """Each space's own and its neighbours' rows, nothing beyond the edge."""
        if hexagon:
            out = np.zeros((64, 9, x.shape[1]))
            for cell, (a, b) in enumerate(HEX):
                for k, (da, db) in enumerate(HEX_STEPS):
                    if (a + da, b + db) in HEX:
                        out[cell, k] = x[HEX.index((a + da, b + db))]
            return out.reshape(64, -1)
        grid = np.pad(x.reshape(8, 8, -1), ((1, 1), (1, 1), (0, 0)))
        return np.concatenate([grid[dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], axis=2).reshape(64, -1)

    first, first_bias, wide, *rest = weights
    x = np.maximum(0, around(planes * SCALE) @ first + first_bias + numbers @ wide)
    for k in range(LAYERS):
        x = x + np.maximum(0, around(x) @ rest[2 * k] + rest[2 * k + 1])
    h1, h1_bias, h2, h2_bias = rest[2 * LAYERS:]
    hidden = np.maximum(0, np.concatenate([x[:cells].mean(0), x[:cells].max(0), numbers]) @ h1 + h1_bias)
    return float(hidden @ h2 + h2_bias[0])


@pytest.mark.parametrize("board", [BoardType.SQUARE8, BoardType.HEX8])
def test_it_computes_what_it_should(core, network, board):
    path, weights = network
    states = [s for seed in range(4) for s in turn_starts(seed, 40, board)]
    found = core.rate(path, states)
    wanted = [expected(s, weights, board == BoardType.HEX8) for s in states]
    assert len(states) > 80
    assert np.ptp(wanted) > 0.5
    np.testing.assert_allclose(found, wanted, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("style", fts.THINK_STYLES)
@pytest.mark.parametrize("board", [BoardType.SQUARE8, BoardType.HEX8])
def test_every_search_uses_it(core, network, style, board):
    state = turn_starts(1, 9, board)[-1]
    weights = WEIGHTS[board] + (0.0,) * (fts.TERMS - 8)
    line, found, after = core.think(state, 5.0, weights, max_expansions=30, style=style, net=network[0])
    assert line
    assert found.rated > 0 or found.exact
    now = state
    for move in line:
        now = core.apply(now, move)
    assert bytes(now)[:8 * 64] == bytes(after)[:8 * 64]
    assert core.think(state, 5.0, weights, max_expansions=30, style=style)[1].rated == 0


def test_other_games_and_other_files_are_refused(core, network, tmp_path):
    for state in (start(points=False), start(BoardType.HEX8, points=False)):
        with pytest.raises(fts.Unsupported):
            core.rate(network[0], [fts.encode(state)])
        with pytest.raises(fts.Unsupported):
            core.think(fts.encode(state), 0.1, WEIGHTS[BoardType.SQUARE8], net=network[0])
    with pytest.raises(fts.Unsupported):
        core.rate(network[0], [fts.encode(start(board)) for board in (BoardType.SQUARE8, BoardType.HEX8)])
    cut = tmp_path / "cut.bin"
    cut.write_bytes(network[0].read_bytes()[:-4])
    for path in (cut, tmp_path / "missing.bin"):
        with pytest.raises(ValueError, match="not a network"):
            core.net(path)
