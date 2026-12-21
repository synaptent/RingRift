"""Lane S identity tests: speedups in the heuristic evaluators must return bit-identical values."""
import random
import struct

import pytest

from app.ai.heuristic_ai import HeuristicAI
from app.models import AIConfig, BoardType
from app.training.env import RingRiftEnv


def _bits(x: float) -> bytes:
    return struct.pack("<d", x)


def _states(bt: BoardType, n: int, plies: int, seed: int):
    rng = random.Random(seed)
    env = RingRiftEnv(bt, num_players=n)
    s = env.reset(seed=seed)
    out = []
    for _ in range(plies):
        if s.game_status.value != "active":
            break
        out.append(s)
        s, *_ = env.step(rng.choice(env.legal_moves()))
    return out


def _ref_visible(state, position):
    """The original per-call walk (pre-ray-table), used as a reference."""
    board = state.board
    bt = board.type
    is_hex = bt in (BoardType.HEXAGONAL, BoardType.HEX8)
    limit = (int(getattr(board, "size", 13) or 13) - 1) if is_hex else (8 if bt == BoardType.SQUARE8 else 19)
    dirs = (
        [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0)]
        if not is_hex else None
    )
    from app.ai.fast_geometry import FastGeometry
    dirs = FastGeometry.get_instance().get_los_directions(bt)
    z0 = (position.z if position.z is not None else -position.x - position.y) if is_hex else 0
    vis = []
    for dx, dy, dz in dirs:
        x, y, z = position.x, position.y, z0
        while True:
            x += dx
            y += dy
            if is_hex:
                z += dz
                if abs(x) > limit or abs(y) > limit or abs(z) > limit:
                    break
                k = f"{x},{y},{z}"
            else:
                if x < 0 or x >= limit or y < 0 or y >= limit:
                    break
                k = f"{x},{y}"
            st = board.stacks.get(k)
            if st is not None:
                vis.append(st)
                break
    return vis


CASES = [(BoardType.SQUARE8, 2), (BoardType.HEX8, 2), (BoardType.SQUARE8, 3), (BoardType.HEX8, 4),
         (BoardType.SQUARE19, 2), (BoardType.HEXAGONAL, 2)]


@pytest.mark.parametrize("bt,n", CASES)
def test_fused_vulnerability_overtake_bit_identical(bt, n):
    plies = 90 if bt in (BoardType.SQUARE8, BoardType.HEX8) else 40
    cfg = AIConfig(difficulty=2, randomness=0.0, rng_seed=1)
    ais = {p: HeuristicAI(p, cfg) for p in range(1, n + 1)}
    checked = 0
    for st in _states(bt, n, plies, 4242):
        for p, ai in ais.items():
            te = ai.tactical_evaluator
            sep_v = ai._evaluate_vulnerability(st)
            sep_o = ai._evaluate_overtake_potential(st)
            fv, fo = te.evaluate_vulnerability_and_overtake(st, p)
            assert _bits(fv) == _bits(sep_v)
            assert _bits(fo) == _bits(sep_o)
            comps = ai._compute_component_scores(st)
            assert _bits(comps["vulnerability"]) == _bits(sep_v)
            assert _bits(comps["overtake_potential"]) == _bits(sep_o)
            checked += 1
    assert checked > 0


@pytest.mark.parametrize("bt,n", CASES)
def test_ray_table_matches_reference_walk(bt, n):
    plies = 60 if bt in (BoardType.SQUARE8, BoardType.HEX8) else 20
    ai = HeuristicAI(1, AIConfig(difficulty=2, randomness=0.0, rng_seed=1))
    te = ai.tactical_evaluator
    for st in _states(bt, n, plies, 99):
        for stack in list(st.board.stacks.values()):
            te._visible_stacks_cache.clear()
            got = te._get_visible_stacks(stack.position, st)
            assert [id(s) for s in got] == [id(s) for s in _ref_visible(st, stack.position)]


def test_fusion_disabled_when_overridden():
    ai = HeuristicAI(1, AIConfig(difficulty=2, randomness=0.0, rng_seed=1))
    assert ai._can_fuse_vulnerability_overtake()
    ai._evaluate_vulnerability = lambda gs: 7.0  # instance patch
    assert not ai._can_fuse_vulnerability_overtake()
    st = _states(BoardType.SQUARE8, 2, 3, 1)[0]
    assert ai._compute_component_scores(st)["vulnerability"] == 7.0
