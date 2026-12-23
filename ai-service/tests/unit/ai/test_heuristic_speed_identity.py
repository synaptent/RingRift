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


# --- ray table: value-keyed, bounded, canonical-only (Codex RR-140-REVIEW-1220) ---

class _Geo:
    """Injected geometry with caller-controlled direction lists."""

    def __init__(self, sq, hx):
        self.sq, self.hx = sq, hx

    def get_los_directions(self, board_type):
        return self.hx if board_type in (BoardType.HEXAGONAL, BoardType.HEX8) else self.sq


def _canon_lists():
    from app.ai.fast_geometry import FastGeometry
    return ([tuple(d) for d in FastGeometry.SQUARE_LOS_DIRECTIONS],
            [tuple(d) for d in FastGeometry.HEX_DIRECTIONS])


def _ref_with_dirs(state, position, dirs):
    """Reference walk using the supplied directions (same bounds as production)."""
    board = state.board
    bt = board.type
    is_hex = bt in (BoardType.HEXAGONAL, BoardType.HEX8)
    limit = (int(board.size) - 1) if is_hex else (8 if bt == BoardType.SQUARE8 else 19)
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


def _ids(l):
    return [id(s) for s in l]


@pytest.mark.parametrize("bt,n", CASES)
def test_ray_table_fresh_equal_lists_no_growth(bt, n):
    from app.ai.evaluators import tactical_evaluator as T
    ai = HeuristicAI(1, AIConfig(difficulty=2, randomness=0.0, rng_seed=1))
    te = ai.tactical_evaluator
    sq, hx = _canon_lists()
    sts = _states(bt, n, 30, 7)
    for st in sts:  # warm the table
        for stack in list(st.board.stacks.values()):
            te._visible_stacks_cache.clear()
            te._get_visible_stacks(stack.position, st)
    size0 = len(T._RAY_TABLE)
    assert size0 <= 64 + 361 + 61 + 469
    for st in sts:
        for stack in list(st.board.stacks.values()):
            te.set_geometry(_Geo(list(sq), list(hx)))  # fresh equal lists every call
            te._visible_stacks_cache.clear()
            got = te._get_visible_stacks(stack.position, st)
            assert _ids(got) == _ids(_ref_visible(st, stack.position))
    assert len(T._RAY_TABLE) == size0


def test_ray_table_in_place_mutation_and_reorder_not_stale():
    ai = HeuristicAI(1, AIConfig(difficulty=2, randomness=0.0, rng_seed=1))
    te = ai.tactical_evaluator
    sq, hx = _canon_lists()
    for bt, n, dirs in ((BoardType.SQUARE8, 2, sq), (BoardType.HEX8, 2, hx)):
        sts = _states(bt, n, 40, 11)
        live = list(dirs)
        te.set_geometry(_Geo(live if bt == BoardType.SQUARE8 else sq, live if bt == BoardType.HEX8 else hx))
        variants = [list(dirs), list(reversed(dirs)), list(dirs[:-1]), list(dirs[1:]) + [dirs[0]], list(dirs)]
        for v in variants:
            live[:] = v  # in place, same list object (same id) as before
            for st in sts:
                for stack in list(st.board.stacks.values()):
                    te._visible_stacks_cache.clear()
                    got = te._get_visible_stacks(stack.position, st)
                    assert _ids(got) == _ids(_ref_with_dirs(st, stack.position, v))


def test_ray_table_nonstandard_geometry_uses_reference_walk():
    from app.ai.evaluators import tactical_evaluator as T
    ai = HeuristicAI(1, AIConfig(difficulty=2, randomness=0.0, rng_seed=1))
    te = ai.tactical_evaluator
    sq, hx = _canon_lists()
    size0 = len(T._RAY_TABLE)
    odd_sq = [(1, 0, 0), (0, 1, 0), (2, 2, 0)]
    odd_hx = [(1, 0, -1), (0, 1, -1)]
    te.set_geometry(_Geo(odd_sq, odd_hx))
    for bt in (BoardType.SQUARE8, BoardType.HEX8):
        for st in _states(bt, 2, 30, 5):
            for stack in list(st.board.stacks.values()):
                te._visible_stacks_cache.clear()
                got = te._get_visible_stacks(stack.position, st)
                assert _ids(got) == _ids(_ref_with_dirs(st, stack.position, odd_sq if bt == BoardType.SQUARE8 else odd_hx))
    assert len(T._RAY_TABLE) == size0  # nonstandard geometry never populates the table
    # tuple-typed (non-list) directions are also treated as nonstandard, still correct
    te.set_geometry(_Geo(tuple(sq), tuple(hx)))
    st = _states(BoardType.SQUARE8, 2, 10, 5)[-1]
    for stack in list(st.board.stacks.values()):
        te._visible_stacks_cache.clear()
        assert _ids(te._get_visible_stacks(stack.position, st)) == _ids(_ref_with_dirs(st, stack.position, sq))
