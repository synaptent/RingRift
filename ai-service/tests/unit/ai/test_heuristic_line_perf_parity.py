"""Bit-exact parity tests for HeuristicAI, evaluators, and LineGenerator optimizations.

Verifies:
1. Fused line_potential + line_connectivity matches separate _evaluate_* and
   _compute_*_for_player methods bit-for-bit across square8/hex8/square19/hexagonal
   and 2p/3p/4p, and cleanly falls back when monkeypatched.
2. Single-pass PositionalEvaluator (territory_closure, territory_safety),
   StrategicEvaluator (forced_elimination_risk, pigeonhole empty-cell check),
   MobilityEvaluator (mobility, stack_mobility), TacticalEvaluator, and
   EndgameEvaluator match their per-player reference formulas bit-for-bit.
3. LineGenerator's sound candidate-line pre-filter produces exact Move-list
   parity with BoardManager.find_all_lines across empty, sparse, blocked,
   exact-length, overlength, hex, square, and monkeypatched cases.
4. Full get_evaluation_breakdown() IEEE-754 float64 SHA256 digests match
   unmodified origin/main across all 7 board/player trajectories. The hex8 one
   was recorded again on 24 Dec 2026, when hex8 threats, lines and mobility
   stopped always scoring 0.
"""

from __future__ import annotations

import hashlib
import struct

import pytest

from app.ai.evaluators.mobility_evaluator import MobilityEvaluator
from app.ai.evaluators.positional_evaluator import PositionalEvaluator
from app.ai.evaluators.strategic_evaluator import StrategicEvaluator
from app.ai.heuristic_ai import HeuristicAI
from app.board_manager import BoardManager
from app.game_engine import GameEngine
from app.models import (
    AIConfig,
    BoardType,
    GameState,
    LineInfo,
    MarkerInfo,
    MoveType,
    Position,
    RingStack,
)
from app.rules.generators.line import LineGenerator, _has_candidate_player_line
from app.training.initial_state import create_initial_state


def _play_seeded_trajectory(bt: BoardType, num_players: int, n_moves: int) -> GameState:
    st = create_initial_state(board_type=bt, num_players=num_players)
    for i in range(n_moves):
        moves = GameEngine.get_valid_moves(st, st.current_player)
        if not moves:
            req = GameEngine.get_phase_requirement(st, st.current_player)
            if req is not None:
                m = GameEngine.synthesize_bookkeeping_move(req, st)
                st = GameEngine.apply_move(st, m, trace_mode=True)
                continue
            break
        m = moves[(i * 13 + 5) % len(moves)]
        st = GameEngine.apply_move(st, m, trace_mode=True)
    return st


def _breakdown_sha256(bd: dict[str, float]) -> str:
    h = hashlib.sha256()
    for k in sorted(bd):
        h.update(k.encode())
        h.update(struct.pack("<d", bd[k]))
    return h.hexdigest()[:16]


# Golden IEEE-754 float64 SHA256 digests recorded on unmodified origin/main (254a0ae64)
_GOLDEN_TRAJECTORIES = [
    ("sq8_2p_open", BoardType.SQUARE8, 2, 10, "79e652271720ed03"),
    ("sq8_2p_mid", BoardType.SQUARE8, 2, 120, "fbf1a82ade34a602"),
    ("sq8_3p_mid", BoardType.SQUARE8, 3, 120, "2ad3acba64a99796"),
    ("sq8_4p_mid", BoardType.SQUARE8, 4, 120, "6ad86abd8c23e0c3"),
    ("hex8_2p_mid", BoardType.HEX8, 2, 120, "e28b068b439977d7"),
    ("sq19_2p_mid", BoardType.SQUARE19, 2, 120, "6441034792a366ed"),
    ("hex_2p_mid", BoardType.HEXAGONAL, 2, 120, "9a4482de748e6f9d"),
]


@pytest.mark.parametrize(
    ("name", "board_type", "num_players", "n_moves", "expected_sha"),
    _GOLDEN_TRAJECTORIES,
    ids=[t[0] for t in _GOLDEN_TRAJECTORIES],
)
def test_heuristic_breakdown_bit_exact_golden_sha256(
    name: str,
    board_type: BoardType,
    num_players: int,
    n_moves: int,
    expected_sha: str,
) -> None:
    """Every component in get_evaluation_breakdown matches origin/main bit-for-bit."""
    st = _play_seeded_trajectory(board_type, num_players, n_moves)
    ai = HeuristicAI(player_number=1, config=AIConfig(difficulty=4))
    bd = ai.get_evaluation_breakdown(st)
    assert _breakdown_sha256(bd) == expected_sha, f"Float64 drift on {name}: {bd}"


@pytest.mark.parametrize(
    ("board_type", "num_players"),
    [
        (BoardType.SQUARE8, 2),
        (BoardType.SQUARE8, 4),
        (BoardType.HEX8, 2),
        (BoardType.SQUARE19, 2),
        (BoardType.HEXAGONAL, 2),
    ],
)
def test_fused_line_features_and_evaluators_match_unfused_references(
    board_type: BoardType,
    num_players: int,
) -> None:
    """Fused/single-pass evaluators match per-player reference helpers bit-for-bit."""
    st = _play_seeded_trajectory(board_type, num_players, 80)
    ai = HeuristicAI(player_number=1, config=AIConfig(difficulty=4))

    # 1. Fused line_potential + line_connectivity vs separate methods
    assert ai._can_fuse_line_features()
    fused_pot, fused_conn = ai._evaluate_line_potential_and_connectivity(st)
    sep_pot = ai._evaluate_line_potential(st)
    sep_conn = ai._evaluate_line_connectivity(st)
    assert fused_pot == sep_pot
    assert fused_conn == sep_conn

    # 2. PositionalEvaluator territory_closure & territory_safety vs per-player helpers
    pos_eval = PositionalEvaluator()
    for p in range(1, num_players + 1):
        my_c = pos_eval._compute_closure_score_for_player(st, p)
        opp_cs = [pos_eval._compute_closure_score_for_player(st, q) for q in range(1, num_players + 1) if q != p]
        exp_c = (my_c - max(opp_cs)) * pos_eval.weights.territory_closure
        assert pos_eval.evaluate_territory_closure(st, p) == exp_c

        my_s = pos_eval._compute_safety_score_for_player(st, p)
        opp_ss = [pos_eval._compute_safety_score_for_player(st, q) for q in range(1, num_players + 1) if q != p]
        exp_s = (my_s - max(opp_ss)) * pos_eval.weights.territory_safety
        assert pos_eval.evaluate_territory_safety(st, p) == exp_s

    # 3. StrategicEvaluator forced_elimination_risk vs per-player helper
    strat_eval = StrategicEvaluator()
    for p in range(1, num_players + 1):
        my_r = strat_eval._compute_fe_risk_for_player(st, p)
        opp_rs = [strat_eval._compute_fe_risk_for_player(st, q) for q in range(1, num_players + 1) if q != p]
        exp_r = -(my_r - max(opp_rs)) * strat_eval.weights.forced_elimination_risk
        assert strat_eval.evaluate_forced_elimination_risk(st, p) == exp_r


def test_line_fusion_guard_respects_monkeypatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Overriding/patching _evaluate_line_potential disables fusion cleanly."""
    st = _play_seeded_trajectory(BoardType.SQUARE8, 2, 30)
    ai = HeuristicAI(player_number=1, config=AIConfig(difficulty=4))
    assert ai._can_fuse_line_features()

    monkeypatch.setattr(ai, "_evaluate_line_potential", lambda _s: 123.456)
    assert not ai._can_fuse_line_features()
    bd = ai.get_evaluation_breakdown(st)
    assert bd["line_potential"] == 123.456


def test_positional_safety_distance_zero_edge_case() -> None:
    """Synthetic dist==0 stack/marker overlap matches reference formula exactly."""
    st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    pos = Position(x=3, y=3)
    st.board.markers["3,3"] = MarkerInfo(player=1, position=pos, type="regular")
    st.board.stacks["3,3"] = RingStack(
        position=pos, rings=[2], stackHeight=1, capHeight=1, controllingPlayer=2
    )
    pos_eval = PositionalEvaluator()
    ref = (
        pos_eval._compute_safety_score_for_player(st, 1)
        - pos_eval._compute_safety_score_for_player(st, 2)
    ) * pos_eval.weights.territory_safety
    assert pos_eval.evaluate_territory_safety(st, 1) == ref
    assert ref == -3.0 * pos_eval.weights.territory_safety


def test_strategic_fe_risk_full_board_placement_fallback() -> None:
    """When board has zero empty cells, pigeonhole fallback correctly yields 0 placement actions."""
    st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    for x in range(8):
        for y in range(8):
            st.board.collapsed_spaces[f"{x},{y}"] = 1
    # Replace one cell with a blocked stack for P1
    del st.board.collapsed_spaces["0,0"]
    st.board.stacks["0,0"] = RingStack(
        position=Position(x=0, y=0), rings=[1], stackHeight=1, capHeight=1, controllingPlayer=1
    )
    strat = StrategicEvaluator()
    assert strat._approx_real_actions_for_player(st, 1) == 0
    assert strat.evaluate_forced_elimination_risk(st, 1) == (
        -strat._compute_fe_risk_for_player(st, 1) * strat.weights.forced_elimination_risk
    )


def test_mobility_evaluator_fallback_with_custom_fast_geo() -> None:
    """MobilityEvaluator falls back cleanly if fast_geo lacks private _adjacency_* tables."""
    st = _play_seeded_trajectory(BoardType.SQUARE8, 2, 40)
    stock = MobilityEvaluator()
    expected_m = stock.evaluate_mobility(st, 1)
    expected_sm = stock.evaluate_stack_mobility(st, 1)

    class _ProxyGeo:
        def __init__(self, inner) -> None:
            self._inner = inner

        def get_adjacent_keys(self, key, board_type):
            return self._inner.get_adjacent_keys(key, board_type)

    proxied = MobilityEvaluator(fast_geo=_ProxyGeo(stock.fast_geo))
    assert proxied.evaluate_mobility(st, 1) == expected_m
    assert proxied.evaluate_stack_mobility(st, 1) == expected_sm


def _open_steps(state: GameState, stack: RingStack) -> int:
    """Count a stack's open steps on hex8 from the rules' own directions, without FastGeometry."""
    count = 0
    for direction in BoardManager._get_all_directions(BoardType.HEX8):
        cell = BoardManager._add_direction(stack.position, direction, 1)
        target = state.board.stacks.get(cell.to_key())
        if not BoardManager.is_valid_position(cell, BoardType.HEX8, 9) or cell.to_key() in state.board.collapsed_spaces:
            continue
        count += target is None or (
            target.controlling_player != stack.controlling_player and stack.cap_height >= target.cap_height
        )
    return count


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_hex8_mobility_and_elimination_risk_use_real_neighbours(num_players: int) -> None:
    """On hex8 mobility always scored 0 and every stack looked blocked: the neighbour table was empty."""
    mobility, strategic = MobilityEvaluator(), StrategicEvaluator()
    slow_mobility, slow_strategic = MobilityEvaluator(), StrategicEvaluator()
    slow_mobility._get_adj_dict = slow_strategic._get_adj_dict = lambda _board_type: None
    scores = []
    for n_moves in range(10, 100, 10):
        state = _play_seeded_trajectory(BoardType.HEX8, num_players, n_moves)
        steps = dict.fromkeys(range(1, num_players + 1), 0)
        for stack in state.board.stacks.values():
            steps[stack.controlling_player] += _open_steps(state, stack)
        for player in steps:
            score = mobility.evaluate_mobility(state, player)
            scores.append(score)
            if num_players == 2:
                assert score == (steps[player] - steps[3 - player]) * mobility.weights.mobility
            assert score == slow_mobility.evaluate_mobility(state, player)
            assert mobility.evaluate_stack_mobility(state, player) == slow_mobility.evaluate_stack_mobility(
                state, player
            )
            assert strategic.evaluate_forced_elimination_risk(
                state, player
            ) == slow_strategic.evaluate_forced_elimination_risk(state, player)
            assert strategic._approx_real_actions_for_player(
                state, player
            ) == slow_strategic._approx_real_actions_for_player(state, player)
    assert sum(score != 0 for score in scores) > len(scores) * 0.8


# =============================================================================
# LineGenerator Pre-filter Exact Parity Tests
# =============================================================================


def test_line_generator_prefilter_square_exact_overlength_and_blocked() -> None:
    """LineGenerator matches BoardManager on sparse, blocked, exact, and overlength square lines."""
    lg = LineGenerator()

    # 1. Scattered 5 markers of P1 with no 4-in-a-row -> prefilter False, generate == []
    st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    for x, y in [(0, 0), (1, 0), (2, 0), (4, 0), (5, 5)]:
        st.board.markers[f"{x},{y}"] = MarkerInfo(player=1, position=Position(x=x, y=y), type="regular")
    assert not _has_candidate_player_line(st.board, 1, 4)
    assert lg.generate(st, 1) == []

    # 2. Add (3, 0) -> 5-in-a-row overlength line -> collapse-all + 2 min-segments = 3 moves
    st.board.markers["3,0"] = MarkerInfo(player=1, position=Position(x=3, y=0), type="regular")
    assert _has_candidate_player_line(st.board, 1, 4)
    moves = lg.generate(st, 1)
    assert len(moves) == 3
    assert all(m.type == MoveType.CHOOSE_LINE_OPTION for m in moves)

    # 3. Block (2, 0) with a stack -> splits run into lengths 2 and 2 -> no line
    st.board.stacks["2,0"] = RingStack(
        position=Position(x=2, y=0), rings=[2], stackHeight=1, capHeight=1, controllingPlayer=2
    )
    assert not _has_candidate_player_line(st.board, 1, 4)
    assert lg.generate(st, 1) == []

    # 4. Diagonal exact-length 4 line for P1 -> 1 PROCESS_LINE move
    for i in range(4):
        st.board.markers[f"{i},{i + 2}"] = MarkerInfo(
            player=1, position=Position(x=i, y=i + 2), type="regular"
        )
    assert _has_candidate_player_line(st.board, 1, 4)
    diag_moves = lg.generate(st, 1)
    assert len(diag_moves) == 1
    assert diag_moves[0].type == MoveType.PROCESS_LINE


def test_line_generator_prefilter_hex8_lines() -> None:
    """LineGenerator detects hex8 axial lines and skips non-line hex boards accurately."""
    lg = LineGenerator()
    st = create_initial_state(board_type=BoardType.HEX8, num_players=2)
    # Place 3 markers along East axis (1, 0, -1): (-1,0,1), (0,0,0), (1,0,-1) -> len 3 < 4
    for x, y, z in [(-1, 0, 1), (0, 0, 0), (1, 0, -1)]:
        st.board.markers[f"{x},{y},{z}"] = MarkerInfo(
            player=1, position=Position(x=x, y=y, z=z), type="regular"
        )
    assert not _has_candidate_player_line(st.board, 1, 4)
    assert lg.generate(st, 1) == []

    # Complete length-4 hex line with (2, 0, -2)
    st.board.markers["2,0,-2"] = MarkerInfo(
        player=1, position=Position(x=2, y=0, z=-2), type="regular"
    )
    assert _has_candidate_player_line(st.board, 1, 4)
    moves = lg.generate(st, 1)
    assert len(moves) == 1
    assert moves[0].type == MoveType.PROCESS_LINE


def test_line_generator_respects_monkeypatched_find_all_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Monkeypatching BoardManager.find_all_lines bypasses pre-filter cleanly."""
    st = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    fake_line = LineInfo(
        positions=[Position(x=i, y=0) for i in range(4)],
        player=1,
        length=4,
        direction=Position(x=1, y=0),
    )
    monkeypatch.setattr(BoardManager, "find_all_lines", staticmethod(lambda _b, _np=3: [fake_line]))
    moves = LineGenerator().generate(st, 1)
    assert len(moves) == 1
    assert moves[0].type == MoveType.PROCESS_LINE
