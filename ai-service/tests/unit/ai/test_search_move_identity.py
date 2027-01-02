"""Move ordering and search trees must preserve distinct decisions on the same squares."""

from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from app.ai.minimax_ai import MinimaxAI
from app.ai.move_ordering import KillerMoveTable, moves_equal, order_moves
from app.game_engine import GameEngine
from app.models import AIConfig, BoardType, GamePhase, GameStatus, Move, MoveType, Position, RingStack
from app.rules.exact_mutable_state import ExactMutableGameState
from app.training.initial_state import create_initial_state


@pytest.fixture
def minimax():
    return MinimaxAI(1, AIConfig(difficulty=3, use_neural_net=False, use_policy_ordering=False))


@pytest.fixture(params=[MoveType.MOVE_STACK, MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT])
def choices(request):
    state = create_initial_state(BoardType.SQUARE8, 2)
    state.rules_options = {"scoring": "multiplier", "pointsTarget": 1000, "leaveRing": "either"}
    state.current_phase = GamePhase.MOVEMENT
    chain = request.param == MoveType.CONTINUE_CAPTURE_SEGMENT
    stacks = [(0, 0, [1, 1]), (0, 2, [2, 2]), (3, 4, [2])] if chain else [(0, 0, [2, 1]), (0, 2, [2])]
    for x, y, rings in [*stacks, (7, 7, [2])]:
        pos = Position(x=x, y=y)
        state.board.stacks[pos.to_key()] = RingStack(
            position=pos,
            rings=rings,
            stackHeight=len(rings),
            capHeight=rings.count(rings[-1]),
            controllingPlayer=rings[-1],
        )
    if chain:
        first = next(
            m
            for m in GameEngine.get_valid_moves(state, 1)
            if m.type == MoveType.OVERTAKING_CAPTURE and m.to.to_key() == "0,4" and m.leaves == "top"
        )
        state = GameEngine.apply_move(state, first)
    legal = [m for m in GameEngine.get_valid_moves(state, 1) if m.type == request.param]
    by_choice = {m.leaves: m for m in legal if (m.from_pos, m.to) == (legal[0].from_pos, legal[0].to)}
    return state, [by_choice[choice] for choice in (None, "top", "bottom")]


def regenerated(move):
    return move.model_copy(
        update={"id": "regenerated", "timestamp": datetime(2025, 1, 1, tzinfo=UTC), "think_time": 42}
    )


@pytest.mark.parametrize("scored", [False, True])
def test_hybrid_keeps_three_distinct_children_and_their_prior_mass(choices, scored):
    torch = pytest.importorskip("torch")
    from app.ai import gmo_mcts_hybrid as hybrid

    state, moves = choices
    with patch.object(hybrid, "GMOAI"):
        ai = hybrid.GMOMCTSHybrid(1, AIConfig(difficulty=3), hybrid.GMOMCTSConfig(use_gmo_prior=scored))
    ai.gmo.novelty_tracker.compute_novelty.return_value = 0
    ai.gmo.gmo_config.gamma = 0
    scores = [(torch.tensor(float(i)), None, torch.tensor(0.0)) for i in range(len(moves))]
    with patch.object(hybrid, "estimate_uncertainty", side_effect=scores):
        priors = ai._get_gmo_priors(state, moves)
    root = hybrid.MCTSNode(state)
    ai._expand(root, moves, priors)
    assert {node.move.leaves for node in root.children.values()} == {None, "top", "bottom"}
    assert sum(node.prior for node in root.children.values()) == pytest.approx(1)
    if scored:
        weights = [root.children[ai._move_key(move)].prior for move in moves]
        assert weights[0] < weights[1] < weights[2]
    for move in moves:
        assert root.children[ai._move_key(regenerated(move))].move is move


def test_only_the_cached_choice_jumps_ahead(choices, minimax):
    _, moves = choices
    bottom = moves[-1]
    cached = regenerated(bottom)
    table = KillerMoveTable()
    table.store(cached, 2)
    minimax._store_killer_move(cached, 2)
    assert minimax._order_moves_with_killers(moves, 2) == [bottom, *moves[:-1]]
    assert order_moves(moves, 2, table) == [bottom, *moves[:-1]]
    assert all(moves_equal(m, cached) == (m is bottom) for m in moves)


@pytest.mark.parametrize("seat", [1, 2])
def test_legacy_cutoff_applies_the_current_legal_choice(choices, seat):
    minimax = MinimaxAI(seat, AIConfig(difficulty=3, use_neural_net=False))
    state, moves = choices
    minimax._store_killer_move(regenerated(moves[-1]), 2)
    minimax.nodes_visited = 0
    end = state.model_copy(update={"game_status": GameStatus.COMPLETED, "winner": 1, "current_player": 2})
    with (
        patch.object(minimax.rules_engine, "get_valid_moves", return_value=moves),
        patch.object(minimax.rules_engine, "apply_move", return_value=end) as apply,
    ):
        # A win for seat one triggers a beta cutoff for that seat and an alpha cutoff for the other.
        minimax._minimax(state, 2, -1, 1, seat == 1)
    assert apply.call_count == 1
    assert apply.call_args.args[1] is moves[-1]


@pytest.mark.parametrize("seat", [1, 2])
def test_limited_incremental_search_keeps_the_right_branch_and_undoes_it(choices, seat):
    state, moves = choices
    minimax = MinimaxAI(seat, AIConfig(difficulty=3, use_neural_net=False))
    minimax.max_branching_factor = 1
    minimax.turn_based_depth = False
    minimax.quiescence_enabled = False
    minimax.start_time, minimax.time_limit = 0, float("inf")
    minimax.nodes_visited = 0
    minimax._store_killer_move(regenerated(moves[-1]), 1)
    mutable = ExactMutableGameState.from_immutable(state)
    with (
        patch.object(minimax.rules_engine, "get_valid_moves", return_value=moves),
        patch.object(mutable, "make_move", wraps=mutable.make_move) as make,
        patch.object(minimax, "_evaluate_mutable", return_value=2 if seat == 1 else -2),
    ):
        minimax._alpha_beta_mutable(mutable, 1, -1, 1, seat == 1)
    assert make.call_count == 1
    assert make.call_args.args[0] is moves[-1]
    assert mutable.to_immutable() == state
    assert len(minimax.killer_moves.get(1)) == 1


def test_regeneration_does_not_evict_a_different_cutoff(minimax):
    first, second = [
        Move(id=str(n), type=MoveType.PLACE_RING, player=1, to=Position(x=2, y=2), placementCount=n) for n in (1, 2)
    ]
    table = KillerMoveTable()
    for move in (first, second, regenerated(second)):
        table.store(move, 3)
        minimax._store_killer_move(move, 3)
    assert minimax.killer_moves.get(3) == [second, first]
    assert table.get(3) == [second, first]


@pytest.mark.parametrize(
    "change",
    [
        {"player": 2},
        {"to": Position(x=0, y=1, z=1)},
        {"capture_target": Position(x=0, y=0, z=0)},
        {"recovery_option": 2},
        {"elimination_context": "territory"},
        {"extraction_stacks": ("2,1",)},
    ],
)
def test_decision_payload_is_part_of_move_identity(minimax, change):
    move = Move(id="a", type=MoveType.RECOVERY_SLIDE, player=1, to=Position(x=0, y=1, z=-1))
    other = move.model_copy(update=change)
    assert not minimax._moves_equal(move, other)
    assert not moves_equal(move, other)


@pytest.mark.parametrize("fallback", [False, True])
def test_policy_only_orders_non_cutoffs_and_preserves_capture_fallback(minimax, fallback):
    cached = Move(id="two", type=MoveType.PLACE_RING, player=1, to=Position(x=1, y=3), placementCount=2)
    other = cached.model_copy(update={"placement_count": 1, "id": "one"})
    jump = Move(id="jump", type=MoveType.OVERTAKING_CAPTURE, player=1, to=Position(x=4, y=1))
    minimax._store_killer_move(regenerated(cached), 3)
    minimax.policy_model = object()
    minimax.use_policy_ordering = True
    state = object()
    with patch.object(
        minimax, "_order_by_policy", side_effect=ValueError if fallback else None, return_value=[other, jump]
    ) as policy:
        ordered = minimax._order_moves_with_killers([other, jump, cached], 3, state)
    assert ordered == ([cached, jump, other] if fallback else [cached, other, jump])
    assert policy.call_count == 1
    assert len(policy.call_args.args[0]) == 2
