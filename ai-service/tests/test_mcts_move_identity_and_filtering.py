from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

from app.ai.mcts_ai import MCTSAI, MCTSNode, MCTSNodeLite, _moves_match
from app.models import AIConfig, BoardType, Move, MoveType, Position


class _StubBoard:
    def __init__(self, board_type: BoardType):
        self.type = board_type


class _StubState:
    def __init__(self, board_type: BoardType, current_player: int = 1):
        self.board = _StubBoard(board_type)
        self.current_player = current_player


def _place_ring(
    *,
    move_id: str,
    player: int,
    to: Position,
    placement_count: int,
) -> Move:
    ts = datetime.now(timezone.utc)
    return Move(
        id=move_id,
        type=MoveType.PLACE_RING,
        player=player,
        to=to,
        placement_count=placement_count,
        placed_on_stack=False,
        timestamp=ts,
        think_time=0,
        move_number=1,
    )


def test_policy_keys_keep_the_original_fields_and_read_the_shifted_layout() -> None:
    from app.training.search_policy import policy_slots, search_key

    move = _place_ring(move_id="p", player=1, to=Position(x=3, y=4), placement_count=2)
    placement = "place_ring_none_3,4_2"
    assert search_key(move) == placement
    assert search_key(move.model_copy(update={"placed_on_stack": True})) == placement
    capture = move.model_copy(update={
        "type": MoveType.OVERTAKING_CAPTURE, "from_pos": Position(x=3, y=0),
        "capture_target": Position(x=3, y=2), "placement_count": None, "placed_on_stack": None,
    })
    base = "overtaking_capture_3,0_3,4"
    original = base + '|["3,2",null,null,null,[],null,null,null,null,[],[],[],[]]'
    assert search_key(capture) == original

    # The first writer with leaveRing put placed_on_stack before line_index.
    old_placement = placement + "|[null,false,null,null,null,[],null,null,null,null,[],[],[],[]]"
    old_capture = base + '|["3,2",null,null,null,null,[],null,null,null,null,[],[],[],[]]'
    slots = policy_slots([(move, 5), (capture, 8)])
    assert slots[placement, None] == slots[old_placement, None] == 5
    assert slots[original, None] == slots[old_capture, None] == 8


def test_moves_match_distinguishes_multi_ring_placements() -> None:
    pos = Position(x=3, y=4)
    move1 = _place_ring(move_id="simulated", player=1, to=pos, placement_count=1)
    move2 = _place_ring(move_id="simulated", player=1, to=pos, placement_count=2)
    assert _moves_match(move1, move2) is False


def test_update_node_policy_filters_only_exact_child_move_legacy() -> None:
    ai = MCTSAI(player_number=1, config=AIConfig(difficulty=1, use_neural_net=False))
    ai.rules_engine = MagicMock()

    pos = Position(x=1, y=2)
    move1 = _place_ring(move_id="simulated", player=1, to=pos, placement_count=1)
    move2 = _place_ring(move_id="simulated", player=1, to=pos, placement_count=2)
    ai.rules_engine.get_valid_moves.return_value = [move1, move2]

    state = _StubState(BoardType.SQUARE19, current_player=1)
    root = MCTSNode(state)
    root.children = [MCTSNode(state, parent=root, move=move2)]

    ai._update_node_policy_legacy(root, state, policy=[], use_hex_nn=False)

    assert move1 in root.untried_moves
    assert move2 not in root.untried_moves


def test_update_node_policy_filters_only_exact_child_move_incremental() -> None:
    ai = MCTSAI(player_number=1, config=AIConfig(difficulty=1, use_neural_net=False))
    ai.rules_engine = MagicMock()

    pos = Position(x=5, y=6)
    move1 = _place_ring(move_id="simulated", player=1, to=pos, placement_count=1)
    move2 = _place_ring(move_id="simulated", player=1, to=pos, placement_count=2)
    ai.rules_engine.get_valid_moves.return_value = [move1, move2]

    state = _StubState(BoardType.SQUARE19, current_player=1)
    root = MCTSNodeLite()
    root.children = [MCTSNodeLite(parent=root, move=move2)]

    ai._update_node_policy_lite(root, state, policy=[], use_hex_nn=False)

    assert move1 in root.untried_moves
    assert move2 not in root.untried_moves


def test_select_best_move_filters_invalid_multi_ring_child_legacy() -> None:
    ai = MCTSAI(player_number=1, config=AIConfig(difficulty=1, use_neural_net=False))

    pos = Position(x=7, y=8)
    move_valid = _place_ring(move_id="simulated", player=1, to=pos, placement_count=1)
    move_stale = _place_ring(move_id="simulated", player=1, to=pos, placement_count=2)

    state = _StubState(BoardType.SQUARE19, current_player=1)
    root = MCTSNode(state)
    child = MCTSNode(state, parent=root, move=move_stale)
    child.visits = 10
    root.children = [child]

    selected, _policy = ai._select_best_move_legacy(root, [move_valid], MagicMock())
    assert selected == move_valid


def test_select_best_move_filters_invalid_multi_ring_child_incremental() -> None:
    ai = MCTSAI(player_number=1, config=AIConfig(difficulty=1, use_neural_net=False))

    pos = Position(x=9, y=10)
    move_valid = _place_ring(move_id="simulated", player=1, to=pos, placement_count=1)
    move_stale = _place_ring(move_id="simulated", player=1, to=pos, placement_count=2)

    root = MCTSNodeLite()
    child = MCTSNodeLite(parent=root, move=move_stale)
    child.visits = 10
    root.children = [child]

    selected, _policy = ai._select_best_move_incremental(root, [move_valid], MagicMock())
    assert selected == move_valid


def test_deferred_leaf_priors_match_eager_order_and_materialize_on_access() -> None:
    moves = [
        _place_ring(move_id=str(i), player=1, to=Position(x=i, y=0), placement_count=1)
        for i in range(4)
    ]
    priors = [0.1, 0.4, 0.4, 0.1]

    parent = MCTSNodeLite()
    leaf = MCTSNodeLite(parent=parent)
    leaf.defer_priors(moves, priors)

    # Deferred tuple remains unmaterialized until policy_map is accessed.
    assert isinstance(leaf._policy_map, tuple)
    # Tie order matches Python's stable descending sort on priors.
    assert leaf.untried_moves == [moves[1], moves[2], moves[0], moves[3]]

    # First access materializes the exact dict[str, float] mapping.
    materialized = leaf.policy_map
    assert isinstance(leaf._policy_map, dict)
    assert list(materialized.items()) == [
        (str(m), p) for m, p in zip(moves, priors, strict=True)
    ]

    # _update_node_policy defers on unexpanded non-root MCTSNodeLite leaves
    # and stays eager on root nodes, matching untried_moves and policy_map.
    ai = MCTSAI(player_number=1, config=AIConfig(difficulty=1, use_neural_net=False))
    ai.rules_engine = MagicMock()
    ai.rules_engine.get_valid_moves.return_value = moves
    state = _StubState(BoardType.SQUARE8, current_player=1)

    eager_root = MCTSNodeLite()
    deferred_leaf = MCTSNodeLite(parent=eager_root)
    ai._update_node_policy(eager_root, state, policy=None, use_hex_nn=False)
    ai._update_node_policy(deferred_leaf, state, policy=None, use_hex_nn=False)

    assert isinstance(eager_root._policy_map, dict)
    assert isinstance(deferred_leaf._policy_map, tuple)
    assert deferred_leaf.untried_moves == eager_root.untried_moves
    assert deferred_leaf.policy_map == eager_root.policy_map


