import os
import sys

# Ensure `app.*` imports resolve when running pytest from ai-service/
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from app.game_engine import GameEngine
from app.models import (
    MarkerInfo,
    Position,
    RingStack,
)
from app.rules.core import BOARD_CONFIGS
from app.rules.placement import (
    PlacementContextPy,
    apply_place_ring_py,
    evaluate_skip_placement_eligibility_py,
    validate_placement_on_board_py,
)
from tests.rules.helpers import (
    _make_base_game_state,
    _make_place_ring_move,
)


def test_validate_placement_on_board_py_accepts_basic_empty_cell() -> None:
    """
    Structurally legal placement on an empty cell is accepted.

    Mirrors TS PlacementAggregate.validatePlacementOnBoard semantics for
    a simple square8 start position with rings available.
    """
    state = _make_base_game_state()
    board = state.board
    board_type = board.type
    board_config = BOARD_CONFIGS[board_type]

    player = state.current_player
    player_obj = next(p for p in state.players if p.player_number == player)

    ctx = PlacementContextPy(
        board_type=board_type,
        player=player,
        rings_in_hand=player_obj.rings_in_hand,
        rings_per_player_cap=board_config.rings_per_player,
    )

    pos = Position(x=0, y=0)
    result = validate_placement_on_board_py(board, pos, 1, ctx)

    assert result.valid is True
    assert result.max_placement_count >= 1


def test_validate_placement_on_board_py_respects_ring_cap() -> None:
    """
    Per-player ring cap prevents further placements once reached.

    Aligns helper semantics with TS ring-cap enforcement
    (RR-CANON-R020).
    """
    state = _make_base_game_state()
    board = state.board
    board_type = board.type
    board_config = BOARD_CONFIGS[board_type]

    player = state.current_player
    per_player_cap = board_config.rings_per_player

    pos = Position(x=1, y=1)
    pos_key = pos.to_key()

    # Stack containing exactly cap rings for this player.
    rings = [player] * per_player_cap
    stack = RingStack(
        position=pos,
        rings=rings,
        stackHeight=len(rings),
        capHeight=len(rings),
        controllingPlayer=player,
    )
    board.stacks[pos_key] = stack

    # Player still has rings in hand, but own-colour rings in play
    # already reach the per-player cap.
    player_obj = next(p for p in state.players if p.player_number == player)
    player_obj.rings_in_hand = 1

    ctx = PlacementContextPy(
        board_type=board_type,
        player=player,
        rings_in_hand=player_obj.rings_in_hand,
        rings_per_player_cap=per_player_cap,
    )

    result = validate_placement_on_board_py(board, pos, 1, ctx)

    assert result.valid is False
    assert result.max_placement_count == 0
    assert result.error_code == "NO_RINGS_AVAILABLE"


def test_skip_eligibility_requires_controlled_stack_when_not_recovery_eligible() -> None:
    """
    Skip-placement is ineligible when the player controls no stacks.

    Mirrors the NO_CONTROLLED_STACKS path for non-recovery-eligible players.
    """
    state = _make_base_game_state()
    board = state.board
    board.stacks.clear()

    player = state.current_player
    result = evaluate_skip_placement_eligibility_py(state, player)

    assert result.eligible is False
    assert result.code == "NO_CONTROLLED_STACKS"


def test_skip_eligibility_allows_recovery_eligible_player_without_stacks() -> None:
    """
    Canonical recovery: skip_placement is the voluntary gateway to recovery.

    A recovery-eligible player (no controlled stacks, has a marker, has a
    buried ring) may record skip_placement even with zero controlled stacks.
    """
    state = _make_base_game_state()
    board = state.board
    board.stacks.clear()
    board.markers.clear()

    player = state.current_player
    opponent = 2 if player == 1 else 1
    # Create an opponent-controlled stack with a buried ring of `player`.
    pos = Position(x=4, y=4)
    pos_key = pos.to_key()
    stack = RingStack(
        position=pos,
        rings=[player, opponent],  # bottom -> top (top ring is opponent)
        stackHeight=2,
        capHeight=1,
        controllingPlayer=opponent,
    )
    board.stacks[pos_key] = stack

    marker_pos = Position(x=0, y=0)
    board.markers[marker_pos.to_key()] = MarkerInfo(
        player=player,
        position=marker_pos,
        type="regular",
    )

    result = evaluate_skip_placement_eligibility_py(state, player)

    assert result.eligible is True


def test_skip_eligibility_true_when_stack_has_action() -> None:
    """
    Skip-placement is eligible when a controlled stack has a legal
    action.
    """
    state = _make_base_game_state()
    board = state.board

    player = state.current_player
    pos = Position(x=0, y=0)
    pos_key = pos.to_key()

    stack = RingStack(
        position=pos,
        rings=[player],
        stackHeight=1,
        capHeight=1,
        controllingPlayer=player,
    )
    board.stacks[pos_key] = stack

    result = evaluate_skip_placement_eligibility_py(state, player)

    assert result.eligible is True
    assert result.code is None


def test_skip_eligibility_rejects_when_no_rings_in_hand() -> None:
    """
    Skip-placement is not allowed when the player has zero rings in hand.
    `no_placement_action` must be recorded instead.
    """
    state = _make_base_game_state()
    board = state.board

    player = state.current_player
    pos = Position(x=0, y=0)
    pos_key = pos.to_key()

    stack = RingStack(
        position=pos,
        rings=[player],
        stackHeight=1,
        capHeight=1,
        controllingPlayer=player,
    )
    board.stacks[pos_key] = stack

    # Exhaust rings in hand for the active player
    for p in state.players:
        if p.player_number == player:
            p.rings_in_hand = 0

    result = evaluate_skip_placement_eligibility_py(state, player)

    assert result.eligible is False
    assert result.code == "NO_RINGS_IN_HAND"


def test_skip_eligibility_rejects_when_no_legal_actions(monkeypatch) -> None:
    """
    Skip-placement is rejected when stacks exist but have no actions.

    Uses a monkeypatch of
    GameEngine._has_any_legal_move_or_capture_from_on_board to force
    the NO_LEGAL_ACTIONS path.
    """
    state = _make_base_game_state()
    board = state.board

    player = state.current_player
    pos = Position(x=0, y=0)
    pos_key = pos.to_key()

    stack = RingStack(
        position=pos,
        rings=[player],
        stackHeight=1,
        capHeight=1,
        controllingPlayer=player,
    )
    board.stacks[pos_key] = stack

    monkeypatch.setattr(
        GameEngine,
        "_has_any_legal_move_or_capture_from_on_board",
        staticmethod(lambda *args, **kwargs: False),
        raising=False,
    )

    result = evaluate_skip_placement_eligibility_py(state, player)

    assert result.eligible is False
    assert result.code == "NO_LEGAL_ACTIONS"


def test_apply_place_ring_py_matches_game_engine() -> None:
    """
    apply_place_ring_py produces same board+players as GameEngine.
    """
    base_state = _make_base_game_state()
    helper_state = _make_base_game_state()

    move = _make_place_ring_move(
        player=base_state.current_player,
        x=0,
        y=0,
        placement_count=2,
    )

    engine_next = GameEngine.apply_move(base_state, move)

    outcome = apply_place_ring_py(helper_state, move)
    next_state = outcome.next_state

    assert next_state.board.stacks == engine_next.board.stacks
    assert next_state.board.markers == engine_next.board.markers
    assert (
        next_state.board.collapsed_spaces
        == engine_next.board.collapsed_spaces
    )
    assert (
        next_state.board.eliminated_rings
        == engine_next.board.eliminated_rings
    )

    assert next_state.players == engine_next.players

    expected_applied = move.placement_count or 1
    assert outcome.applied_count == expected_applied


# ---------------------------------------------------------------------------
# R075: rings in hand but no legal placement -> no_placement_action, not
# skip_placement. TS mirror: tests/unit/placementBlockedNoPlacementAction.shared.test.ts
# (same positions).
# ---------------------------------------------------------------------------


def _b050_stack(x: int, y: int, rings: list[int]) -> dict:
    top = rings[0]
    cap = 0
    for r in rings:
        if r != top:
            break
        cap += 1
    return {
        "position": {"x": x, "y": y},
        "rings": rings,
        "stackHeight": len(rings),
        "capHeight": cap,
        "controllingPlayer": top,
    }


def _b050_position(stacks, markers, free, hands=(3, 3)):
    """square8 where every cell outside `free` is collapsed, owners alternating.

    Ring totals follow R020 (hand + eliminated + on board = rings per player),
    territorySpaces matches collapsed-space ownership, and the game is not over.
    """
    from app.rules.serialization import deserialize_game_state

    free_keys = {f"{x},{y}" for x, y in free}
    collapsed: dict[str, int] = {}
    owned = {1: 0, 2: 0}
    n = 0
    for x in range(8):
        for y in range(8):
            if f"{x},{y}" in free_keys:
                continue
            owner = 1 if n % 2 == 0 else 2
            n += 1
            collapsed[f"{x},{y}"] = owner
            owned[owner] += 1
    from app.models import BoardType

    cap = BOARD_CONFIGS[BoardType.SQUARE8].rings_per_player
    eliminated = {}
    for p in (1, 2):
        on_board = sum(r == p for s in stacks for r in s["rings"])
        eliminated[p] = cap - hands[p - 1] - on_board
    state = deserialize_game_state(
        {
            "gameId": "b050",
            "board": {
                "type": "square8",
                "size": 8,
                "stacks": {f"{s['position']['x']},{s['position']['y']}": s for s in stacks},
                "markers": {
                    f"{x},{y}": {"position": {"x": x, "y": y}, "player": p, "type": "regular"}
                    for x, y, p in markers
                },
                "collapsedSpaces": collapsed,
                "eliminatedRings": {str(p): eliminated[p] for p in (1, 2)},
            },
            "players": [
                {
                    "playerNumber": p,
                    "ringsInHand": hands[p - 1],
                    "eliminatedRings": eliminated[p],
                    "territorySpaces": owned[p],
                }
                for p in (1, 2)
            ],
            "currentPlayer": 1,
            "currentPhase": "ring_placement",
            "turnNumber": 1,
            "moveHistory": [],
            "gameStatus": "active",
            "victoryThreshold": 18,
            "territoryVictoryThreshold": 33,
            "totalRingsEliminated": eliminated[1] + eliminated[2],
        }
    )
    # Guard: an illegal fixture must not pass silently.
    for pl in state.players:
        on_board = sum(r == pl.player_number for st in state.board.stacks.values() for r in st.rings)
        assert pl.rings_in_hand + pl.eliminated_rings + on_board == cap
        assert pl.territory_spaces == sum(o == pl.player_number for o in state.board.collapsed_spaces.values())
        assert pl.territory_spaces < 33
    assert state.game_status.value == "active"
    return state


def _b050_blocked_can_move():
    return _b050_position(
        [_b050_stack(0, 0, [1, 1, 1]), _b050_stack(7, 7, [2])],
        [(1, 0, 2), (2, 0, 2), (3, 0, 2)],
        [(0, 0), (1, 0), (2, 0), (3, 0), (7, 7)],
    )


def _b050_blocked_cannot_move():
    return _b050_position([_b050_stack(0, 0, [1]), _b050_stack(7, 7, [2])], [], [(0, 0), (7, 7)])


def _b050_blocked_recovery():
    """No stacks, owns a marker, has a ring buried under P2's stack."""
    return _b050_position([_b050_stack(7, 7, [2, 1])], [(0, 0, 1)], [(0, 0), (7, 7)])


def _b050_placement_available():
    return _b050_position(
        [_b050_stack(3, 3, [1]), _b050_stack(7, 7, [2])],
        [],
        [(x, y) for x in range(8) for y in range(8)],
    )


def _b050_move(move_type):
    from datetime import datetime

    from app.models import Move

    return Move(
        id=f"b050-{move_type.value}",
        type=move_type,
        player=1,
        to=Position(x=0, y=0),
        timestamp=datetime(2026, 1, 1),
        thinkTime=0,
        moveNumber=1,
    )


def test_blocked_can_move_offers_only_no_placement_action() -> None:
    from app.models import MoveType
    from app.rules.default_engine import DefaultRulesEngine

    state = _b050_blocked_can_move()

    assert [m.type for m in DefaultRulesEngine().get_valid_moves(state, 1)] == [MoveType.NO_PLACEMENT_ACTION]
    assert GameEngine.get_valid_moves(state, 1) == []


def test_blocked_can_move_refuses_skip_and_accepts_no_placement_action() -> None:
    import pytest

    from app.models import MoveType
    from app.rules.default_engine import DefaultRulesEngine

    state = _b050_blocked_can_move()
    result = evaluate_skip_placement_eligibility_py(state, 1)
    engine = DefaultRulesEngine()

    assert result.eligible is False
    assert result.code == "NO_LEGAL_PLACEMENT"
    assert "no_placement_action" in (result.reason or "")
    assert engine.validate_move(state, _b050_move(MoveType.SKIP_PLACEMENT)) is False
    assert engine.validate_move(state, _b050_move(MoveType.NO_PLACEMENT_ACTION)) is True
    with pytest.raises(ValueError):
        GameEngine.apply_move(state, _b050_move(MoveType.SKIP_PLACEMENT))

    after = GameEngine.apply_move(state, _b050_move(MoveType.NO_PLACEMENT_ACTION))
    assert after.current_phase.value == "movement"
    assert after.current_player == 1


def test_blocked_can_move_is_not_anm() -> None:
    from app.rules import global_actions as ga

    state = _b050_blocked_can_move()

    assert ga.has_global_placement_action(state, 1) is False
    assert ga.has_phase_local_interactive_move(state, 1) is True
    assert ga.is_anm_state(state) is False


def test_old_skip_placement_record_still_replays_in_recorded_replay() -> None:
    from app.models import MoveType

    state = _b050_blocked_can_move()
    legacy = GameEngine.apply_move(
        state, _b050_move(MoveType.SKIP_PLACEMENT), trace_mode=True, recorded_replay=True
    )
    canonical = GameEngine.apply_move(state, _b050_move(MoveType.NO_PLACEMENT_ACTION))

    assert legacy.current_phase == canonical.current_phase
    assert legacy.current_player == canonical.current_player
    assert legacy.board.stacks.keys() == canonical.board.stacks.keys()
    assert [p.rings_in_hand for p in legacy.players] == [p.rings_in_hand for p in canonical.players]


def test_blocked_cannot_move_offers_only_no_placement_action() -> None:
    from app.models import MoveType
    from app.rules.default_engine import DefaultRulesEngine

    state = _b050_blocked_cannot_move()

    assert [m.type for m in DefaultRulesEngine().get_valid_moves(state, 1)] == [MoveType.NO_PLACEMENT_ACTION]
    assert evaluate_skip_placement_eligibility_py(state, 1).eligible is False


def test_placement_available_keeps_skip_and_refuses_no_placement_action() -> None:
    from app.models import MoveType
    from app.rules import global_actions as ga
    from app.rules.default_engine import DefaultRulesEngine

    state = _b050_placement_available()
    engine = DefaultRulesEngine()
    types = {m.type for m in GameEngine.get_valid_moves(state, 1)}

    assert MoveType.PLACE_RING in types
    assert MoveType.SKIP_PLACEMENT in types
    assert MoveType.NO_PLACEMENT_ACTION not in types
    assert evaluate_skip_placement_eligibility_py(state, 1).eligible is True
    assert engine.validate_move(state, _b050_move(MoveType.SKIP_PLACEMENT)) is True
    assert engine.validate_move(state, _b050_move(MoveType.NO_PLACEMENT_ACTION)) is False
    assert ga.is_anm_state(state) is False


def test_recorded_replay_accepts_recovery_blocked_skip_but_live_and_trace_do_not() -> None:
    import pytest

    from app.models import MoveType

    state = _b050_blocked_recovery()
    skip = _b050_move(MoveType.SKIP_PLACEMENT)
    canonical = GameEngine.apply_move(state, _b050_move(MoveType.NO_PLACEMENT_ACTION))
    replayed = GameEngine.apply_move(state, skip, trace_mode=True, recorded_replay=True)

    assert replayed.current_phase == canonical.current_phase
    assert replayed.current_player == canonical.current_player
    with pytest.raises(ValueError):
        GameEngine.apply_move(state, skip)
    # trace_mode alone is also used by live AI loops, so it must not accept it.
    with pytest.raises(ValueError):
        GameEngine.apply_move(state, skip, trace_mode=True)


def test_recorded_replay_refuses_cannot_move_blocked_skip() -> None:
    """The old rules never accepted this skip, so replay must not either."""
    import pytest

    from app.models import MoveType

    state = _b050_blocked_cannot_move()
    with pytest.raises(ValueError):
        GameEngine.apply_move(
            state, _b050_move(MoveType.SKIP_PLACEMENT), trace_mode=True, recorded_replay=True
        )


# ---------------------------------------------------------------------------
# R075 follow-up: the two DB parity validators replay recorded games, so they
# must accept an old blocked skip_placement exactly where the engine's
# recorded_replay does, and refuse it everywhere else.
# ---------------------------------------------------------------------------


class _B050FakeReplayDB:
    """The three GameReplayDB reads the parity validators make."""

    def __init__(self, initial_state, moves):
        self._initial_state = initial_state
        self._moves = moves

    def get_game_metadata(self, game_id):
        return {"board_type": "square8", "num_players": 2}

    def get_moves(self, game_id, start=0, end=None):
        return list(self._moves[start:end])

    def get_initial_state(self, game_id):
        return self._initial_state


def _b050_summary(k, state):
    from app.db.game_replay import _compute_state_hash
    from app.db.parity_validator import StateSummary

    return StateSummary(
        move_index=k,
        current_player=state.current_player,
        current_phase=state.current_phase.value,
        game_status=state.game_status.value,
        state_hash=_compute_state_hash(state),
    )


_B050_ELIGIBLE = {"can_move": _b050_blocked_can_move, "recovery": _b050_blocked_recovery}


def _b050_parametrize_eligible():
    import pytest

    return pytest.mark.parametrize("make_state", list(_B050_ELIGIBLE.values()), ids=list(_B050_ELIGIBLE))


@_b050_parametrize_eligible()
def test_legacy_reader_replays_a_recorded_blocked_skip(make_state) -> None:
    from app.models import MoveType
    from app.rules.legacy import replay_with_legacy_fallback

    state = make_state()
    skip = _b050_move(MoveType.SKIP_PLACEMENT)
    expected = GameEngine.apply_move(state, _b050_move(MoveType.NO_PLACEMENT_ACTION))
    row = {"moveType": "skip_placement", "move": skip.model_dump(mode="json", by_alias=True)}
    result = replay_with_legacy_fallback({"initial_state": state, "moves": [row]}, strict=True)
    assert result.final_state is not None
    assert result.final_state.board == expected.board
    assert result.final_state.current_phase == expected.current_phase
    assert result.final_state.current_player == expected.current_player
    assert result.final_state.zobrist_hash == expected.zobrist_hash


def test_legacy_reader_rejects_a_blocked_skip_without_movement_or_recovery() -> None:
    from app.models import MoveType
    from app.rules.legacy import replay_with_legacy_fallback

    record = {"initial_state": _b050_blocked_cannot_move(), "moves": [_b050_move(MoveType.SKIP_PLACEMENT)]}
    result = replay_with_legacy_fallback(record)
    assert not result.success
    assert result.final_state is None
    assert "Invalid placement" in (result.error_message or "")


@_b050_parametrize_eligible()
def test_python_only_parity_replays_old_blocked_skip(make_state) -> None:
    from app.db.parity_validator import validate_game_python_only
    from app.models import MoveType

    db = _B050FakeReplayDB(make_state(), [_b050_move(MoveType.SKIP_PLACEMENT)])
    result = validate_game_python_only(db, "b050")

    assert result.passed is True, result.error_message
    assert result.moves_replayed == 1


@_b050_parametrize_eligible()
def test_ts_hash_parity_old_blocked_skip_matches_canonical_hashes(make_state, monkeypatch) -> None:
    """TS hashes for the canonical record must match Python's replay of the old record."""
    import pytest

    import app.db.parity_validator as pv
    from app.models import MoveType

    state = make_state()
    skip = _b050_move(MoveType.SKIP_PLACEMENT)
    canonical = GameEngine.apply_move(state, _b050_move(MoveType.NO_PLACEMENT_ACTION))
    hashes = {0: _b050_summary(0, state), 1: _b050_summary(1, canonical)}
    monkeypatch.setattr(pv, "get_ts_hashes", lambda db, game_id: hashes)

    result = pv.validate_game_against_ts_hashes(_B050FakeReplayDB(state, [skip]), "b050")

    assert result.passed is True, (result.mismatch_kind, result.error_message)
    assert result.moves_checked == 2
    # The validators opt in; live play and trace-only replay still refuse the skip.
    with pytest.raises(ValueError):
        GameEngine.apply_move(state, skip)
    with pytest.raises(ValueError):
        GameEngine.apply_move(state, skip, trace_mode=True)


def test_parity_validators_refuse_ineligible_blocked_skip(monkeypatch) -> None:
    """A skip the old rules never allowed still fails both recorded-replay validators."""
    import app.db.parity_validator as pv
    from app.models import MoveType

    state = _b050_blocked_cannot_move()
    skip = _b050_move(MoveType.SKIP_PLACEMENT)
    canonical = GameEngine.apply_move(state, _b050_move(MoveType.NO_PLACEMENT_ACTION))
    hashes = {0: _b050_summary(0, state), 1: _b050_summary(1, canonical)}
    monkeypatch.setattr(pv, "get_ts_hashes", lambda db, game_id: hashes)

    py_only = pv.validate_game_python_only(_B050FakeReplayDB(state, [skip]), "b050")
    ts_hash = pv.validate_game_against_ts_hashes(_B050FakeReplayDB(state, [skip]), "b050")

    assert py_only.passed is False
    assert py_only.error_at_move == 0
    assert ts_hash.passed is False
    assert ts_hash.mismatch_kind == "python_replay_error"
    assert ts_hash.diverged_at == 1
