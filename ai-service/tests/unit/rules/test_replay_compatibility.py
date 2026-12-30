"""End-to-end tests for app.rules.legacy.replay_compatibility."""

from __future__ import annotations

from copy import deepcopy

import pytest

from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, GameState, GameStatus, Move, MoveType
from app.rules.legacy.replay_compatibility import (
    get_legacy_replay_stats,
    replay_with_legacy_fallback,
    requires_legacy_replay,
    reset_legacy_replay_stats,
)
from app.training.initial_state import create_initial_state


def _build_opening_placement_and_movement() -> tuple[GameState, GameState, list[Move]]:
    """Build a legal opening placement + stack movement pair on square8 2p."""
    initial = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    place_moves = [
        m for m in GameEngine.get_valid_moves(initial, initial.current_player) if m.type == MoveType.PLACE_RING
    ]
    assert place_moves
    place = place_moves[0]
    after_place = GameEngine.apply_move(initial, place, trace_mode=True)

    move_moves = [
        m for m in GameEngine.get_valid_moves(after_place, after_place.current_player) if m.type == MoveType.MOVE_STACK
    ]
    assert move_moves
    slide = move_moves[0]
    after_slide = GameEngine.apply_move(after_place, slide, trace_mode=True)
    return initial, after_slide, [place, slide]


@pytest.mark.parametrize("format_", ["typed", "python", "json"])
def test_current_records_avoid_legacy_normalization(format_: str) -> None:
    initial, expected, moves = _build_opening_placement_and_movement()
    if format_ == "typed":
        opening, actions = initial, moves
    else:
        opening = initial.model_dump(mode=format_, by_alias=True)
        actions = [m.model_dump(mode=format_, by_alias=True) for m in moves]
    before = deepcopy((opening, actions))
    reset_legacy_replay_stats()
    result = replay_with_legacy_fallback({"initial_state": opening, "moves": iter(actions)}, strict=True)
    assert (opening, actions) == before
    assert result.final_state == expected
    assert result.final_state is not None
    assert result.final_state.move_history[0] is not moves[0]
    assert not result.used_legacy
    assert result.warnings is None
    stats = get_legacy_replay_stats()
    assert stats["canonical_replays_total"] == stats["total_replays"] == 1
    assert stats["legacy_replays_total"] == stats["fallback_replays"] == 0


def test_opening_and_continuation_do_not_alias_the_result() -> None:
    initial, expected, moves = _build_opening_placement_and_movement()
    after_place = GameEngine.apply_move(initial, moves[0], trace_mode=True)
    empty = replay_with_legacy_fallback({"initial_state": after_place}, strict=True)
    assert empty.final_state == after_place
    assert empty.final_state is not None
    assert empty.final_state.board is not after_place.board
    assert empty.final_state.move_history[0] is not after_place.move_history[0]
    result = replay_with_legacy_fallback({"initial_state": after_place, "moves": moves[1:]}, strict=True)
    assert result.final_state == expected


def test_late_alias_in_iterator_keeps_the_played_prefix() -> None:
    initial, expected, moves = _build_opening_placement_and_movement()
    slide = moves[1].model_dump(mode="json")
    slide["type"] = "move_ring"
    reset_legacy_replay_stats()
    result = replay_with_legacy_fallback({"initial_state": initial, "moves": iter([moves[0], slide])}, strict=True)
    assert result.used_legacy
    assert result.warnings and not any("not available" in w for w in result.warnings)
    assert result.final_state is not None
    assert result.final_state.board == expected.board
    assert len(result.final_state.move_history) == 2
    stats = get_legacy_replay_stats()
    assert stats["legacy_replays_total"] == stats["total_replays"] == stats["fallback_replays"] == 1
    assert stats["canonical_replays_total"] == 0


@pytest.mark.parametrize("change", ["actor", "number", "offset", "conflict", "phase"])
def test_a_contradiction_cannot_be_retried_as_a_legacy_move(change: str) -> None:
    initial, _, moves = _build_opening_placement_and_movement()
    place = moves[0].model_dump(mode="json", by_alias=True)
    row = {"moveNumber": 0, "phase": "ring_placement", "player": 1, "moveType": "place_ring", "move": place}
    if change == "actor":
        # The old trace handler changed whose turn it was to match the payload.
        row["player"] = place["player"] = 2
    if change == "number":
        place["moveNumber"] = 5
    if change == "offset":
        row["moveNumber"] = 1
    if change == "conflict":
        row["move_number"] = 1
    if change == "phase":
        row["phase"] = "movement"
    reset_legacy_replay_stats()
    result = replay_with_legacy_fallback({"initial_state": initial, "moves": [row]}, schema_version=16)
    assert not result.success
    assert result.final_state is None
    assert get_legacy_replay_stats()["failed_replays"] == 1


@pytest.mark.parametrize("opening", [{"board": {}}, "damaged"])
def test_explicit_unreadable_opening_cannot_be_replaced_with_a_fresh_game(opening) -> None:
    result = replay_with_legacy_fallback({"initial_state": opening, "moves": []})
    assert not result.success
    assert result.final_state is None


@pytest.mark.parametrize("metadata", [{"board_type": "unknown"}, {"num_players": 7}])
def test_invalid_opening_metadata_is_not_a_default_game(metadata) -> None:
    assert not replay_with_legacy_fallback(metadata).success


def test_current_replay_checks_an_out_of_turn_departure_under_the_saved_rules() -> None:
    initial = create_initial_state(BoardType.SQUARE8, 3)
    initial.rules_options = {"departureProtocol": "play-on-v1"}
    resign = Move(id="leave", type=MoveType.RESIGN, player=2, moveNumber=1)
    result = replay_with_legacy_fallback({"initial_state": initial, "moves": [resign]}, strict=True)
    assert not result.used_legacy
    assert result.final_state is not None
    assert result.final_state.players[1].rings_in_hand == 0
    assert result.final_state.current_player == initial.current_player == 1


def test_current_replay_refuses_joined_edges_in_python() -> None:
    initial, _, moves = _build_opening_placement_and_movement()
    opening = initial.model_dump(mode="json", by_alias=True)
    opening["rulesOptions"] = {"boardEdges": "joined"}
    with pytest.raises(ValueError, match="joined edges"):
        replay_with_legacy_fallback({"initial_state": opening, "moves": moves}, strict=True)


def test_replay_uses_normalization_for_old_opening_names_only() -> None:
    initial, expected, moves = _build_opening_placement_and_movement()
    opening = initial.model_dump(mode="json", by_alias=True)
    opening["gameStatus"] = "in_progress"
    opening["currentPhase"] = "PLACEMENT"
    result = replay_with_legacy_fallback({"initial_state": opening, "moves": moves}, strict=True)
    assert result.used_legacy
    assert result.final_state == expected
    assert opening["gameStatus"] == "in_progress"
    assert opening["currentPhase"] == "PLACEMENT"


def test_mixed_legacy_and_enum_fields_keep_their_wire_values() -> None:
    from app.rules.legacy.state_normalization import infer_phase_from_moves, normalize_legacy_state

    initial, expected, moves = _build_opening_placement_and_movement()
    opening = initial.model_dump()
    opening["game_status"] = "in_progress"
    result = replay_with_legacy_fallback({"initial_state": opening, "moves": moves}, strict=True)
    assert result.used_legacy and result.final_state == expected

    history = [{"type": MoveType.PLACE_RING}]
    record = {"game_status": GameStatus.ACTIVE, "moveHistory": history}
    normalize_legacy_state(record)
    assert record["game_status"] == "active"
    assert history[0]["type"] == "place_ring"
    assert infer_phase_from_moves([{"type": MoveType.PLACE_RING}]) == "ring_placement"


def test_old_hex_geometry_is_not_counted_as_a_current_replay() -> None:
    initial = create_initial_state(BoardType.HEXAGONAL, 2).model_dump(mode="json", by_alias=True)
    initial["board"]["cells"] = [0] * 331
    record = {"initial_state": initial, "moves": []}
    assert requires_legacy_replay(record)
    assert replay_with_legacy_fallback(record, strict=True).used_legacy


def test_replay_with_legacy_fallback_replays_legacy_move_dicts_end_to_end() -> None:
    reset_legacy_replay_stats()
    _, expected_state, moves = _build_opening_placement_and_movement()
    place, slide = moves

    legacy_record = {
        "game_id": "legacy-dict-game",
        "board_type": "square8",
        "num_players": 2,
        "moves": [
            {
                "move_type": "place_ring",
                "player": place.player,
                "to_position": {"x": place.to.x, "y": place.to.y},
                "placement_count": place.placement_count,
            },
            {
                # Legacy alias move_ring + legacy field names from_position/to_position.
                "move_type": "move_ring",
                "player": slide.player,
                "from_position": {"x": slide.from_pos.x, "y": slide.from_pos.y},
                "to_position": {"x": slide.to.x, "y": slide.to.y},
            },
        ],
    }

    result = replay_with_legacy_fallback(legacy_record, schema_version=5, strict=True)
    assert result.success is True
    assert result.used_legacy is True
    assert result.final_state is not None
    assert set(result.final_state.board.stacks.keys()) == set(expected_state.board.stacks.keys())
    assert set(result.final_state.board.markers.keys()) == set(expected_state.board.markers.keys())
    assert result.final_state.current_player == expected_state.current_player
    assert result.final_state.current_phase == expected_state.current_phase

    stats = get_legacy_replay_stats()
    assert stats["legacy_replays_total"] == 1
    assert stats["legacy_by_reason"]["schema_v5"] == 1


def test_replay_with_legacy_fallback_accepts_move_objects_and_initial_state() -> None:
    initial, expected_state, moves = _build_opening_placement_and_movement()

    for initial_payload in (initial, initial.model_dump(mode="json")):
        record = {
            "game_id": "legacy-move-objects",
            "board_type": "square8",
            "num_players": 2,
            "initial_state": initial_payload,
            "moves": moves,
        }
        result = replay_with_legacy_fallback(record, schema_version=6, strict=True)
        assert result.success is True
        assert result.final_state is not None
        assert set(result.final_state.board.stacks.keys()) == set(expected_state.board.stacks.keys())
        assert result.final_state.current_phase == expected_state.current_phase


@pytest.mark.parametrize("ending", ["last_player", "different_winner", "abandoned", "elimination"])
def test_only_an_old_last_player_record_can_continue_after_an_ending(ending: str) -> None:
    initial, _, moves = _build_opening_placement_and_movement()
    ended = initial.model_copy(
        deep=True,
        update={
            "game_status": GameStatus.ABANDONED if ending == "abandoned" else GameStatus.COMPLETED,
            "current_phase": GamePhase.GAME_OVER,
            "winner": 2 if ending == "different_winner" else 1,
            "lps_consecutive_exclusive_player": 1,
            "lps_consecutive_exclusive_rounds": 3,
        },
    )
    if ending == "elimination":
        ended.players[0].eliminated_rings = ended.victory_threshold

    snapshot = deepcopy(ended)
    stopped = replay_with_legacy_fallback({"initial_state": ended, "moves": []}, strict=True)
    assert stopped.final_state == snapshot
    result = replay_with_legacy_fallback({"initial_state": ended, "moves": [moves[0]]})
    assert ended == snapshot
    if ending == "last_player":
        assert result.final_state is not None
        assert result.final_state.board == GameEngine.apply_move(initial, moves[0]).board
        assert result.final_state.current_phase == GamePhase.MOVEMENT
        # Historical row metadata describes the stored opening, not the
        # action's active phase after the compatibility rewind.
        row = {"moveNumber": 0, "phase": "game_over", "move": moves[0].model_dump(mode="json")}
        record = {"initial_state": ended, "moves": [row]}
        assert replay_with_legacy_fallback(record, strict=True).final_state == result.final_state
        row["phase"] = "ring_placement"
        assert not replay_with_legacy_fallback(record).success
    else:
        assert result.final_state is None
        assert "after the game ended" in (result.error_message or "")


def test_replay_with_legacy_fallback_handles_illegal_move() -> None:
    bad_record = {
        "game_id": "legacy-illegal",
        "board_type": "square8",
        "num_players": 2,
        "moves": [
            {
                "move_type": "move_stack",
                "player": 1,
                "from_position": {"x": 0, "y": 0},
                "to_position": {"x": 0, "y": 1},
            }
        ],
    }

    result = replay_with_legacy_fallback(bad_record, strict=False)
    assert result.success is False
    assert result.final_state is None
    assert result.used_legacy is True
    assert result.error_message is not None
    assert "new_game" not in result.error_message
    assert "ModuleNotFoundError" not in result.error_message

    with pytest.raises(ValueError, match="Game replay failed"):
        replay_with_legacy_fallback(bad_record, strict=True)


@pytest.mark.parametrize("key", ["type", "move_type", "moveType"])
def test_replay_accepts_legacy_aliases_under_each_record_key(key: str) -> None:
    initial, expected, moves = _build_opening_placement_and_movement()
    place, slide = [m.model_dump(mode="json", by_alias=True, exclude={"type"}) for m in moves]
    place[key] = MoveType.PLACE_RING
    slide[key] = "MOVE_RING"
    record = {"moves": [place, slide], "initial_state": initial}
    before = deepcopy(record)
    assert requires_legacy_replay(record)
    result = replay_with_legacy_fallback(record, strict=True)
    assert record == before
    assert result.final_state is not None
    assert result.final_state.board == expected.board
    assert result.final_state.current_phase == expected.current_phase


def test_nested_alias_can_agree_with_normalized_column_and_string_player() -> None:
    initial, expected, moves = _build_opening_placement_and_movement()
    slide = moves[1].model_dump(mode="json")
    slide.update(type="MOVE_RING", player=str(moves[1].player))
    row = {"moveType": "move_stack", "player": moves[1].player, "move": slide}
    record = {"initial_state": initial, "moves": [moves[0], row]}
    assert requires_legacy_replay(record)
    result = replay_with_legacy_fallback(record, strict=True)
    assert result.final_state is not None
    assert result.final_state.board == expected.board


def test_legacy_detection_accepts_typed_hex_initial_state() -> None:
    initial = create_initial_state(board_type=BoardType.HEX8, num_players=2)
    assert not requires_legacy_replay({"initial_state": initial}, board_type="hex8")
    assert requires_legacy_replay({"initial_state": {"board": {"cells": [0] * 331}}}, board_type="hexagonal")


@pytest.mark.parametrize(
    "bad", [None, {}, {"moveType": "unknown_action"}, {"type": "move_stack", "move_type": "place_ring"}]
)
def test_unreadable_move_never_yields_a_partial_success(bad: object) -> None:
    initial, _, moves = _build_opening_placement_and_movement()
    record = {"initial_state": initial, "moves": [moves[0], bad, moves[1]]}
    reset_legacy_replay_stats()
    result = replay_with_legacy_fallback(record)
    assert not result.success
    assert result.final_state is None
    assert "index 1" in (result.error_message or "")
    with pytest.raises(ValueError, match="index 1"):
        replay_with_legacy_fallback(record, strict=True)
    stats = get_legacy_replay_stats()
    assert stats["failed_replays"] == 2
    assert stats["legacy_replays_total"] == 0


@pytest.mark.parametrize("moves", ["", {}])
def test_invalid_move_container_is_not_an_empty_replay(moves: object) -> None:
    with pytest.raises(ValueError, match="sequence of moves"):
        replay_with_legacy_fallback({"moves": moves}, strict=True)


def test_move_iterator_and_integer_like_player_count_remain_usable() -> None:
    class Count:
        def __int__(self) -> int:
            return 2

    _, expected, moves = _build_opening_placement_and_movement()
    result = replay_with_legacy_fallback({"moves": iter(moves), "num_players": Count()}, strict=True)
    assert result.final_state is not None
    assert result.final_state.board == expected.board


@pytest.mark.parametrize("overrides", [{"moveType": "move_stack"}, {"player": 2}, {"move": None}])
def test_replay_rejects_inconsistent_move_records(overrides: dict[str, object]) -> None:
    initial, _, moves = _build_opening_placement_and_movement()
    row = {"moveType": "place_ring", "player": 1, "move": moves[0].model_dump(mode="json"), **overrides}
    record = {"initial_state": initial, "moves": [row]}
    with pytest.raises(ValueError, match="index 0"):
        replay_with_legacy_fallback(record, strict=True)
