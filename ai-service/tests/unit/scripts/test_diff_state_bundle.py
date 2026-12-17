from copy import deepcopy

import pytest

from app.models import Move, MoveType, Position, RingStack
from app.rules.serialization import (
    deserialize_move,
    deserialize_stack,
    serialize_game_state,
    serialize_move,
    serialize_stack,
)
from app.training.initial_state import create_initial_state
from scripts.diff_state_bundle import structural_diff


def test_asymmetric_stack_round_trips_in_contract_order():
    stack = RingStack(position=Position(x=1, y=2), rings=[2, 1, 1], stackHeight=3, capHeight=2, controllingPlayer=1)
    serialized = serialize_stack(stack)
    assert serialized["rings"] == [1, 1, 2]
    assert deserialize_stack(serialized) == stack


def test_optional_destination_and_recovery_metadata_round_trip():
    step = Move(
        id="bookkeeping",
        player=1,
        type=MoveType.NO_MOVEMENT_ACTION,
        moveNumber=1,
        phase="movement",
        thinkTime=0,
        timestamp=None,
    )
    assert "to" not in serialize_move(step)
    restored = deserialize_move({**serialize_move(step), "to": None})
    assert restored.to is None and restored.phase == step.phase
    recovery = step.model_copy(
        update={
            "type": MoveType.RECOVERY_SLIDE,
            "recovery_option": 2,
            "collapse_positions": (Position(x=2, y=1),),
            "extraction_stacks": ("0,1",),
            "line_index": 1,
        }
    )
    result = deserialize_move(serialize_move(recovery))
    assert result.recovery_option == 2 and result.extraction_stacks == ("0,1",)
    assert result.collapse_positions == recovery.collapse_positions and result.line_index == 1


def test_legacy_and_new_bundles_detect_buried_rings_and_markers():
    ts = serialize_game_state(create_initial_state())
    ts["board"]["stacks"]["1,2"] = {"stackHeight": 3, "controllingPlayer": 1, "capHeight": 1, "rings": [1, 2, 2]}
    py = deepcopy(ts)
    assert not structural_diff(py, ts)[0]
    py["board"]["stacks"]["1,2"]["rings"].reverse()
    assert not structural_diff(py, ts, python_ring_order="bottom_first")[0]
    py["board"]["stacks"]["1,2"]["rings"][0] = 1
    py["board"]["markers"]["0,0"] = {"player": 2}
    diff, reason = structural_diff(py, ts, python_ring_order="bottom_first")
    assert diff and "stacks" in reason and "markers" in reason
    with pytest.raises(ValueError, match="order"):
        structural_diff(py, ts, python_ring_order="other")
