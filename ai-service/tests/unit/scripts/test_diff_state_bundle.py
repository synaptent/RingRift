import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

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
from scripts.diff_state_bundle import diff_state_from_bundle, main, structural_diff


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


def _make_valid_bundle() -> dict:
    ts = serialize_game_state(create_initial_state())
    ts["board"]["stacks"]["1,2"] = {
        "stackHeight": 3,
        "controllingPlayer": 1,
        "capHeight": 1,
        "rings": [1, 2, 2],
    }
    py = deepcopy(ts)
    py["board"]["stacks"]["1,2"]["rings"].reverse()
    return {
        "db_path": "data/games/test.db",
        "game_id": "game-1",
        "diverged_at": 3,
        "mismatch_kinds": ["hash"],
        "mismatch_context": None,
        "ts_k_values": [2, 3],
        "view_mode": "post_move",
        "python_ring_order": "bottom_first",
        "python_states": {"3": py},
        "ts_states": {"3": ts},
        "ts_event_metadata": {
            "3": {"event_kind": "move", "db_move_index": 2, "view": "post_move"}
        },
    }


def test_diff_state_from_bundle_handles_null_python_ring_order(tmp_path: Path, capsys) -> None:
    """Explicit null python_ring_order should fall back to legacy bottom_first instead of crashing."""
    bundle = _make_valid_bundle()
    bundle["python_ring_order"] = None
    bundle_path = tmp_path / "null_order.state_bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

    diff_state_from_bundle(bundle_path)
    out = capsys.readouterr().out
    assert "structural_diff=False" in out
    assert "reason=no structural differences" in out


def test_diff_state_from_bundle_rejects_malformed_bundle_fields(tmp_path: Path) -> None:
    """Malformed JSON shapes, booleans as step indices, and non-dict states must raise ValueError."""
    # Non-dict JSON root
    root_list = tmp_path / "root_list.json"
    root_list.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        diff_state_from_bundle(root_list)

    # Boolean diverged_at must not coerce to 1
    bool_div = _make_valid_bundle()
    bool_div["diverged_at"] = True
    bool_div_path = tmp_path / "bool_div.json"
    bool_div_path.write_text(json.dumps(bool_div), encoding="utf-8")
    with pytest.raises(ValueError, match="diverged_at"):
        diff_state_from_bundle(bool_div_path)

    # Boolean ts_k_values entry when diverged_at is None
    bool_k = _make_valid_bundle()
    bool_k["diverged_at"] = None
    bool_k["ts_k_values"] = [True]
    bool_k_path = tmp_path / "bool_k.json"
    bool_k_path.write_text(json.dumps(bool_k), encoding="utf-8")
    with pytest.raises(ValueError, match="ts_k_values"):
        diff_state_from_bundle(bool_k_path)

    # Non-dict python_states
    bad_states = _make_valid_bundle()
    bad_states["python_states"] = ["not-a-dict"]
    bad_states_path = tmp_path / "bad_states.json"
    bad_states_path.write_text(json.dumps(bad_states), encoding="utf-8")
    with pytest.raises(ValueError, match="python_states"):
        diff_state_from_bundle(bad_states_path)

    # Non-dict ts_event_metadata entry
    bad_meta = _make_valid_bundle()
    bad_meta["ts_event_metadata"] = {"3": "corrupt-entry"}
    bad_meta_path = tmp_path / "bad_meta.json"
    bad_meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="ts_event_metadata"):
        diff_state_from_bundle(bad_meta_path)

    # Directory path must raise ValueError instead of IsADirectoryError
    with pytest.raises(ValueError, match="not a file"):
        diff_state_from_bundle(tmp_path)


def test_diff_state_bundle_cli_clean_errors_and_success(tmp_path: Path) -> None:
    """CLI exits cleanly with code 2 on directory or corrupt bundle and code 0 on valid bundle."""
    bundle_path = tmp_path / "ok.state_bundle.json"
    bundle_path.write_text(json.dumps(_make_valid_bundle()), encoding="utf-8")

    # In-process main() with argv works and returns 0 on valid bundle.
    assert main(["--bundle", str(bundle_path)]) == 0

    # Directory path fails cleanly with exit code 2 (no raw IsADirectoryError traceback).
    with pytest.raises(SystemExit) as dir_exc:
        main(["--bundle", str(tmp_path)])
    assert dir_exc.value.code == 2

    # Real subprocess check on corrupt JSON emits clean stderr without traceback.
    corrupt_path = tmp_path / "corrupt.state_bundle.json"
    corrupt_path.write_text("{not json", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "scripts/diff_state_bundle.py", "--bundle", str(corrupt_path)],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert "Invalid JSON" in proc.stderr


@pytest.mark.parametrize(
    ("mutator_name", "expected_fragment"),
    [
        ("player_not_dict", "players"),
        ("player_missing_field", "ringsInHand"),
        ("player_str_number", "playerNumber"),
        ("player_bool_number", "playerNumber"),
        ("stack_not_dict", "board.stacks"),
        ("stack_missing_field", "capHeight"),
        ("stack_non_list_rings", "rings"),
        ("marker_not_dict", "board.markers"),
        ("marker_missing_player", "player"),
    ],
)
def test_diff_state_from_bundle_rejects_malformed_nested_state_entries(
    tmp_path: Path, mutator_name: str, expected_fragment: str
) -> None:
    """Malformed nested players/stacks/markers raise ValueError and exit 2 cleanly via CLI."""
    bundle = _make_valid_bundle()
    py_state = bundle["python_states"]["3"]
    if mutator_name == "player_not_dict":
        py_state["players"] = ["bad-player"]
    elif mutator_name == "player_missing_field":
        del py_state["players"][0]["ringsInHand"]
    elif mutator_name == "player_str_number":
        py_state["players"][0]["playerNumber"] = "1"
    elif mutator_name == "player_bool_number":
        py_state["players"][0]["playerNumber"] = True
    elif mutator_name == "stack_not_dict":
        py_state["board"]["stacks"]["1,2"] = "corrupt-stack"
    elif mutator_name == "stack_missing_field":
        del py_state["board"]["stacks"]["1,2"]["capHeight"]
    elif mutator_name == "stack_non_list_rings":
        py_state["board"]["stacks"]["1,2"]["rings"] = "12"
    elif mutator_name == "marker_not_dict":
        py_state["board"]["markers"]["0,0"] = "corrupt-marker"
    elif mutator_name == "marker_missing_player":
        py_state["board"]["markers"]["0,0"] = {}

    bundle_path = tmp_path / f"{mutator_name}.state_bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

    with pytest.raises(ValueError, match=expected_fragment):
        diff_state_from_bundle(bundle_path)

    with pytest.raises(SystemExit) as exc:
        main(["--bundle", str(bundle_path)])
    assert exc.value.code == 2

