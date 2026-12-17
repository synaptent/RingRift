"""Minimal Python loader for TS-generated rules parity fixtures (v1).

This test exercises the first slice of the TS→Python fixture pipeline:
- TS script: tests/scripts/generate_rules_parity_fixtures.ts
  - Produces JSON under tests/fixtures/rules-parity/v1/
  - For v1 we emit a single state-only fixture:
    - state_only.square8_2p.initial.json

- Python loader (this file):
  - Loads the state-only fixture.
  - Hydrates it into a Python GameState via app.models.
  - Runs a few basic invariants to confirm that the JSON shape produced by
    the TS shared engine can be losslessly mapped into Python models.

Once this round-trip is stable, we can extend the fixtures to include
state+action scenarios and assert full rules parity.
"""

import glob
import hashlib
import json
from pathlib import Path
import os
import sys
from datetime import datetime

import pytest

# Ensure app package is importable
sys.path.append(os.path.join(os.path.dirname(__file__), "../../"))

from fastapi.testclient import TestClient

from app.main import app
from app.models import (
    BoardType,
    GameState,
    Move,
)
from app.rules.default_engine import DefaultRulesEngine

BASE_DIR = os.path.dirname(__file__)

RULES_PARITY_BASE_DIR = os.path.join(
    BASE_DIR,
    "..",
    "..",
    "..",
    "tests",
    "fixtures",
    "rules-parity",
)

FIXTURE_REL_PATH = os.path.join(
    RULES_PARITY_BASE_DIR,
    "v1",
    "state_only.square8_2p.initial.json",
)

RULES_PARITY_V1_DIR = os.path.join(RULES_PARITY_BASE_DIR, "v1")
RULES_PARITY_V2_DIR = os.path.join(RULES_PARITY_BASE_DIR, "v2")


def _current_turn_input(filename: str) -> dict:
    """Bind raw historic inputs to processTurn instead of the old action adapter.

    The v1/v2 files and their original expectations remain unchanged. Jest
    checks the companion reference against the live TypeScript implementation.
    """
    path = Path(filename)
    raw = path.read_bytes()
    references = json.loads((Path(RULES_PARITY_BASE_DIR) / "turn-orchestrator.json").read_text())
    ref = references["historical"][f"{path.parent.name}/{path.name}"]
    assert hashlib.sha256(raw).hexdigest() == ref["sha256"], path.name
    data = json.loads(raw)
    steps = data.get("steps", [data])
    assert len(steps) == len(ref["steps"]) > 0
    for step, expected in zip(steps, ref["steps"], strict=True):
        assert not step.get("skip"), path.name
        step["expected"] = expected
    return data


def _assert_turn(state: GameState, expected: dict) -> None:
    assert state.current_phase.value == expected["currentPhase"]
    assert state.current_player == expected["currentPlayer"]
    assert state.game_status.value == expected["gameStatus"]
    assert state.winner == expected["winner"]
    assert state.must_move_from_stack_key == expected["mustMove"]
    chain = state.chain_capture_state
    assert (chain.current_position.to_key() if chain else None) == expected["chain"]
    assert state.pending_line_reward_elimination == expected["linePayment"]


def test_all_single_action_contracts_through_rules_http():
    """Full hash, phase, actor, outcome and obligations on the real response."""
    from fastapi.encoders import jsonable_encoder

    from app.rules.serialization import ContractVector

    base = Path(RULES_PARITY_BASE_DIR)
    inputs = base.parent / "contract-vectors" / "v2"
    refs = json.loads((base / "turn-orchestrator.json").read_text())["contracts"]
    assert sorted(refs) == sorted(f.name for f in inputs.glob("*.vectors.json"))
    client = TestClient(app)
    checked = 0
    for name, source in refs.items():
        raw = (inputs / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == source["sha256"], name
        vectors = [v for v in json.loads(raw)["vectors"] if v["input"].get("move")]
        assert sorted(v["id"] for v in vectors) == sorted(source["actions"])
        for vector in vectors:
            record = ContractVector(vector)
            ref = source["actions"][record.id]
            assert ref["tsValid"], record.id
            response = client.post("/rules/evaluate_move", json=jsonable_encoder({
                "game_state": record.input_state,
                "move": record.input_move,
            }, by_alias=True))
            assert response.status_code == 200, record.id
            body = response.json()
            assert body["valid"], record.id
            expected = ref["tsNext"]
            assert body["state_hash"] == expected["stateHash"], record.id
            assert body["s_invariant"] == expected["S"], record.id
            _assert_turn(GameState(**body["next_state"]), expected)
            checked += 1
    assert checked >= 159


def _convert_ts_state_to_python(state_dict: dict) -> dict:
    """Convert TS GameState JSON to Python representation.

    TS and Python have different ring array conventions:
      - TS: rings array is [top to bottom], rings[0] is controlling
      - Python: rings array is [bottom to top], rings[-1] is controlling

    This function reverses the rings array in each stack to match
    Python's internal representation.
    """
    import copy
    result = copy.deepcopy(state_dict)

    # Handle stacks in board.stacks (may be dict keyed by "x,y")
    board = result.get("board", {})
    stacks = board.get("stacks", {})

    if isinstance(stacks, dict):
        for _key, stack in stacks.items():
            if isinstance(stack, dict) and "rings" in stack:
                stack["rings"] = list(reversed(stack["rings"]))

    return result


@pytest.mark.skipif(
    not os.path.exists(FIXTURE_REL_PATH),
    reason=(
        "TS rules-parity fixtures not found. Run "
        "`npx ts-node tests/scripts/generate_rules_parity_fixtures.ts` "
        "from the TypeScript project root to generate them first."
    ),
)
def test_load_ts_initial_state_fixture() -> None:
    """Load the TS-generated initial GameState and hydrate into Python.

    This does *not* yet assert deep rules parity; it simply proves that the
    JSON emitted by the shared TS engine can be parsed into our Python
    GameState model without loss of structure, and that basic invariants
    hold (boardType, players, initial phase/status, etc.).
    """

    fixture_path = os.path.abspath(FIXTURE_REL_PATH)
    with open(fixture_path, encoding="utf-8") as f:
        payload = json.load(f)

    assert payload["boardType"] == "square8"
    state_dict = payload["state"]

    # Pydantic will handle alias-based field mapping (createdAt → created_at,
    # etc.) thanks to populate_by_name=True in the models.
    # Convert TS ring array format to Python format
    state = GameState(**_convert_ts_state_to_python(state_dict))

    # Basic invariants
    assert state.board_type == BoardType.SQUARE8
    assert state.max_players == 2
    assert len(state.players) == 2
    assert state.current_phase.name.lower() == "ring_placement"
    assert state.game_status.name.lower() in {"waiting", "active"}

    # Sanity check on timestamps – they should be parseable datetimes.
    assert isinstance(state.created_at, datetime)
    assert isinstance(state.last_move_at, datetime)


def _iter_state_action_fixtures() -> list[str]:
    """Discover TS-generated state+action fixtures across all versions."""
    patterns = [
        os.path.join(RULES_PARITY_V1_DIR, "state_action.*.json"),
        os.path.join(RULES_PARITY_V2_DIR, "state_action.*.json"),
    ]
    paths: list[str] = []
    for pattern in patterns:
        paths.extend(glob.glob(pattern))
    return sorted(paths)


@pytest.mark.parametrize("fixture_path", _iter_state_action_fixtures())
def test_state_action_parity(fixture_path: str) -> None:
    """
    Load TS-generated state+action fixtures and verify Python parity.

    For each fixture:
    1. Hydrate GameState and Move.
    2. Validate move using DefaultRulesEngine.
    3. Assert validation matches expected.tsValid.
    4. If valid, apply move and assert outcome parity (stateHash, S-invariant).
    """
    payload = _current_turn_input(fixture_path)

    state_dict = payload["state"]
    move_dict = payload["move"]
    expected = payload["expected"]

    state = GameState(**_convert_ts_state_to_python(state_dict))
    move = Move(**move_dict)

    engine = DefaultRulesEngine()
    python_valid = engine.validate_move(state, move)

    ts_valid = expected["tsValid"]
    assert python_valid == ts_valid, (
        f"Validation mismatch in {os.path.basename(fixture_path)}: "
        f"TS={ts_valid}, Python={python_valid}"
    )

    # If valid, verify outcome parity
    if ts_valid:
        from app.board_manager import BoardManager
        from app.game_engine import GameEngine

        ts_next = expected["tsNext"]
        next_state = GameEngine.apply_move(state, move)
        _assert_turn(next_state, ts_next)
        assert BoardManager.hash_game_state(next_state) == ts_next["stateHash"], fixture_path
        assert BoardManager.compute_progress_snapshot(next_state).S == ts_next["S"], fixture_path


@pytest.mark.parametrize("fixture_path", _iter_state_action_fixtures())
def test_state_action_http_parity(fixture_path: str) -> None:
    """
    For each TS-generated state+action fixture, call the FastAPI
    /rules/evaluate_move endpoint and verify:

      1. Python 'valid' matches expected.tsValid.
      2. When tsValid and tsNext are provided, state_hash and
         s_invariant match the TS snapshot.
    """
    client = TestClient(app)

    payload = _current_turn_input(fixture_path)

    state_dict = payload["state"]
    move_dict = payload["move"]
    expected = payload["expected"]

    ts_valid = expected["tsValid"]

    # Convert TS ring array format to Python format before sending to API
    converted_state = _convert_ts_state_to_python(state_dict)

    response = client.post(
        "/rules/evaluate_move",
        json={
            "game_state": converted_state,
            "move": move_dict,
        },
    )
    assert response.status_code == 200

    body = response.json()
    py_valid = body["valid"]
    assert py_valid == ts_valid, (
        f"HTTP /rules/evaluate_move valid mismatch in "
        f"{os.path.basename(fixture_path)}: "
        f"TS={ts_valid}, Python={py_valid}"
    )

    if not ts_valid:
        # Invalid moves should not produce a next_state.
        assert body.get("next_state") is None
        return

    # When TS considered the move valid, the Python endpoint must return
    # a next_state and, when available, state_hash and S-invariant that
    # match the TS expectations encoded in the fixture.
    assert body.get("next_state") is not None

    ts_next = expected["tsNext"]
    _assert_turn(GameState(**body["next_state"]), ts_next)
    assert body["state_hash"] == ts_next["stateHash"], fixture_path
    assert body["s_invariant"] == ts_next["S"], fixture_path


def _iter_trace_fixtures() -> list[str]:
    """
    Discover TS-generated trace fixtures under all parity directories.

    By convention, trace fixtures are named `trace.*.json`, for example:
      - trace.square8_2p.line_reward.option1.json
      - trace.square8_2p.territory_region.basic.json
    """
    patterns = [
        os.path.join(RULES_PARITY_V1_DIR, "trace.*.json"),
        os.path.join(RULES_PARITY_V2_DIR, "trace.*.json"),
    ]
    paths: list[str] = []
    for pattern in patterns:
        paths.extend(glob.glob(pattern))
    return sorted(paths)


@pytest.mark.skipif(
    len(_iter_trace_fixtures()) == 0,
    reason=(
        "TS rules-parity trace fixtures not found. Once available, run "
        "`npx ts-node tests/scripts/generate_rules_parity_fixtures.ts` "
        "from the TypeScript project root to generate them."
    ),
)
def test_replay_ts_trace_fixtures_and_assert_python_state_parity() -> None:
    """
    Replay TS-generated trace fixtures step-by-step through the Python engine
    and assert that Python's GameState snapshots match the TS ground truth
    encoded in the fixture at each checkpoint.

    Fixture expectations:

      {
        "boardType": "square8" | "square19" | "hexagonal",
        "initialState": { ... TS GameState JSON ... },
        "steps": [
          {
            "label": "optional-descriptor",
            "move": { ... canonical Move JSON ... },
            "expected": {
              "tsValid": true | false,            // optional
              "tsStateHash": "hash",             // optional
              "tsS": 42                           // optional S-invariant
            },
            "stateHash": "hash-after-step",       // optional TS hash
            "sInvariant": 42                      // optional TS S-invariant
          },
          ...
        ]
      }

    The Python test does *not* attempt to re-derive PlayerChoice decisions; it
    treats every Move in the fixture as authoritative and only checks that,
    after applying the same Move sequence, Python's board hash and S-invariant
    match the TS ones when provided.
    """
    from app.board_manager import BoardManager
    from app.game_engine import GameEngine

    trace_paths = _iter_trace_fixtures()
    if not trace_paths:
        pytest.skip("No TS trace fixtures available yet")

    engine = DefaultRulesEngine()

    for path in trace_paths:
        fixture_path = os.path.abspath(path)
        payload = _current_turn_input(fixture_path)

        board_type = payload.get("boardType")
        initial_state_dict = payload["initialState"]
        steps = payload.get("steps", [])

        state = GameState(**_convert_ts_state_to_python(initial_state_dict))

        # Light sanity check that fixture boardType matches Python state.
        if board_type is not None:
            assert state.board_type.value == board_type

        for idx, step in enumerate(steps):

            move_dict = step["move"]
            expected = step.get("expected", {}) or {}

            move = Move(**move_dict)

            # If the fixture advertises TS validator verdicts, ensure our
            # DefaultRulesEngine agrees before applying the move.
            if "tsValid" in expected:
                python_valid = engine.validate_move(state, move)
                assert (
                    python_valid == expected["tsValid"]
                ), (
                    "validate_move mismatch at step "
                    f"{idx} in {os.path.basename(path)}"
                )
                # Skip applying invalid moves - they shouldn't mutate state
                if not expected["tsValid"]:
                    continue

            state = GameEngine.apply_move(state, move)
            ts_next = expected["tsNext"]
            _assert_turn(state, ts_next)
            assert BoardManager.hash_game_state(state) == ts_next["stateHash"], (path, idx)
            assert BoardManager.compute_progress_snapshot(state).S == ts_next["S"], (path, idx)


@pytest.mark.skipif(
    len(_iter_trace_fixtures()) == 0,
    reason=(
        "TS rules-parity trace fixtures not found. Once available, run "
        "`npx ts-node tests/scripts/generate_rules_parity_fixtures.ts` "
        "from the TypeScript project root to generate them."
    ),
)
def test_default_engine_matches_game_engine_when_replaying_ts_traces() -> None:
    """Replay TS trace fixtures through both engines and assert lockstep.

    This complements
    ``test_replay_ts_trace_fixtures_and_assert_python_state_parity`` by
    checking that DefaultRulesEngine.apply_move stays in full-state
    lockstep with GameEngine.apply_move for every Move in the TS-generated
    traces (captures, lines, territory, etc.).
    """
    from app.game_engine import GameEngine

    trace_paths = _iter_trace_fixtures()
    if not trace_paths:
        pytest.skip("No TS trace fixtures available yet")

    engine = DefaultRulesEngine()

    for path in trace_paths:
        fixture_path = os.path.abspath(path)
        payload = _current_turn_input(fixture_path)

        initial_state_dict = payload["initialState"]
        steps = payload.get("steps", [])

        converted_state = _convert_ts_state_to_python(initial_state_dict)
        engine_state = GameState(**converted_state)
        rules_state = GameState(**converted_state)

        for idx, step in enumerate(steps):

            # Skip steps with expected tsValid: false (invalid moves)
            expected = step.get("expected", {}) or {}
            if expected.get("tsValid") is False:
                continue

            move_dict = step["move"]
            move = Move(**move_dict)

            next_via_engine = GameEngine.apply_move(engine_state, move)
            next_via_rules = engine.apply_move(rules_state, move)

            # Board-level equivalence
            assert (
                next_via_rules.board.stacks
                == next_via_engine.board.stacks
            ), (
                "board.stacks mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )
            assert (
                next_via_rules.board.markers
                == next_via_engine.board.markers
            ), (
                "board.markers mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )
            assert (
                next_via_rules.board.collapsed_spaces
                == next_via_engine.board.collapsed_spaces
            ), (
                "board.collapsed_spaces mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )
            assert (
                next_via_rules.board.eliminated_rings
                == next_via_engine.board.eliminated_rings
            ), (
                "board.eliminated_rings mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )

            # Player metadata equivalence
            assert (
                next_via_rules.players == next_via_engine.players
            ), f"players mismatch at step {idx} in {os.path.basename(path)}"

            # Turn/phase/victory bookkeeping and capture bookkeeping should
            # also stay aligned.
            assert (
                next_via_rules.current_player
                == next_via_engine.current_player
            ), (
                "current_player mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )
            assert (
                next_via_rules.current_phase
                == next_via_engine.current_phase
            ), (
                "current_phase mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )
            assert (
                next_via_rules.game_status
                == next_via_engine.game_status
            ), (
                "game_status mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )
            assert (
                next_via_rules.chain_capture_state
                == next_via_engine.chain_capture_state
            ), (
                "chain_capture_state mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )
            assert (
                next_via_rules.must_move_from_stack_key
                == next_via_engine.must_move_from_stack_key
            ), (
                "must_move_from_stack_key mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )

            engine_state = next_via_engine
            rules_state = next_via_rules


@pytest.mark.skipif(
    len(_iter_trace_fixtures()) == 0,
    reason=(
        "TS rules-parity trace fixtures not found. Once available, run "
        "`npx ts-node tests/scripts/generate_rules_parity_fixtures.ts` "
        "from the TypeScript project root to generate them."
    ),
)
def test_default_engine_mutator_first_matches_game_engine_on_ts_traces() -> None:
    """Replay TS trace fixtures with mutator-first mode enabled.

    This test ensures that when DefaultRulesEngine is constructed with
    ``mutator_first=True``, its internal mutator-driven orchestration path
    stays in full-state lockstep with ``GameEngine.apply_move`` for every
    step in the TS-generated traces. Any divergence in the mutator-first
    path will surface as a RuntimeError inside
    ``DefaultRulesEngine.apply_move``.
    """
    from app.game_engine import GameEngine

    trace_paths = _iter_trace_fixtures()
    if not trace_paths:
        pytest.skip("No TS trace fixtures available yet")

    engine = DefaultRulesEngine(mutator_first=True)

    for path in trace_paths:
        fixture_path = os.path.abspath(path)
        payload = _current_turn_input(fixture_path)

        initial_state_dict = payload["initialState"]
        steps = payload.get("steps", [])

        converted_state = _convert_ts_state_to_python(initial_state_dict)
        engine_state = GameState(**converted_state)
        rules_state = GameState(**converted_state)

        for idx, step in enumerate(steps):

            # Skip steps with expected tsValid: false (invalid moves)
            expected = step.get("expected", {}) or {}
            if expected.get("tsValid") is False:
                continue

            move_dict = step["move"]
            move = Move(**move_dict)

            next_via_engine = GameEngine.apply_move(engine_state, move)
            next_via_rules = engine.apply_move(rules_state, move)

            # The mutator-first path is exercised inside engine.apply_move;
            # here we still assert that the returned states match the
            # canonical engine result for diagnosability.
            assert (
                next_via_rules.board.stacks
                == next_via_engine.board.stacks
            ), (
                "board.stacks mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )
            assert (
                next_via_rules.board.markers
                == next_via_engine.board.markers
            ), (
                "board.markers mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )
            assert (
                next_via_rules.board.collapsed_spaces
                == next_via_engine.board.collapsed_spaces
            ), (
                "board.collapsed_spaces mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )
            assert (
                next_via_rules.board.eliminated_rings
                == next_via_engine.board.eliminated_rings
            ), (
                "board.eliminated_rings mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )

            assert (
                next_via_rules.players == next_via_engine.players
            ), f"players mismatch at step {idx} in {os.path.basename(path)}"

            assert (
                next_via_rules.current_player
                == next_via_engine.current_player
            ), (
                "current_player mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )
            assert (
                next_via_rules.current_phase
                == next_via_engine.current_phase
            ), (
                "current_phase mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )
            assert (
                next_via_rules.game_status
                == next_via_engine.game_status
            ), (
                "game_status mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )
            assert (
                next_via_rules.chain_capture_state
                == next_via_engine.chain_capture_state
            ), (
                "chain_capture_state mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )
            assert (
                next_via_rules.must_move_from_stack_key
                == next_via_engine.must_move_from_stack_key
            ), (
                "must_move_from_stack_key mismatch at step "
                f"{idx} in {os.path.basename(path)}"
            )

            engine_state = next_via_engine
            rules_state = next_via_rules
