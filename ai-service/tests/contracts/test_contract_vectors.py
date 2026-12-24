"""
Contract Test Vector Runner for Python Rules Engine

This module runs the canonical test vectors from
tests/fixtures/contract-vectors/v2/ against the Python rules engine
to validate cross-language parity with TypeScript.

Test vectors are JSON files that define:
- Input state + move
- Expected output state assertions

The runner:
1. Loads test vectors from the shared fixtures directory
2. Deserializes input state into Python GameState
3. Applies the move using GameEngine.apply_move()
4. Validates output against assertions

Usage:
    pytest ai-service/tests/contracts/test_contract_vectors.py -v
"""

import json
from pathlib import Path
from typing import Any, Optional

import pytest

from app.game_engine import GameEngine
from app.models import GamePhase, MoveType
from app.rules.serialization import (
    TestVector,
    TestVectorBundle,
    compute_collapsed_count,
    compute_marker_count,
    compute_s_invariant,
    compute_stack_count,
)

# ============================================================================
# Test vector loading
# ============================================================================

# Path to shared test vectors (relative to project root)
VECTORS_DIR = (
    Path(__file__).parent.parent.parent.parent
    / "tests"
    / "fixtures"
    / "contract-vectors"
    / "v2"
)

# Legacy category list (retained for documentation; loader now glob-scans
# all bundles under VECTORS_DIR).
VECTOR_CATEGORIES = [
    "placement",
    "movement",
    "capture",
    "line_detection",
    "territory",
    "chain_capture",
    # Orchestrator-driven territory processing (region + self-elimination)
    # uses its own bundle/category in v2 vectors.
    "territory_processing",
]


def load_vector_file(category: str) -> TestVectorBundle | None:
    """Load test vectors for a specific category (legacy helper)."""
    filepath = VECTORS_DIR / f"{category}.vectors.json"
    if not filepath.exists():
        return None

    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    return TestVectorBundle(data)


def load_all_vectors() -> list[TestVector]:
    """Load all test vectors from all v2 bundles.

    Rather than relying on a hard-coded category list, this loader now
    discovers all `*.vectors.json` files under VECTORS_DIR. This ensures
    that newly added v2 bundles (e.g. chain_capture_long_tail,
    forced_elimination, territory_line_endgame, hex_edge_cases) are
    automatically included in Python contract tests without requiring
    manual updates to VECTOR_CATEGORIES.
    """
    all_vectors: list[TestVector] = []

    if not VECTORS_DIR.exists():
        return all_vectors

    for bundle_path in sorted(VECTORS_DIR.glob("*.vectors.json")):
        with bundle_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        bundle = TestVectorBundle(data)
        all_vectors.extend(bundle.vectors)

    return all_vectors


def get_vector_ids() -> list[str]:
    """Get all vector IDs for parametrization."""
    vectors = load_all_vectors()
    return [v.id for v in vectors]


def _vector_skip_reason(vector: TestVector) -> str | None:
    """Return the documented reason a vector is excluded from this harness."""
    if vector.skip:
        return vector.skip

    if "multi_phase" in vector.tags and "explicit_payment" not in vector.tags:
        return "requires orchestrator execution (multi_phase)"

    skip_tags = [tag for tag in vector.tags if tag.startswith("skip:")]
    if skip_tags:
        return skip_tags[0]


    return None


def get_runnable_vector_ids() -> list[str]:
    """Get only the vector IDs this single-move harness can execute."""
    return [
        vector.id
        for vector in load_all_vectors()
        if _vector_skip_reason(vector) is None
    ]


def get_vector_by_id(vector_id: str) -> TestVector | None:
    """Get a specific vector by ID."""
    vectors = load_all_vectors()
    for v in vectors:
        if v.id == vector_id:
            return v
    return None


# ============================================================================
# Assertion validation
# ============================================================================


class ValidationResult:
    """Result of validating a test vector."""

    def __init__(self, vector_id: str):
        self.vector_id = vector_id
        self.passed = True
        self.failures: list[str] = []
        self.warnings: list[str] = []

    def add_failure(self, message: str) -> None:
        """Add a failure message."""
        self.passed = False
        self.failures.append(message)

    def add_warning(self, message: str) -> None:
        """Add a warning message."""
        self.warnings.append(message)

    def __str__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        result = f"[{status}] {self.vector_id}"
        if self.failures:
            result += "\n  Failures:"
            for f in self.failures:
                result += f"\n    - {f}"
        if self.warnings:
            result += "\n  Warnings:"
            for w in self.warnings:
                result += f"\n    - {w}"
        return result


def validate_assertions(
    vector: TestVector,
    result_state: Any,
    initial_s: int,
) -> ValidationResult:
    """Validate test vector assertions against the result state.

    Args:
        vector: The test vector with assertions
        result_state: The GameState after applying the move
        initial_s: The S-invariant value before the move

    Returns:
        ValidationResult with pass/fail status and details
    """
    validation = ValidationResult(vector.id)
    assertions = vector.assertions

    # Current player assertion
    if assertions.current_player is not None:
        actual = result_state.current_player
        expected = assertions.current_player
        if actual != expected:
            validation.add_failure(
                f"currentPlayer: expected {expected}, got {actual}"
            )

    # Current phase assertion
    if assertions.current_phase is not None:
        actual = result_state.current_phase.value
        expected = assertions.current_phase
        if actual != expected:
            validation.add_failure(
                f"currentPhase: expected '{expected}', got '{actual}'"
            )

    # Game status assertion
    if assertions.game_status is not None:
        # Python now uses "completed" as canonical terminal status,
        # matching TS contracts.
        actual = result_state.game_status.value
        expected = assertions.game_status
        if actual != expected:
            validation.add_failure(
                f"gameStatus: expected '{expected}', got '{actual}'"
            )

    if assertions.check_winner and result_state.winner != assertions.victory_winner:
        validation.add_failure(
            f"victoryWinner: expected {assertions.victory_winner}, got {result_state.winner}"
        )

    seats = {p.player_number: p for p in result_state.players}
    for (number, suffix, field), expected in assertions.player_counters.items():
        actual = getattr(seats.get(number), field, "missing seat")
        if actual != expected:
            validation.add_failure(f"player{number}{suffix}: expected {expected}, got {actual}")

    if assertions.s_invariant_value is not None:
        actual = compute_s_invariant(result_state)
        if actual != assertions.s_invariant_value:
            validation.add_failure(f"sInvariantValue: expected {assertions.s_invariant_value}, got {actual}")

    # Stack count assertion
    if assertions.stack_count is not None:
        actual = compute_stack_count(result_state)
        expected = assertions.stack_count
        if actual != expected:
            validation.add_failure(
                f"stackCount: expected {expected}, got {actual}"
            )

    # Marker count assertion
    if assertions.marker_count is not None:
        actual = compute_marker_count(result_state)
        expected = assertions.marker_count
        if actual != expected:
            validation.add_failure(
                f"markerCount: expected {expected}, got {actual}"
            )

    # Collapsed count assertion
    if assertions.collapsed_count is not None:
        actual = compute_collapsed_count(result_state)
        expected = assertions.collapsed_count
        if actual != expected:
            validation.add_failure(
                f"collapsedCount: expected {expected}, got {actual}"
            )

    # S-invariant delta assertion
    if assertions.s_invariant_delta is not None:
        final_s = compute_s_invariant(result_state)
        actual_delta = final_s - initial_s
        expected = assertions.s_invariant_delta
        if actual_delta != expected:
            validation.add_failure(
                f"sInvariantDelta: expected {expected}, "
                f"got {actual_delta} (S: {initial_s} -> {final_s})"
            )

    return validation


# ============================================================================
# Test execution
# ============================================================================


def complete_turn_phases(state):
    """Complete automatic turn phases after applying a move.

    Mirrors the TS TurnOrchestrator behavior where the orchestrator auto-advances
    through phases that have no interactive options (line_processing,
    territory_processing) by synthesizing and applying NO_LINE_ACTION and
    NO_TERRITORY_ACTION bookkeeping moves.

    This is a HOST-level helper function that completes a turn, mirroring
    TypeScript's behavior. The core GameEngine.apply_move correctly stops
    at phase boundaries; turn completion is the host's responsibility.

    Args:
        state: The GameState after applying a move

    Returns:
        The final GameState after completing automatic phases
    """
    from app.game_engine import GameEngine, PhaseRequirementType

    MAX_ITERATIONS = 20
    iterations = 0

    while iterations < MAX_ITERATIONS:
        iterations += 1

        # Exit if game is not active
        status_value = (
            state.game_status.value
            if hasattr(state.game_status, "value")
            else str(state.game_status)
        )
        if status_value != "active":
            break

        # Check if there's a phase requirement for the current player
        requirement = GameEngine.get_phase_requirement(
            state, state.current_player
        )

        if requirement is None:
            # Interactive moves exist, stop auto-advancing
            break

        # Only auto-inject for line and territory no-action phases
        # These are the phases where TS auto-advances during replay
        if requirement.type == PhaseRequirementType.NO_LINE_ACTION_REQUIRED or requirement.type == PhaseRequirementType.NO_TERRITORY_ACTION_REQUIRED:
            bookkeeping = GameEngine.synthesize_bookkeeping_move(
                requirement, state
            )
            state = GameEngine.apply_move(state, bookkeeping, trace_mode=True)
        else:
            # Other requirements (NO_PLACEMENT, NO_MOVEMENT, FORCED_ELIMINATION)
            # represent actual turn-end or player decisions - don't auto-inject
            break

    return state


def resolve_chain_captures(state, expected_sequence=None):
    """Resolve any active chain capture by applying continuation moves.

    Mirrors the TS resolveChainIfPresent helper from chainCaptureExtended.test.ts.
    After an initial capture, if the game enters chain_capture phase, this
    iteratively applies continue_capture_segment moves until the chain is
    exhausted.

    Args:
        state: The GameState after the initial capture
        expected_sequence: Optional list of expected chain segments from the
            contract vector. If provided, the function will follow this exact
            sequence instead of using a heuristic to pick moves.

    Returns:
        The final GameState after resolving all chain captures
    """
    MAX_CHAIN_STEPS = 20
    steps = 0
    # Skip segment 1 as it's the initial move already applied
    sequence_index = 1

    while state.current_phase == GamePhase.CHAIN_CAPTURE:
        steps += 1
        if steps > MAX_CHAIN_STEPS:
            raise RuntimeError(
                f"resolve_chain_captures: exceeded {MAX_CHAIN_STEPS} steps"
            )

        # Get valid moves for the current player in chain_capture phase
        GameEngine.clear_cache()  # Clear cache to get fresh moves
        moves = GameEngine.get_valid_moves(state, state.current_player)

        # Filter for chain capture continuation moves only
        # Note: OVERTAKING_CAPTURE is excluded - it's a general capture type,
        # not a chain continuation. Only CONTINUE_CAPTURE_SEGMENT and
        # CHAIN_CAPTURE are valid chain continuations.
        chain_moves = [
            m for m in moves
            if m.type in (
                MoveType.CONTINUE_CAPTURE_SEGMENT,
                MoveType.CHAIN_CAPTURE,
            )
        ]

        if not chain_moves:
            # No more chain moves available - chain is complete
            break

        selected_move = None

        # If we have an expected sequence, try to match the next segment
        if expected_sequence and sequence_index < len(expected_sequence):
            expected = expected_sequence[sequence_index]
            expected_target = expected.get("captureTarget", {})
            expected_landing = expected.get("landing", {})

            # Find the move that matches the expected segment
            for m in chain_moves:
                if (
                    m.capture_target
                    and m.to
                    and m.capture_target.x == expected_target.get("x")
                    and m.capture_target.y == expected_target.get("y")
                    and m.to.x == expected_landing.get("x")
                    and m.to.y == expected_landing.get("y")
                ):
                    selected_move = m
                    break

            sequence_index += 1

        # Fallback: select the move with closest landing to the capture target
        if selected_move is None:
            def landing_distance(m):
                if m.to and m.capture_target:
                    return abs(m.to.x - m.capture_target.x) + abs(m.to.y - m.capture_target.y)
                return float('inf')

            chain_moves.sort(key=landing_distance)
            selected_move = chain_moves[0]

        state = GameEngine.apply_move(state, selected_move)

    return state


def execute_vector(vector: TestVector) -> ValidationResult:
    """Execute a single test vector and return validation result.

    Args:
        vector: The test vector to execute

    Returns:
        ValidationResult with pass/fail status and details
    """
    # Compute initial S-invariant before applying move
    initial_s = compute_s_invariant(vector.input_state)

    # Handle vectors without a move (e.g., state-only validation)
    if vector.input_move is None:
        validation = ValidationResult(vector.id)
        validation.add_failure("Vector has no input move to apply")
        return validation

    # Apply the move using GameEngine
    try:
        result_state = GameEngine.apply_move(
            vector.input_state,
            vector.input_move,
        )

        # If the move triggered a chain capture, only resolve it fully if:
        # 1. The expected final phase is NOT chain_capture
        # 2. The expected status is NOT awaiting_decision (intermediate state test)
        # Some test vectors are designed to test intermediate chain states.
        expected_phase = vector.assertions.current_phase
        expected_status = vector.expected_status
        should_resolve = (
            result_state.current_phase == GamePhase.CHAIN_CAPTURE
            and expected_phase != "chain_capture"
            and expected_status != "awaiting_decision"
        )
        if should_resolve:
            # Pass expected chain sequence if available to ensure we follow
            # the exact path specified in the contract vector
            result_state = resolve_chain_captures(
                result_state,
                expected_sequence=vector.expected_chain_sequence or None
            )

        # Complete automatic turn phases (line_processing, territory_processing)
        # unless the vector expects an intermediate phase. This matches TS
        # TurnOrchestrator behavior where these phases auto-advance.
        # Only skip turn completion if:
        # 1. Expected phase is one of the intermediate phases, OR
        # 2. Expected status indicates an intermediate decision point
        intermediate_phases = {
            "line_processing",
            "territory_processing",
            "chain_capture",
            "capture",
            "forced_elimination",
        }
        should_complete_turn = (
            expected_phase not in intermediate_phases
            and expected_status != "awaiting_decision"
        )
        if should_complete_turn:
            result_state = complete_turn_phases(result_state)

    except Exception as e:
        validation = ValidationResult(vector.id)
        validation.add_failure(f"Exception during apply_move: {e}")
        return validation

    # Validate assertions
    return validate_assertions(vector, result_state, initial_s)


# ============================================================================
# Pytest test cases
# ============================================================================


class TestContractVectors:
    """Contract test vector suite."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Clear GameEngine cache before each test."""
        GameEngine.clear_cache()

    def test_vectors_directory_exists(self):
        """Verify test vectors directory is accessible."""
        assert VECTORS_DIR.exists(), (
            f"Test vectors directory not found: {VECTORS_DIR}"
        )

    def test_all_bundles_are_loadable(self):
        """Verify that all vector bundles in VECTORS_DIR are readable."""
        assert VECTORS_DIR.exists(), (
            f"Test vectors directory not found: {VECTORS_DIR}"
        )

        bundle_paths = sorted(VECTORS_DIR.glob("*.vectors.json"))
        assert bundle_paths, f"No vector bundles found in {VECTORS_DIR}"

        # Ensure each bundle can be parsed into a TestVectorBundle
        for bundle_path in bundle_paths:
            with bundle_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            assert data["count"] == len(data["vectors"]), bundle_path
            bundle = TestVectorBundle(data)
            assert isinstance(bundle, TestVectorBundle)

    def test_vector_count(self):
        """Verify expected number of test vectors."""
        vectors = load_all_vectors()
        assert len({v.id for v in vectors}) == len(vectors)
        assert len(get_runnable_vector_ids()) >= 152
        assert not [v.id for v in vectors if v.skip]

    def test_near_victory_territory_vectors_present(self):
        """Ensure near_victory_territory vectors are included in the bundle set.

        This treats the territory near-victory case as a first-class parity
        scenario alongside elimination by asserting its vector IDs are
        discoverable via the generic loader.
        """
        vector_ids = set(get_vector_ids())
        assert (
            "near_victory_territory.process.single_region" in vector_ids
        ), "Expected near_victory_territory single-region vector to be present"
        assert (
            "near_victory_territory.process.multi_cell_region" in vector_ids
        ), "Expected near_victory_territory multi-cell vector to be present"

    def test_chain_capture_extended_vectors_present(self):
        """Ensure chain_capture_extended vectors are included in the bundle set.

        This treats deep multi-target chains as a first-class parity family
        alongside the base chain_capture and long-tail vectors by asserting
        that the extended IDs are discoverable via the generic loader.
        """
        vector_ids = set(get_vector_ids())
        assert (
            "chain_capture.4_targets.diagonal_with_turn" in vector_ids
        ), "Expected chain_capture.4_targets.diagonal_with_turn vector to be present"
        assert (
            "chain_capture.5_plus_targets.extended_path" in vector_ids
        ), "Expected chain_capture.5_plus_targets.extended_path vector to be present"


@pytest.mark.parametrize(("key", "value"), [
    ("player1RingsInHand", 18),
    ("player1EliminatedRings", 1),
    ("player2RingsInHand", 17),
    ("player2EliminatedRings", 1),
    ("player2TerritorySpaces", 1),
    ("player3RingsInHand", 18),
    ("victoryWinner", 2),
])
def test_corrupted_seat_or_winner_fails_even_when_board_counts_agree(key, value):
    data = json.loads((VECTORS_DIR / "meta_moves.vectors.json").read_text())["vectors"][0]
    data["expectedOutput"]["assertions"][key] = value
    result = execute_vector(TestVector(data))
    assert not result.passed
    assert any(key in failure for failure in result.failures)


def test_explicit_no_winner_is_checked():
    data = json.loads((VECTORS_DIR / "meta_moves.vectors.json").read_text())["vectors"][0]
    data["expectedOutput"]["assertions"] = {"victoryWinner": None}
    vector = TestVector(data)
    state = vector.input_state.model_copy(update={"winner": 1})
    assert not validate_assertions(vector, state, compute_s_invariant(state)).passed


def test_own_marker_landing_costs_one_ring_and_leaves_no_line():
    vector = get_vector_by_id("multi_phase.placement_capture_line")
    initial = vector.input_state
    first = GameEngine.apply_move(initial, vector.input_move)
    second = next(
        m for m in GameEngine.get_valid_moves(first, 1)
        if m.type == MoveType.CONTINUE_CAPTURE_SEGMENT
        and m.capture_target.to_key() == "3,3" and m.to.to_key() == "4,3"
    )
    landing = GameEngine.apply_move(first, second)
    final = complete_turn_phases(landing)
    assert [compute_s_invariant(s) for s in (initial, first, landing, final)] == [3, 4, 5, 5]
    assert set(final.board.markers) == {"0,3", "2,3", "5,3", "6,3"}
    assert [m.type for m in final.move_history[-2:]] == [MoveType.NO_LINE_ACTION, MoveType.NO_TERRITORY_ACTION]
    assert validate_assertions(vector, final, compute_s_invariant(initial)).failures == []


def test_overlong_line_requires_an_explicit_legal_choice():
    old = json.loads((VECTORS_DIR / "rejected_overlong.reference.json").read_text())["vectors"][0]
    vector = TestVector(old)
    with pytest.raises(ValueError, match="Invalid line"):
        GameEngine.apply_move(vector.input_state, vector.input_move)
    choices = [v.input_move for v in load_all_vectors() if v.id.startswith("territory_line.overlong_line.")]
    assert {tuple(p.x for p in choice.collapsed_markers) for choice in choices} == {
        (0, 1, 2, 3, 4, 5), (0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5),
    }


def test_recovery_through_bookkeeping_checks_real_winner():
    cases = json.loads((VECTORS_DIR / "recovery_action.vectors.json").read_text())["vectors"]
    assert len(cases) == 4
    for data in cases:
        vector = TestVector(data)
        first = GameEngine.apply_move(vector.input_state, vector.input_move)
        assert first.current_phase == GamePhase.LINE_PROCESSING and first.winner is None
        end = complete_turn_phases(first)
        assert [m.type for m in end.move_history] == [
            MoveType.RECOVERY_SLIDE, MoveType.NO_LINE_ACTION, MoveType.NO_TERRITORY_ACTION,
        ]
        expected = data["afterBookkeeping"]
        assert end.game_status.value == expected["gameStatus"]
        assert end.current_phase.value == expected["currentPhase"]
        assert end.current_player == expected["currentPlayer"]
        assert end.winner == expected["victoryWinner"]


# Parametrized test for all vectors
@pytest.fixture(params=get_runnable_vector_ids(), ids=lambda x: x)
def vector(request) -> TestVector:
    """Fixture providing each test vector."""
    v = get_vector_by_id(request.param)
    assert v is not None, f"Vector not found: {request.param}"
    return v


def test_contract_vector(vector: TestVector):
    """Execute a contract test vector against Python engine.

    This test:
    1. Loads the input state and move from the vector
    2. Applies the move using GameEngine.apply_move()
    3. Validates the result state against expected assertions

    If the test fails, it indicates a parity divergence between
    the Python and TypeScript engines that should be investigated.
    """
    skip_reason = _vector_skip_reason(vector)
    assert skip_reason is None, (
        f"Non-runnable vector was parametrized: {vector.id} ({skip_reason})"
    )

    GameEngine.clear_cache()
    move = vector.input_move
    if move.type in (MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT):
        # The event type and target alone cannot prove the origin and landing.
        options = GameEngine.get_valid_moves(vector.input_state, move.player)
        assert any(
            (m.type, m.player, m.from_pos, m.capture_target, m.to)
            == (move.type, move.player, move.from_pos, move.capture_target, move.to)
            for m in options
        ), f"Unreachable capture in {vector.id}"
    result = execute_vector(vector)

    if not result.passed:
        # Build detailed failure message
        failure_details = "\n".join(result.failures)
        pytest.fail(
            f"Contract vector {vector.id} failed:\n{failure_details}"
        )


_REJECTED_TERRITORY = json.loads(
    (VECTORS_DIR / "rejected_territory.reference.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("data", _REJECTED_TERRITORY, ids=lambda raw: raw["id"])
def test_invalid_legacy_territory_input(data):
    vector = TestVector(data)
    with pytest.raises(
        (ValueError, RuntimeError),
        match="Invalid territory decision|does not match current player|Phase/move invariant",
    ):
        GameEngine.apply_move(vector.input_state, vector.input_move)


@pytest.mark.parametrize(
    "data",
    json.loads((VECTORS_DIR / "rejected_multi_region.reference.json").read_text())["vectors"],
    ids=lambda data: data["id"],
)
def test_reject_obsolete_multi_region(data):
    vector = TestVector(data)
    with pytest.raises(ValueError, match="Invalid territory decision|Invalid line decision"):
        GameEngine.apply_move(vector.input_state, vector.input_move)


@pytest.mark.parametrize(
    "data",
    json.loads((VECTORS_DIR / "rejected_orchestrator.reference.json").read_text()),
    ids=lambda data: data["id"],
)
def test_reject_obsolete_orchestrator_action(data):
    vector = TestVector(data)
    with pytest.raises(
        (ValueError, RuntimeError),
        match="Invalid territory decision|Invalid forced elimination|Phase/move invariant",
    ):
        GameEngine.apply_move(vector.input_state, vector.input_move)


@pytest.mark.parametrize(("kind", "seat"), [("retain_buried", 2), ("skip_eliminated", 3)])
def test_rotation_depends_on_remaining_rings(kind, seat):
    steps = [
        v for v in load_all_vectors()
        if v.id.startswith(f"forced_elimination.rotation.{kind}.square8")
    ]
    assert len(steps) == 4
    state = steps[0].input_state
    assert state.players[1].rings_in_hand == 0
    for step in steps:
        assert state.current_player == 1
        assert state.board.stacks == step.input_state.board.stacks
        assert state.current_phase == step.input_state.current_phase
        state = GameEngine.apply_move(state, step.input_move)
    assert state.current_player == seat
    assert state.current_phase == GamePhase.RING_PLACEMENT


@pytest.mark.parametrize("force", [False, True])
def test_rules_adapter_offers_and_accepts_the_replay_actions(monkeypatch, force):
    from app.rules.default_engine import DefaultRulesEngine

    monkeypatch.setenv("RINGRIFT_FORCE_BOOKKEEPING_MOVES", "1" if force else "0")
    adapter = DefaultRulesEngine()
    rejected, hidden, forged = [], [], []
    for v in load_all_vectors():
        state, move = v.input_state, v.input_move
        if move is None:
            continue
        if not adapter.validate_move(state, move):
            rejected.append(v.id)
        if not any(m.type == move.type for m in adapter.get_valid_moves(state, move.player)):
            hidden.append(v.id)
        for kind in (
            MoveType.NO_PLACEMENT_ACTION, MoveType.NO_MOVEMENT_ACTION,
            MoveType.NO_LINE_ACTION, MoveType.NO_TERRITORY_ACTION,
        ):
            if kind != move.type and adapter.validate_move(state, move.model_copy(update={"type": kind})):
                forged.append((v.id, kind.value))
        if move.type in (MoveType.FORCED_ELIMINATION, MoveType.ELIMINATE_RINGS_FROM_STACK):
            wrong = move.model_copy(update={"eliminated_rings": ({"player": move.player, "count": 99},)})
            assert not adapter.validate_move(state, wrong), v.id
    assert not (rejected or hidden or forged), (rejected, hidden, forged[:3])


def test_blocked_seats_pay_only_on_their_recorded_forced_action():
    steps = [v for v in load_all_vectors() if "blocked_rotation" in v.tags]
    assert len(steps) == 12
    state = steps[0].input_state
    actions = (
        MoveType.NO_PLACEMENT_ACTION, MoveType.NO_MOVEMENT_ACTION,
        MoveType.NO_LINE_ACTION, MoveType.FORCED_ELIMINATION,
    )
    for index, step in enumerate(steps):
        assert state.board.stacks == step.input_state.board.stacks
        assert state.current_player == step.input_state.current_player == 1 + index // 4
        assert state.current_phase == step.input_state.current_phase
        assert step.input_move.type == actions[index % 4]
        state = GameEngine.apply_move(state, step.input_move)
        assert state.total_rings_eliminated == 40 + 8 * ((index + 1) // 4)
        # Seat 4 ends up the last with rings, and still needs three rounds (R172).
        assert state.winner is None


@pytest.mark.parametrize(
    ("board", "minimum"), [("square8", 33), ("square19", 181), ("hex8", 31), ("hexagonal", 235)]
)
def test_territory_win_at_the_real_minimum_after_capture_and_line(board, minimum):
    steps = [
        v for v in load_all_vectors()
        if "capture_to_victory" in v.tags and v.input_state.board_type.value == board
    ]
    assert [v.input_move.type for v in steps] == [
        MoveType.OVERTAKING_CAPTURE, MoveType.CONTINUE_CAPTURE_SEGMENT, MoveType.PROCESS_LINE,
        MoveType.ELIMINATE_RINGS_FROM_STACK, MoveType.NO_LINE_ACTION,
        MoveType.CHOOSE_TERRITORY_OPTION, MoveType.ELIMINATE_RINGS_FROM_STACK,
    ]
    state = steps[0].input_state
    for index, step in enumerate(steps):
        assert state.current_phase == step.input_state.current_phase
        assert state.current_player == step.input_state.current_player == 1
        assert state.board.stacks == step.input_state.board.stacks
        assert state.board.markers == step.input_state.board.markers
        assert state.board.collapsed_spaces == step.input_state.board.collapsed_spaces
        if state.current_phase == GamePhase.CHAIN_CAPTURE:
            assert state.chain_capture_state is not None
            assert step.input_state.chain_capture_state is not None
            assert state.chain_capture_state.current_position == step.input_state.chain_capture_state.current_position
        else:
            assert state.chain_capture_state is step.input_state.chain_capture_state is None
        assert state.pending_line_reward_elimination == step.input_state.pending_line_reward_elimination
        state = GameEngine.apply_move(state, step.input_move)
        assert state.players[0].eliminated_rings == [0, 0, 0, 1, 1, 2, 4][index]
        if index < 5:
            assert state.players[0].territory_spaces < minimum
        else:
            assert state.players[0].territory_spaces == minimum
        assert state.winner == (1 if index == 6 else None)


def test_territory_sequences_from_first_claim_through_payment():
    """Carry the same board through each step, independent of stored checkpoints."""
    sequences = {}
    for vector in load_all_vectors():
        if "explicit_payment" in vector.tags:
            name = next(t for t in vector.tags if t.startswith("sequence:"))
            sequences.setdefault(name, []).append(vector)
    assert len(sequences) >= 16
    boards = set()
    for name, steps in sequences.items():
        state = steps[0].input_state
        with_line = name.startswith("sequence:turn.line_then_territory.multi_region.")
        actions = []
        if with_line:
            boards.add(state.board_type.value)
            assert len(steps) == 7
            actions.extend([
                MoveType.PROCESS_LINE, MoveType.ELIMINATE_RINGS_FROM_STACK, MoveType.NO_LINE_ACTION
            ])
        actions.extend([MoveType.CHOOSE_TERRITORY_OPTION, MoveType.ELIMINATE_RINGS_FROM_STACK] * (
            (len(steps) - len(actions)) // 2
        ))
        assert [step.input_move.type for step in steps] == actions
        for index, step in enumerate(steps):
            expected = step.input_state
            assert state.current_player == expected.current_player == 1
            assert state.current_phase == expected.current_phase == (
                GamePhase.LINE_PROCESSING if with_line and index < 3 else GamePhase.TERRITORY_PROCESSING
            )
            assert state.pending_line_reward_elimination == expected.pending_line_reward_elimination
            assert state.pending_line_reward_elimination == (with_line and index == 1)
            assert state.board.stacks == expected.board.stacks, step.id
            assert state.board.markers == expected.board.markers, step.id
            assert state.board.collapsed_spaces == expected.board.collapsed_spaces, step.id
            state = GameEngine.apply_move(state, step.input_move)
        if "corner_pair" in steps[0].tags:
            outside = [s for s in steps[0].input_state.board.stacks.values() if s.controlling_player == 1]
            assert len(outside) == 1
            assert state.players[0].eliminated_rings == 1 + outside[0].cap_height
            if "single_point_swing" in name:
                assert state.players[0].territory_spaces == 181 and state.winner == 1
            else:
                assert state.current_player == 2
        elif "two_cell" in steps[0].tags:
            assert state.players[0].territory_spaces == 5
            assert state.players[0].eliminated_rings == 1
            assert state.current_player == 2
        elif name.startswith("sequence:near_victory_territory"):
            assert state.winner == 1
        else:
            assert state.current_player == 2
            assert state.players[0].eliminated_rings == (6 if with_line else 5 if len(steps) == 4 else 3)
    assert boards == {"hex8", "hexagonal", "square8", "square19"}


# ============================================================================
# Direct execution for debugging
# ============================================================================


def run_all_vectors_directly() -> dict[str, Any]:
    """Run all vectors and return summary (for debugging)."""
    vectors = load_all_vectors()
    results: dict[str, Any] = {
        "total": len(vectors),
        "passed": 0,
        "failed": 0,
        "failures": [],
    }

    for vector in vectors:
        GameEngine.clear_cache()
        validation = execute_vector(vector)

        if validation.passed:
            results["passed"] += 1
        else:
            results["failed"] += 1
            results["failures"].append({
                "id": vector.id,
                "messages": validation.failures,
            })

        print(validation)

    return results


if __name__ == "__main__":
    print(f"Loading vectors from: {VECTORS_DIR}")
    print("-" * 60)

    summary = run_all_vectors_directly()

    print("-" * 60)
    print(
        f"Summary: {summary['passed']}/{summary['total']} passed, "
        f"{summary['failed']} failed"
    )

    if summary["failures"]:
        print("\nFailed vectors:")
        for failure in summary["failures"]:
            print(f"  - {failure['id']}")
            for msg in failure["messages"]:
                print(f"      {msg}")
