"""
Serialization utilities for contract-based cross-language parity testing.

This module provides serialization/deserialization functions that match the
TypeScript format from src/shared/engine/contracts/serialization.ts, enabling
Python contract tests to load test vectors and compare results.
"""
from __future__ import annotations


from datetime import datetime
from typing import Any

SerializedDict = dict[str, object]

from ..models import (
    BoardState,
    BoardType,
    ChainCaptureState,
    GamePhase,
    GameState,
    GameStatus,
    MarkerInfo,
    Move,
    MoveType,
    Player,
    Position,
    RingStack,
    TimeControl,
)

# ============================================================================
# Position serialization
# ============================================================================


def serialize_position(pos: Position) -> dict[str, int]:
    """Serialize a Position to JSON-compatible dict."""
    result: dict[str, int] = {"x": pos.x, "y": pos.y}
    if pos.z is not None:
        result["z"] = pos.z
    return result


def deserialize_position(data: SerializedDict) -> Position:
    """Deserialize a Position from JSON dict."""
    return Position(
        x=data["x"],
        y=data["y"],
        z=data.get("z"),
    )


# ============================================================================
# RingStack serialization
# ============================================================================


def serialize_stack(stack: RingStack) -> SerializedDict:
    """Serialize a RingStack to JSON-compatible dict."""
    return {
        "position": serialize_position(stack.position),
        "rings": list(reversed(stack.rings)),  # TS contract is top first.
        "stackHeight": stack.stack_height,
        "capHeight": stack.cap_height,
        "controllingPlayer": stack.controlling_player,
    }


def deserialize_stack(data: SerializedDict) -> RingStack:
    """Deserialize a RingStack from JSON dict.

    NOTE: TS stores rings top-to-bottom (top ring at index 0), but Python
    stores them bottom-to-top (bottom ring at index 0). We reverse the
    rings array during deserialization to maintain parity.
    """
    # Reverse rings: TS [top -> bottom] -> Python [bottom -> top]
    rings_reversed = list(reversed(data["rings"]))
    return RingStack(
        position=deserialize_position(data["position"]),
        rings=rings_reversed,
        stackHeight=data["stackHeight"],
        capHeight=data["capHeight"],
        controllingPlayer=data["controllingPlayer"],
    )


# ============================================================================
# Marker serialization
# ============================================================================


def serialize_marker(marker: MarkerInfo) -> SerializedDict:
    """Serialize a MarkerInfo to JSON-compatible dict."""
    return {
        "position": serialize_position(marker.position),
        "player": marker.player,
    }


def deserialize_marker(data: SerializedDict) -> MarkerInfo:
    """Deserialize a MarkerInfo from JSON dict."""
    return MarkerInfo(
        position=deserialize_position(data["position"]),
        player=data["player"],
        type=data.get("type", "regular"),
    )


# ============================================================================
# BoardState serialization
# ============================================================================


def serialize_board_state(board: BoardState) -> SerializedDict:
    """Serialize a BoardState to JSON-compatible dict."""
    stacks: dict[str, object] = {}
    for key, stack in board.stacks.items():
        stacks[key] = serialize_stack(stack)

    markers: dict[str, object] = {}
    for key, marker in board.markers.items():
        markers[key] = serialize_marker(marker)

    collapsed: dict[str, int] = {}
    for key, player in board.collapsed_spaces.items():
        collapsed[key] = player

    eliminated: dict[str, int] = {}
    for key, count in board.eliminated_rings.items():
        eliminated[key] = count

    return {
        "type": board.type.value,
        "size": board.size,
        "stacks": stacks,
        "markers": markers,
        "collapsedSpaces": collapsed,
        "eliminatedRings": eliminated,
    }


def deserialize_board_state(data: SerializedDict) -> BoardState:
    """Deserialize a BoardState from JSON dict."""
    # Parse board type
    board_type_str = data.get("type", "square8")
    board_type = BoardType(board_type_str)

    # Parse stacks
    stacks: dict[str, RingStack] = {}
    for key, stack_data in data.get("stacks", {}).items():
        stacks[key] = deserialize_stack(stack_data)

    # Parse markers
    markers: dict[str, MarkerInfo] = {}
    for key, marker_data in data.get("markers", {}).items():
        markers[key] = deserialize_marker(marker_data)

    # Parse collapsed spaces
    collapsed_spaces: dict[str, int] = {}
    for key, player in data.get("collapsedSpaces", {}).items():
        collapsed_spaces[key] = player

    # Parse eliminated rings
    eliminated_rings: dict[str, int] = {}
    for key, count in data.get("eliminatedRings", {}).items():
        eliminated_rings[key] = count

    return BoardState(
        type=board_type,
        size=data.get("size", 8),
        stacks=stacks,
        markers=markers,
        collapsedSpaces=collapsed_spaces,
        eliminatedRings=eliminated_rings,
        formedLines=[],
        territories={},
    )


# ============================================================================
# Player serialization
# ============================================================================


def serialize_player(player: Player) -> SerializedDict:
    """Serialize a Player to JSON-compatible dict."""
    return {
        "playerNumber": player.player_number,
        "ringsInHand": player.rings_in_hand,
        "eliminatedRings": player.eliminated_rings,
        "territorySpaces": player.territory_spaces,
        "isActive": True,  # Contract vectors use isActive flag
    }


def deserialize_player(data: SerializedDict, index: int) -> Player:
    """Deserialize a Player from JSON dict.

    Supports both camelCase (TypeScript) and snake_case (Python) field names.
    """
    # Support both camelCase and snake_case field names
    # Look the key up by presence, not truthiness: `ringsInHand or default`
    # read a real 0 as missing and gave a player with no rings in hand 18.
    def _field(camel: str, snake: str, default: int) -> int:
        if data.get(camel) is not None:
            return int(data[camel])
        if data.get(snake) is not None:
            return int(data[snake])
        return default

    player_number = _field("playerNumber", "player_number", index + 1)
    rings_in_hand = _field("ringsInHand", "rings_in_hand", 18)
    eliminated_rings = _field("eliminatedRings", "eliminated_rings", 0)
    territory_spaces = _field("territorySpaces", "territory_spaces", 0)

    return Player(
        id=str(data.get("id", player_number)),
        username=data.get("username", f"Player{player_number}"),
        type=data.get("type", "human"),
        playerNumber=player_number,
        isReady=data.get("isReady", data.get("is_ready", True)),
        timeRemaining=data.get("timeRemaining", data.get("time_remaining", 600000)),
        aiDifficulty=data.get("aiDifficulty", data.get("ai_difficulty")),
        ringsInHand=rings_in_hand,
        eliminatedRings=eliminated_rings,
        territorySpaces=territory_spaces,
    )


# ============================================================================
# Move serialization
# ============================================================================


_DECISION_FIELDS = {
    "line_index", "formed_lines", "collapsed_markers", "claimed_territory", "disconnected_regions",
    "eliminated_rings", "elimination_context", "recovery_mode", "recovery_option", "extraction_stacks",
    "collapse_positions", "capture_chain", "overtaken_rings", "phase",
}
_DECISION_ALIASES = {Move.model_fields[key].alias or key for key in _DECISION_FIELDS}


def serialize_move(move: Move) -> SerializedDict:
    """Serialize a Move to JSON-compatible dict."""
    result: SerializedDict = {
        "id": move.id,
        "type": move.type.value,
        "player": move.player,
        "timestamp": (
            move.timestamp.isoformat()
            if isinstance(move.timestamp, datetime)
            else str(move.timestamp)
        ),
        "thinkTime": move.think_time,
        "moveNumber": move.move_number,
    }

    result.update(move.model_dump(mode="json", by_alias=True, include=_DECISION_FIELDS, exclude_none=True))
    if move.to is not None:
        result["to"] = serialize_position(move.to)

    if move.from_pos is not None:
        result["from"] = serialize_position(move.from_pos)

    if move.capture_target is not None:
        result["captureTarget"] = serialize_position(move.capture_target)

    if move.placement_count is not None and move.placement_count > 0:
        result["placementCount"] = move.placement_count

    if move.placed_on_stack is not None:
        result["placedOnStack"] = move.placed_on_stack

    return result


def deserialize_move(data: SerializedDict) -> Move | None:
    """Deserialize a Move from JSON dict.

    This mirrors the TypeScript contract move format from
    src/shared/engine/contracts/serialization.ts and preserves
    decision-phase metadata such as formedLines, disconnectedRegions,
    collapsedMarkers, and eliminatedRings so that parity tests can
    reconstruct rich decision moves exactly.

    Returns None for empty/invalid move data.
    """
    # Return None for empty move data (e.g., multi-phase vectors that use initialMove)
    if not data or ("type" not in data and "to" not in data):
        return None

    # Parse move type
    move_type_str = data.get("type", "place_ring")
    move_type = MoveType(move_type_str)

    # Parse timestamp
    timestamp_str = data.get("timestamp", datetime.now().isoformat())
    if isinstance(timestamp_str, str):
        try:
            ts_clean = timestamp_str.replace("Z", "+00:00")
            timestamp = datetime.fromisoformat(ts_clean)
        except ValueError:
            timestamp = datetime.now()
    else:
        timestamp = datetime.now()

    # Parse positions - 'to' is optional for some move types (e.g., process_line)
    to_pos = deserialize_position(data["to"]) if data.get("to") is not None else None
    from_pos = (
        deserialize_position(data["from"])
        if data.get("from") is not None
        else None
    )
    capture_target = (
        deserialize_position(data["captureTarget"])
        if data.get("captureTarget") is not None
        else None
    )

    # Build move kwargs dict to allow "from" alias and preserve
    # additional decision/metadata fields. Pydantic will coerce the
    # raw dict/list payloads into the appropriate typed models based
    # on field aliases (e.g. formedLines → LineInfo[], disconnectedRegions → Territory[]).
    move_kwargs: dict[str, Any] = {
        "id": data.get("id", "test-move"),
        "type": move_type,
        "player": data.get("player", 1),
        "timestamp": timestamp,
        "thinkTime": data.get("thinkTime", 0),
        "moveNumber": data.get("moveNumber", 1),
        "captureTarget": capture_target,
        "placementCount": data.get("placementCount"),
        "placedOnStack": data.get("placedOnStack"),
    }

    # Some move types (e.g., forced_elimination, swap_sides) don't have a 'to' position
    if to_pos is not None:
        move_kwargs["to"] = to_pos
    if from_pos is not None:
        move_kwargs["from"] = from_pos

    # Keep line, territory, chain and recovery choices through a wire round trip.
    for key in _DECISION_ALIASES:
        if data.get(key) is not None:
            move_kwargs[key] = data[key]
    # Legacy spelling: the TS orchestrator also accepts `option`.
    if (
        move_type == MoveType.RECOVERY_SLIDE
        and "recoveryOption" not in move_kwargs
        and data.get("option") in (1, 2)
    ):
        move_kwargs["recoveryOption"] = data["option"]
    if data.get("collapsePositions") is not None:
        move_kwargs["collapsePositions"] = [
            deserialize_position(p) for p in data["collapsePositions"]
        ]

    return Move(**move_kwargs)  # type: ignore[arg-type]


# ============================================================================
# GameState serialization
# ============================================================================


def serialize_game_state(state: GameState) -> SerializedDict:
    """Serialize a GameState to JSON-compatible dict."""
    payload = {
        "gameId": state.id,
        "board": serialize_board_state(state.board),
        "players": [serialize_player(p) for p in state.players],
        "currentPlayer": state.current_player,
        "currentPhase": state.current_phase.value if hasattr(state.current_phase, "value") else str(state.current_phase),
        "turnNumber": len(state.move_history) + 1,
        "moveHistory": [serialize_move(m) for m in state.move_history],
        "gameStatus": state.game_status.value,
        "victoryThreshold": state.victory_threshold,
        "territoryVictoryThreshold": state.territory_victory_threshold,
        # New per RR-CANON-R062-v2: floor(totalSpaces / numPlayers) + 1
        **({"territoryVictoryMinimum": state.territory_victory_minimum}
           if state.territory_victory_minimum is not None else {}),
        # Preserve elimination accounting for parity/state bundle inspection.
        "totalRingsEliminated": state.total_rings_eliminated,
        "totalRingsInPlay": state.total_rings_in_play,
        "winner": state.winner,
    }
    # Preserve the obligations that determine the next legal decision.
    if state.must_move_from_stack_key is not None:
        payload["mustMoveFromStackKey"] = state.must_move_from_stack_key
    if state.pending_line_reward_elimination:
        payload["pendingLineRewardElimination"] = True
    if state.chain_capture_state is not None:
        chain = state.chain_capture_state
        payload["chainCapturePosition"] = serialize_position(chain.current_position)
        payload["chainCaptureState"] = chain.model_dump(mode="json", by_alias=True)
    if state.lps_round_index or state.lps_current_round_actor_mask or state.lps_current_round_first_player is not None or (
        state.lps_exclusive_player_for_completed_round is not None
        or state.lps_consecutive_exclusive_player is not None
        or state.lps_consecutive_exclusive_rounds
    ):
        payload.update({
            "lpsRoundIndex": state.lps_round_index,
            "lpsCurrentRoundActorMask": dict(state.lps_current_round_actor_mask),
            "lpsCurrentRoundFirstPlayer": state.lps_current_round_first_player,
            "lpsExclusivePlayerForCompletedRound": state.lps_exclusive_player_for_completed_round,
            "lpsConsecutiveExclusivePlayer": state.lps_consecutive_exclusive_player,
            "lpsConsecutiveExclusiveRounds": state.lps_consecutive_exclusive_rounds,
        })
    if state.lps_rounds_required is not None:
        payload["lpsRoundsRequired"] = state.lps_rounds_required
    if state.rules_options is not None:
        payload["rulesOptions"] = state.rules_options
    if (state.rules_options or {}).get("turnProtocol") == "explicit-v2":
        for record, seat in zip(payload["players"], state.players, strict=True):
            record.update(id=seat.id, username=seat.username, type=seat.type, isReady=seat.is_ready,
                          timeRemaining=seat.time_remaining, aiDifficulty=seat.ai_difficulty)
    if state.turn_evidence is not None:
        payload["turnEvidence"] = [list(row) for row in state.turn_evidence]
    return payload


def deserialize_game_state(data: SerializedDict) -> GameState:
    """Deserialize a GameState from JSON dict.

    This function parses the contract test vector format and produces a
    GameState compatible with the Python GameEngine.apply_move function.
    """
    # Parse board
    board = deserialize_board_state(data.get("board", {}))
    from app.rules.core import (
        get_rings_per_player,
        get_territory_victory_threshold,
        get_victory_threshold,
    )

    rings_per_player = get_rings_per_player(board.type)

    # Parse players
    players_data = data.get("players", [])
    players: list[Player] = []
    for i, pdata in enumerate(players_data):
        players.append(deserialize_player(pdata, i))
    parsed_player_count = len(players)

    # Ensure we have at least 2 players for the engine
    while len(players) < 2:
        idx = len(players)
        players.append(
            Player(
                id=str(idx + 1),
                username=f"Player{idx + 1}",
                type="human",
                playerNumber=idx + 1,
                isReady=True,
                timeRemaining=600000,
                aiDifficulty=None,
                ringsInHand=rings_per_player,
                eliminatedRings=0,
                territorySpaces=0,
            )
        )

    # Parse current phase
    phase_str = data.get("currentPhase", "ring_placement")
    current_phase = GamePhase(phase_str)

    # Parse game status
    status_str = data.get("gameStatus", "active")
    game_status = GameStatus(status_str)

    # Parse timestamps
    now = datetime.now()

    # Parse move history (usually empty in test vectors)
    move_history: list[Move] = []
    for mdata in data.get("moveHistory", []):
        move_history.append(deserialize_move(mdata))

    # Build default time control
    time_control = TimeControl(
        initialTime=600000,
        increment=0,
        type="none",
    )

    # Parse chainCapturePosition to construct chain_capture_state if in chain_capture phase
    chain_capture_state: ChainCaptureState | None = None
    chain_capture_pos_data = data.get("chainCapturePosition")
    if data.get("chainCaptureState") is not None and current_phase == GamePhase.CHAIN_CAPTURE:
        chain_capture_state = ChainCaptureState.model_validate(data["chainCaptureState"])
        if chain_capture_state.player_number != data.get("currentPlayer", 1):
            raise ValueError("chainCaptureState does not belong to the current player")
        if chain_capture_pos_data and (
            deserialize_position(chain_capture_pos_data) != chain_capture_state.current_position
        ):
            raise ValueError("chainCapturePosition disagrees with chainCaptureState")
    elif chain_capture_pos_data and current_phase == GamePhase.CHAIN_CAPTURE:
        chain_capture_pos = deserialize_position(chain_capture_pos_data)
        current_player = data.get("currentPlayer", 1)
        chain_capture_state = ChainCaptureState(
            playerNumber=current_player,
            startPosition=chain_capture_pos,
            currentPosition=chain_capture_pos,
            segments=[],
            availableMoves=[],
            visitedPositions=[],
        )

    max_players = int(data.get("maxPlayers", len(players)))
    victory_threshold_default = get_victory_threshold(board.type, max_players)
    territory_threshold_default = get_territory_victory_threshold(board.type)
    inferred_total_rings_in_play = (
        sum(getattr(p, "rings_in_hand", 0) for p in players[:parsed_player_count])
        + sum(len(stack.rings) for stack in board.stacks.values())
    )
    total_rings_in_play_default = (
        inferred_total_rings_in_play
        if parsed_player_count >= max_players
        else rings_per_player * max_players
    )
    total_rings_eliminated_default = int(sum(getattr(p, "eliminated_rings", 0) for p in players))

    return GameState(
        id=data.get("gameId", "test-game"),
        boardType=board.type,
        rngSeed=None,
        board=board,
        players=players,
        currentPhase=current_phase,
        currentPlayer=data.get("currentPlayer", 1),
        moveHistory=move_history,
        timeControl=time_control,
        spectators=[],
        gameStatus=game_status,
        winner=data.get("winner"),
        createdAt=now,
        lastMoveAt=now,
        isRated=False,
        maxPlayers=max_players,
        # Fallback defaults for contract vectors / legacy fixtures that predate
        # victory metadata fields.
        totalRingsInPlay=data.get("totalRingsInPlay", total_rings_in_play_default),
        totalRingsEliminated=data.get("totalRingsEliminated", total_rings_eliminated_default),
        victoryThreshold=data.get("victoryThreshold", victory_threshold_default),
        territoryVictoryThreshold=data.get("territoryVictoryThreshold", territory_threshold_default),
        territoryVictoryMinimum=data.get("territoryVictoryMinimum"),  # Optional for backward compat
        lpsRoundsRequired=data.get("lpsRoundsRequired", (data.get("rulesOptions") or {}).get("lpsRoundsRequired", 3)),
        turnEvidence=data.get("turnEvidence"),
        chainCaptureState=chain_capture_state,
        mustMoveFromStackKey=data.get("mustMoveFromStackKey"),
        pendingLineRewardElimination=data.get("pendingLineRewardElimination", False),
        zobristHash=None,
        lpsRoundIndex=data.get("lpsRoundIndex", 0),
        lpsCurrentRoundActorMask=data.get("lpsCurrentRoundActorMask", {}),
        lpsCurrentRoundFirstPlayer=data.get("lpsCurrentRoundFirstPlayer"),
        lpsExclusivePlayerForCompletedRound=data.get("lpsExclusivePlayerForCompletedRound"),
        lpsConsecutiveExclusivePlayer=data.get("lpsConsecutiveExclusivePlayer"),
        lpsConsecutiveExclusiveRounds=data.get("lpsConsecutiveExclusiveRounds", 0),
        rulesOptions=data.get("rulesOptions"),
    )


# ============================================================================
# Progress snapshot computation (S-invariant)
# ============================================================================


def compute_s_invariant(state: GameState) -> int:
    """Compute the S-invariant: markers + collapsed + eliminated.

    This matches the TypeScript computeProgressSnapshot semantics.
    """
    board = state.board
    marker_count = len(board.markers)
    collapsed_count = len(board.collapsed_spaces)
    eliminated_count = sum(board.eliminated_rings.values())
    return marker_count + collapsed_count + eliminated_count


def compute_stack_count(state: GameState) -> int:
    """Count total stacks on the board."""
    return len(state.board.stacks)


def compute_marker_count(state: GameState) -> int:
    """Count total markers on the board."""
    return len(state.board.markers)


def compute_collapsed_count(state: GameState) -> int:
    """Count total collapsed spaces on the board."""
    return len(state.board.collapsed_spaces)


# ============================================================================
# Test vector types
# ============================================================================


class ContractVectorAssertions:
    """Assertions for validating test vector output."""

    __test__ = False

    def __init__(self, data: SerializedDict):
        self.current_player: int | None = data.get("currentPlayer")
        self.current_phase: str | None = data.get("currentPhase")
        self.game_status: str | None = data.get("gameStatus")
        self.stack_count: int | None = data.get("stackCount")
        self.marker_count: int | None = data.get("markerCount")
        self.collapsed_count: int | None = data.get("collapsedCount")
        self.s_invariant_delta: int | None = data.get("sInvariantDelta")
        self.s_invariant_value: int | None = data.get("sInvariantValue")
        # An explicit null is an assertion that there is no winner.
        self.check_winner = "victoryWinner" in data
        self.victory_winner: int | None = data.get("victoryWinner")
        self.player_counters = {
            (number, suffix, field): data[f"player{number}{suffix}"]
            for number in range(1, 5)
            for suffix, field in (
                ("RingsInHand", "rings_in_hand"),
                ("EliminatedRings", "eliminated_rings"),
                ("TerritorySpaces", "territory_spaces"),
            )
            if f"player{number}{suffix}" in data
        }


# Alias for backwards compatibility
TestVectorAssertions = ContractVectorAssertions


class ContractVector:
    """Parsed test vector for contract testing."""

    __test__ = False

    def __init__(self, data: SerializedDict):
        self.id: str = data.get("id", "unknown")
        self.version: str = data.get("version", "v2")
        self.category: str = data.get("category", "unknown")
        self.description: str = data.get("description", "")
        self.tags: list[str] = data.get("tags", [])
        self.source: str = data.get("source", "manual")
        self.created_at: str = data.get("createdAt", "")
        # Skip reason if present (for tests requiring unimplemented functionality)
        self.skip: str | None = data.get("skip")

        # Input
        input_data = data.get("input", {})
        self.input_state: GameState = deserialize_game_state(
            input_data.get("state", {})
        )
        # Check for 'move' first, then fall back to 'initialMove' for multi-phase vectors
        move_data = input_data.get("move") or input_data.get("initialMove") or {}
        self.input_move: Move | None = deserialize_move(move_data)
        # Expected chain sequence for multi-segment chain capture tests
        self.expected_chain_sequence: list[dict[str, Any]] = input_data.get(
            "expectedChainSequence", []
        )

        # Expected output
        expected_data = data.get("expectedOutput", {})
        self.expected_status: str = expected_data.get("status", "complete")
        self.assertions = ContractVectorAssertions(
            expected_data.get("assertions", {})
        )

    def __repr__(self) -> str:
        return f"ContractVector({self.id})"


# Alias for backwards compatibility
TestVector = ContractVector


class ContractVectorBundle:
    """Collection of test vectors from a single file."""

    __test__ = False

    def __init__(self, data: SerializedDict):
        self.version: str = data.get("version", "v2")
        self.generated: str = data.get("generated", "")
        self.count: int = data.get("count", 0)
        self.categories: list[str] = data.get("categories", [])
        self.description: str = data.get("description", "")
        self.vectors: list[ContractVector] = [
            ContractVector(v) for v in data.get("vectors", [])
        ]

    def __len__(self) -> int:
        return len(self.vectors)

    def __iter__(self):
        return iter(self.vectors)


# Alias for backwards compatibility
TestVectorBundle = ContractVectorBundle
