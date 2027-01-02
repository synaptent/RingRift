"""
Pydantic Models for RingRift Game State
Mirrors TypeScript types from src/shared/types/game.ts
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictInt, model_serializer, model_validator

from app.rules.lps_counts import LpsCount

MOST_LEVELS = 20  # a ladder of computer players can have; today's have ten


class BoardType(str, Enum):
    """Board type enumeration"""
    SQUARE8 = "square8"
    SQUARE10 = "square10"  # Rules only, a tested option: see AI_BOARDS
    SQUARE19 = "square19"
    HEX8 = "hex8"  # Radius-4 hexagonal board (61 cells) - parallel to square8
    HEXAGONAL = "hexagonal"
    # Aliases for the full 25x25 hexagonal board
    FULL_HEX = "hexagonal"
    FULL_HEXAGONAL = "hexagonal"


#: Boards with computer players, networks and training. The others have the rules alone.
AI_BOARDS = tuple(board for board in BoardType if board is not BoardType.SQUARE10)


def require_ai_board(board_type: BoardType | str) -> None:
    """Refuse a board that has the rules alone, instead of treating it as another board."""
    if board_type == BoardType.SQUARE10:
        raise ValueError(
            "The 10x10 board (square10) has the rules only: no computer player, network or training knows it"
        )


class GamePhase(str, Enum):
    """Game phase enumeration - 7 canonical phases per RR-CANON-R070 + terminal phase."""
    RING_PLACEMENT = "ring_placement"
    MOVEMENT = "movement"
    CAPTURE = "capture"
    CHAIN_CAPTURE = "chain_capture"
    LINE_PROCESSING = "line_processing"
    TERRITORY_PROCESSING = "territory_processing"
    # Final phase: entered only when player had no actions in all prior phases
    # but still controls stacks. Records forced_elimination move then advances
    # to next player. See RR-CANON-R100, RR-CANON-R204.
    FORCED_ELIMINATION = "forced_elimination"
    # Terminal phase: entered when the game ends (victory detected).
    # This provides semantic clarity that the game is over without relying
    # solely on gameStatus, and ensures TS↔Python phase parity at game end.
    GAME_OVER = "game_over"


class GameStatus(str, Enum):
    """Game status enumeration - aligned with TypeScript semantics"""
    WAITING = "waiting"
    ACTIVE = "active"
    PAUSED = "paused"
    ABANDONED = "abandoned"
    COMPLETED = "completed"


class MoveType(str, Enum):
    """
    Canonical + legacy MoveType enumeration mirroring src/shared/types/game.ts.

    Legacy aliases are retained for replay compatibility only; canonical
    recordings must use the canonical names (e.g., move_stack, choose_line_option).
    """
    # Ring Placement
    PLACE_RING = "place_ring"
    SKIP_PLACEMENT = "skip_placement"
    # Forced no-op: player entered RING_PLACEMENT but had no legal placement
    # anywhere (e.g. rings_in_hand == 0 or no positions allowed by caps /
    # no-dead-placement). Mirrors TS MoveType 'no_placement_action' and
    # RR-CANON-R075.
    NO_PLACEMENT_ACTION = "no_placement_action"

    # Movement
    MOVE_STACK = "move_stack"
    MOVE_RING = "move_ring"  # Legacy alias
    BUILD_STACK = "build_stack"  # Legacy alias (deprecated)
    # Forced no-op in movement: player entered MOVEMENT but had no legal
    # movement or capture anywhere. Mirrors TS MoveType 'no_movement_action'
    # and RR-CANON-R075.
    NO_MOVEMENT_ACTION = "no_movement_action"

    # Capture
    OVERTAKING_CAPTURE = "overtaking_capture"
    CONTINUE_CAPTURE_SEGMENT = "continue_capture_segment"
    # Voluntary skip: decline optional post-movement capture and proceed to
    # line_processing. Mirrors TS MoveType 'skip_capture' and RR-CANON-R073.
    SKIP_CAPTURE = "skip_capture"

    # Meta-move: pie rule / swap colours in 2-player games. This mirrors the
    # 'swap_sides' MoveType in src/shared/types/game.ts and is treated as a
    # pure seat/identity swap with no board geometry change.
    SWAP_SIDES = "swap_sides"

    # Line Processing
    PROCESS_LINE = "process_line"
    # Legacy alias for CHOOSE_LINE_OPTION; retained for replay compatibility.
    CHOOSE_LINE_REWARD = "choose_line_reward"
    # Forced no-op: player entered line_processing but had no lines or line
    # rewards. Mirrors TS MoveType 'no_line_action' and RR-CANON-R075.
    NO_LINE_ACTION = "no_line_action"

    # Territory Processing
    # Legacy alias for CHOOSE_TERRITORY_OPTION; retained for replay compatibility.
    PROCESS_TERRITORY_REGION = "process_territory_region"
    # Voluntary skip: player has eligible regions but chooses not to
    # process them.
    SKIP_TERRITORY_PROCESSING = "skip_territory_processing"
    # Forced no-op: player entered territory_processing but has no
    # eligible regions. Semantically distinct from
    # SKIP_TERRITORY_PROCESSING per RR-CANON-R075.
    NO_TERRITORY_ACTION = "no_territory_action"
    ELIMINATE_RINGS_FROM_STACK = "eliminate_rings_from_stack"

    # Legacy / Experimental (to be phased out or kept for compatibility)
    LINE_FORMATION = "line_formation"
    TERRITORY_CLAIM = "territory_claim"
    CHAIN_CAPTURE = "chain_capture"
    # Canonical forced-elimination move in the dedicated forced_elimination
    # phase (RR-CANON-R070, RR-CANON-R072, RR-CANON-R100). Hosts may continue
    # to express the underlying ring removal via ELIMINATE_RINGS_FROM_STACK
    # for now; this discriminant exists so parity tooling and DBs can record
    # the final turn phase explicitly.
    FORCED_ELIMINATION = "forced_elimination"

    # Canonical choice moves
    CHOOSE_LINE_OPTION = "choose_line_option"
    # Canonical territory region decision (legacy alias: PROCESS_TERRITORY_REGION).
    CHOOSE_TERRITORY_OPTION = "choose_territory_option"

    # Recovery (RR-CANON-R110–R115)
    # Players without stacks, but with markers and buried rings, can perform
    # recovery actions. Rings in hand do not prevent it.
    RECOVERY_SLIDE = "recovery_slide"
    # Skip recovery: player chooses to pass their turn without moving a marker
    # or extracting a buried ring. Per RR-CANON-R112 skip option.
    SKIP_RECOVERY = "skip_recovery"
    # Game termination: player forfeits or runs out of time.
    RESIGN = "resign"
    TIMEOUT = "timeout"


class AIType(str, Enum):
    """AI type enumeration.

    The NEURAL_DEMO variant is reserved for experimental / sandbox use and
    is never selected by the canonical difficulty ladder by default. It is
    gated behind an environment flag on the Python AI service to ensure that
    neural-only demo engines cannot be enabled accidentally in production
    ladders.

    GPU_MINIMAX is a GPU-accelerated minimax variant that uses batched leaf
    evaluation for improved performance on CUDA/MPS hardware.

    Multiplayer minimax variants:
    - MINIMAX: Paranoid search (assumes all opponents collude against you)
    - MAXN: Max-N search (each player maximizes their own score)
    - BRS: Best-Reply Search (greedy best replies, faster but shallower)
    """
    RANDOM = "random"
    HEURISTIC = "heuristic"
    MINIMAX = "minimax"
    GPU_MINIMAX = "gpu_minimax"
    MAXN = "maxn"
    BRS = "brs"
    MCTS = "mcts"
    DESCENT = "descent"
    NEURAL_DEMO = "neural_demo"
    POLICY_ONLY = "policy_only"  # Direct NN policy without search
    GUMBEL_MCTS = "gumbel_mcts"  # Gumbel AlphaZero with Sequential Halving
    EBMO = "ebmo"  # Energy-Based Move Optimization (gradient descent on action embeddings)
    GMO = "gmo"  # Gradient Move Optimization (entropy-guided gradient ascent in move embedding space)
    GMO_V2 = "gmo_v2"  # GMO v2: Enhanced with attention encoder, ensemble optimization, temperature scheduling
    GMO_MCTS = "gmo_mcts"  # GMO-guided MCTS (uses GMO for move priors in tree search)
    GMO_GUMBEL = "gmo_gumbel"  # GMO + Gumbel MCTS (uses GMO value network with Gumbel search)
    IG_GMO = "ig_gmo"  # Experimental: Information-Gain GMO (MI-based exploration + GNN)
    CAGE = "cage"  # Constraint-Aware Graph Energy-based move optimization (GNN + primal-dual)
    IMPROVED_MCTS = "improved_mcts"  # Advanced MCTS with PUCT, progressive widening, transposition tables
    HYBRID_NN = "hybrid_nn"  # Fast heuristic + NN value ranking (5-10x faster than full MCTS)
    GNN = "gnn"  # Graph Neural Network policy (message passing for territory connectivity)
    HYBRID = "hybrid"  # Hybrid CNN-GNN policy (CNN patterns + GNN connectivity)

    # NNUE-based AI types (Dec 2025 - Unified AI Evaluation Architecture)
    NNUE_GUMBEL = "nnue_gumbel"  # NNUE + Gumbel MCTS (native policy or value-derived)
    NNUE_MCTS = "nnue_mcts"  # NNUE + standard MCTS
    NNUE_BRS = "nnue_brs"  # NNUE + Best Reply Search (multiplayer)
    NNUE_MAXN = "nnue_maxn"  # NNUE + MaxN search (multiplayer)


class Position(BaseModel):
    """Board position (2D or 3D for hexagonal)"""
    model_config = ConfigDict(frozen=True)

    x: int
    y: int
    z: Optional[int] = None

    def to_key(self) -> str:
        """Convert position to string key.

        Uses module-level cache for O(1) repeated lookups.
        Profiling showed this method called 314K+ times per game.
        """
        cache_key = (self.x, self.y, self.z)
        cached = _position_key_cache.get(cache_key)
        if cached is not None:
            return cached

        if self.z is not None:
            key = f"{self.x},{self.y},{self.z}"
        else:
            key = f"{self.x},{self.y}"

        _position_key_cache[cache_key] = key
        return key


# Module-level cache for position keys (outside Pydantic model)
_position_key_cache: dict[tuple[int, int, Optional[int]], str] = {}


def clear_position_key_cache() -> None:
    """Clear the position key cache (useful for testing)."""
    _position_key_cache.clear()


class LineInfo(BaseModel):
    """Information about a formed line"""
    model_config = ConfigDict(populate_by_name=True)

    positions: list[Position]
    player: int
    length: int
    direction: Position  # Direction vector


class Territory(BaseModel):
    """Information about a territory region"""
    model_config = ConfigDict(populate_by_name=True)

    spaces: list[Position]
    controlling_player: int = Field(alias="controllingPlayer")
    is_disconnected: bool = Field(alias="isDisconnected")


class RingStack(BaseModel):
    """Ring stack on the board"""
    model_config = ConfigDict(populate_by_name=True)

    position: Position
    rings: list[int]  # Player numbers from bottom to top
    stack_height: int = Field(alias="stackHeight")
    cap_height: int = Field(alias="capHeight")
    controlling_player: int = Field(alias="controllingPlayer")


class MarkerInfo(BaseModel):
    """Marker information"""
    player: int
    position: Position
    type: str  # 'regular' or 'collapsed'


class Player(BaseModel):
    """Player state"""
    model_config = ConfigDict(populate_by_name=True)

    id: str
    username: str
    type: str
    player_number: int = Field(alias="playerNumber")
    is_ready: bool = Field(alias="isReady")
    time_remaining: int = Field(alias="timeRemaining")
    ai_difficulty: Optional[int] = Field(None, alias="aiDifficulty")
    rings_in_hand: int = Field(alias="ringsInHand")
    eliminated_rings: int = Field(alias="eliminatedRings")
    territory_spaces: int = Field(alias="territorySpaces")


class TurnPoints(BaseModel):
    """Points with ``rulesOptions.scoring``, and what the current turn is measured from."""
    model_config = ConfigDict(populate_by_name=True, frozen=True)

    points: tuple[Annotated[int, Field(ge=0)], ...]
    rings_at_turn_start: int = Field(ge=0, alias="ringsAtTurnStart")
    #: Whether the player controlled a stack when the open turn began, in games whose claims or recovery need it
    stack_at_turn_start: Optional[bool] = Field(None, alias="stackAtTurnStart")


class RealMoveCount(BaseModel):
    """Real moves made so far, with ``rulesOptions.realMoves`` (RR-CANON-R174)."""
    model_config = ConfigDict(populate_by_name=True, frozen=True)

    #: Seats whose last turns, one after another, were no real move
    idle: tuple[int, ...] = ()
    #: The only player who made real moves lately, 0 for none, and on how many own turns in a row
    solo: int = Field(0, ge=0)
    solo_turns: int = Field(0, ge=0, alias="soloTurns")
    #: What the open turn is so far
    turn: Optional[Literal["real", "recovery", "recovery-by-choice", "forced", "lost", "lost-by-choice"]] = None


class TimeControl(BaseModel):
    """Time control settings"""
    model_config = ConfigDict(populate_by_name=True)

    initial_time: int = Field(alias="initialTime")
    increment: int
    type: str


class Move(BaseModel):
    """Move representation.

    This mirrors the TypeScript Move type closely enough for the AI
    service to participate in placement, movement, capture, and the
    newer line/territory decision phases:

    - `type` is a MoveType enum.
    - For placement moves, `placement_count` and `placed_on_stack`
      carry the multi-ring and stacking metadata introduced on the
      backend.
    - For capture moves, `capture_target` identifies the overtaken stack.
    - For line/territory decision moves, `formed_lines` and
      `disconnected_regions` allow the Python parity harness to
      construct canonical `process_line` and `choose_territory_option`
      Moves that match the TS engines (legacy alias: `process_territory_region`).
    """
    model_config = ConfigDict(populate_by_name=True, frozen=True)

    id: str
    type: MoveType
    player: int

    # Spatial metadata (both optional for certain move types like
    # forced_elimination or swap_sides).
    from_pos: Optional[Position] = Field(None, alias="from")
    to: Optional[Position] = None

    # Capture metadata
    capture_target: Optional[Position] = Field(None, alias="captureTarget")
    captured_stacks: Optional[tuple[RingStack, ...]] = Field(
        None, alias="capturedStacks"
    )
    capture_chain: Optional[tuple[Position, ...]] = Field(
        None, alias="captureChain"
    )
    overtaken_rings: Optional[tuple[int, ...]] = Field(
        None, alias="overtakenRings"
    )

    # Ring placement specific metadata (optional for non-placement moves)
    placed_on_stack: Optional[bool] = Field(None, alias="placedOnStack")
    placement_count: Optional[int] = Field(None, alias="placementCount")

    # Movement specific
    stack_moved: Optional[RingStack] = Field(None, alias="stackMoved")
    minimum_distance: Optional[int] = Field(None, alias="minimumDistance")
    actual_distance: Optional[int] = Field(None, alias="actualDistance")
    marker_left: Optional[Position] = Field(None, alias="markerLeft")

    # With rulesOptions.leaveRing: the ring that stays behind instead of a marker, "top" or "bottom"
    leaves: Optional[Literal["top", "bottom"]] = None

    # Line / territory metadata for decision phases
    line_index: Optional[int] = Field(None, alias="lineIndex")
    formed_lines: Optional[tuple[LineInfo, ...]] = Field(
        default=None, alias="formedLines"
    )
    collapsed_markers: Optional[tuple[Position, ...]] = Field(
        default=None, alias="collapsedMarkers"
    )
    claimed_territory: Optional[tuple[Territory, ...]] = Field(
        default=None, alias="claimedTerritory"
    )
    disconnected_regions: Optional[tuple[Territory, ...]] = Field(
        default=None, alias="disconnectedRegions"
    )
    # Recovery-specific metadata
    recovery_option: Optional[int] = Field(None, alias="recoveryOption")
    # Recovery mode: which success criterion was met (RR-CANON-R112)
    # "line" (a), "fallback" (b1), or "stack_strike" (b2)
    recovery_mode: Optional[str] = Field(None, alias="recoveryMode")
    # Option 2: the markers to collapse. Option 1: the whole chosen line, only when
    # the slide completes several (RR-CANON-R112).
    collapse_positions: Optional[tuple[Position, ...]] = Field(
        default=None, alias="collapsePositions"
    )
    # Stack position keys from which to extract buried rings (Option 1/fallback/stack_strike).
    # Option 2 uses no extraction (empty list).
    extraction_stacks: Optional[tuple[str, ...]] = Field(
        default=None, alias="extractionStacks"
    )
    # Summary of rings eliminated by this action, grouped per player.
    eliminated_rings: Optional[tuple[dict[str, int], ...]] = Field(
        default=None, alias="eliminatedRings"
    )
    # Elimination context for eliminate_rings_from_stack moves (RR-CANON-R022, R122):
    # - 'line': Eliminate exactly ONE ring (any controlled stack eligible)
    # - 'territory': Eliminate entire cap (any controlled stack eligible, including height-1)
    # - 'forced': Eliminate entire cap (any controlled stack eligible)
    # - 'recovery': Extract exactly ONE buried ring from any stack that contains a buried ring
    #   of the eliminating player (stack need not be controlled by that player)
    elimination_context: Optional[str] = Field(
        default=None, alias="eliminationContext"
    )

    # Timing / ordering (optional for backward compatibility with JSONL imports)
    timestamp: Optional[datetime] = None
    think_time: Optional[int] = Field(default=None, alias="thinkTime")
    move_number: Optional[int] = Field(default=None, alias="moveNumber")

    # Phase at which this move was made (optional - for canonical export/import)
    # This is stored alongside the move to preserve phase information from GPU
    # selfplay exports without requiring full state reconstruction during import.
    phase: Optional[str] = None


class BoardState(BaseModel):
    """Current board state"""
    model_config = ConfigDict(populate_by_name=True)

    type: BoardType
    size: int
    stacks: dict[str, RingStack] = Field(default_factory=dict)
    markers: dict[str, MarkerInfo] = Field(default_factory=dict)
    collapsed_spaces: dict[str, int] = Field(
        default_factory=dict, alias="collapsedSpaces"
    )
    eliminated_rings: dict[str, int] = Field(
        default_factory=dict, alias="eliminatedRings"
    )
    formed_lines: list[LineInfo] = Field(
        default_factory=list, alias="formedLines"
    )
    territories: dict[str, Territory] = Field(
        default_factory=dict, alias="territories"
    )
    #: Spaces where this turn's stack left a ring that it cannot jump, while it may still jump.
    left_rings: tuple[str, ...] | None = Field(None, alias="leftRings")

    @model_serializer(mode="wrap")
    def _without_empty_left_rings(self, handler: Any) -> dict[str, Any]:
        """Nearly every board has none, and the other hosts do not accept null."""
        data = handler(self)
        for name in ("left_rings", "leftRings"):
            if data.get(name, ()) is None:
                del data[name]
        return data

    @model_validator(mode="before")
    @classmethod
    def _refuse_joined_edges(cls, data: Any) -> Any:
        if isinstance(data, dict) and (data.get("edges") or data.get("territoryJoins")):
            raise ValueError("A board with joined edges is not supported by the Python engine")
        return data


class ChainCaptureSegment(BaseModel):
    """Segment of a chain capture"""
    model_config = ConfigDict(populate_by_name=True)

    from_pos: Position = Field(alias="from")
    target: Position
    landing: Position
    captured_cap_height: int = Field(alias="capturedCapHeight")


class ChainCaptureState(BaseModel):
    """State of an ongoing chain capture"""
    model_config = ConfigDict(populate_by_name=True)

    player_number: int = Field(alias="playerNumber")
    start_position: Position = Field(alias="startPosition")
    current_position: Position = Field(alias="currentPosition")
    segments: list[ChainCaptureSegment]
    available_moves: list[Move] = Field(alias="availableMoves")
    visited_positions: list[str] = Field(alias="visitedPositions")


class GameState(BaseModel):
    """Complete game state"""
    model_config = ConfigDict(populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def _chain_from_wire_position(cls, data: Any) -> Any:
        """Rebuild the chain state from the TS wire field.

        The TypeScript server sends a mid-chain position as
        ``chainCapturePosition`` (no ``chainCaptureState``). The model had no
        such field and dropped it, so in the chain_capture phase the rules
        listed every capture on the board instead of continuations from the
        chain's stack, and the AI could choose one the server rejects.
        ``rules.serialization.deserialize_game_state`` already did this; the
        /ai/move request body is parsed by this model directly.
        """
        if not isinstance(data, dict):
            return data
        pos = data.get("chainCapturePosition")
        phase = data.get("currentPhase", data.get("current_phase"))
        if (
            pos
            and str(getattr(phase, "value", phase)) == "chain_capture"
            and not data.get("chainCaptureState")
            and not data.get("chain_capture_state")
        ):
            data = dict(data)
            data["chainCaptureState"] = {
                "playerNumber": data.get("currentPlayer", data.get("current_player", 1)),
                "startPosition": pos,
                "currentPosition": pos,
                "segments": [],
                "availableMoves": [],
                "visitedPositions": [],
            }
        return data

    @model_validator(mode="after")
    def _check_optional_rules(self):
        """Refuse options that this engine does not know instead of playing the normal rules."""
        options = self.rules_options or {}
        for name in ("boardEdges", "territoryJoins"):
            if options.get(name) is not None:
                raise ValueError(f"rulesOptions.{name} (joined edges) is not supported by the Python engine")
        for name, *known in (
            ("scoring", "multiplier"),
            ("territoryClaim", "keep-a-stack", "stack-at-start", "any-when-ahead"),
            ("recovery", "no-placement", "empty-hand", "empty-hand-or-no-stack"),
            ("landTarget", "alone"),
            ("claimStacks", "one-player"),
            ("territoryRules", "land-target"),
            ("realMoves", "played"),
            ("leaveRing", "either", "jumps"),
            ("leftRings", "safe"),
        ):
            if options.get(name) not in (None, *known):
                raise ValueError(f"Unknown rulesOptions.{name}: {options[name]!r}")
        for name in ("pointsTarget", "landSpaces"):
            target = options.get(name)
            if target is not None and (type(target) is not int or not 1 <= target <= 1000):
                raise ValueError(f"rulesOptions.{name} must be a whole number from 1 to 1000, got {target!r}")
        if self.turn_points and len(self.turn_points.points) != len(self.players):
            raise ValueError("turnPoints needs one number for each player")
        return self

    @model_validator(mode="after")
    def _check_turn_evidence(self):
        """Check the versioned snapshot shape. Full replay still verifies its history."""
        options = self.rules_options or {}
        rows = self.turn_evidence
        error = "Invalid turn evidence in saved game"
        if "departureProtocol" in options and (
            (options["departureProtocol"], options.get("turnProtocol"))
            not in (("r185-v1", "explicit-v2"), ("play-on-v1", None))
            or (options["departureProtocol"] == "play-on-v1" and len(self.players) < 3)
        ):
            raise ValueError(error)
        if "turnProtocol" not in options:
            if rows is not None:
                raise ValueError(error)
            return self
        if options["turnProtocol"] != "explicit-v2":
            raise ValueError(error)
        required = self.lps_rounds_required
        if required < 1 or required != options.get("lpsRoundsRequired", required):
            raise ValueError("Invalid LPS round count in saved game")
        active = self.game_status == GameStatus.ACTIVE
        pending = active and self.current_phase != GamePhase.RING_PLACEMENT
        if not rows:
            departed = (options.get("departureProtocol") == "r185-v1" and self.move_history
                        and self.move_history[-1].type in (MoveType.RESIGN, MoveType.TIMEOUT))
            if pending or (active and self.move_history and not departed and self.move_history[-1].type != MoveType.SWAP_SIDES):
                raise ValueError(error)
            return self
        if len(rows) > len(self.players) * required + int(pending or not active):
            raise ValueError(error)
        mask = (1 << len(self.players)) - 1
        for i, (actor, start, available, acted, end, following) in enumerate(rows):
            if (not 1 <= actor <= len(self.players) or not 1 <= start <= mask or not start & (1 << (actor - 1))
                    or available & ~start or acted not in (0, 1)):
                raise ValueError(error)
            if i and rows[i - 1][4:] != (start, available):
                raise ValueError(error)
            if end == -1:
                if following != -1 or i != len(rows)-1 or (active and (not pending or actor != self.current_player)):
                    raise ValueError(error)
            elif end & ~start or following & ~end:
                raise ValueError(error)
        if pending and rows[-1][4] != -1:
            raise ValueError(error)
        return self

    id: str
    board_type: BoardType = Field(alias="boardType")
    rng_seed: Optional[int] = Field(None, alias="rngSeed")
    board: BoardState
    players: list[Player]
    current_phase: GamePhase = Field(alias="currentPhase")
    current_player: int = Field(alias="currentPlayer")
    move_history: list[Move] = Field(default_factory=list, alias="moveHistory")
    time_control: TimeControl = Field(alias="timeControl")
    spectators: list[str] = Field(default_factory=list)
    game_status: GameStatus = Field(alias="gameStatus")
    winner: Optional[int] = None
    created_at: datetime = Field(alias="createdAt")
    last_move_at: datetime = Field(alias="lastMoveAt")
    is_rated: bool = Field(alias="isRated")
    max_players: int = Field(alias="maxPlayers")
    total_rings_in_play: int = Field(alias="totalRingsInPlay")
    total_rings_eliminated: int = Field(alias="totalRingsEliminated")
    victory_threshold: int = Field(alias="victoryThreshold")
    # Legacy: >50% threshold, kept for backward compatibility
    territory_victory_threshold: int = Field(alias="territoryVictoryThreshold")
    # New: floor(totalSpaces / numPlayers) + 1. Victory also requires > opponents combined.
    territory_victory_minimum: Optional[int] = Field(None, alias="territoryVictoryMinimum")
    chain_capture_state: Optional[ChainCaptureState] = Field(
        None,
        alias="chainCaptureState",
    )
    must_move_from_stack_key: Optional[str] = Field(
        None,
        alias="mustMoveFromStackKey",
    )
    zobrist_hash: Optional[int] = Field(None, alias="zobristHash")
    lps_round_index: int = Field(0, alias="lpsRoundIndex")
    lps_current_round_actor_mask: dict[int, bool] = Field(
        default_factory=dict,
        alias="lpsCurrentRoundActorMask",
    )
    lps_exclusive_player_for_completed_round: Optional[int] = Field(
        None,
        alias="lpsExclusivePlayerForCompletedRound",
    )
    lps_current_round_first_player: Optional[int] = Field(
        None,
        alias="lpsCurrentRoundFirstPlayer",
    )
    # Number of consecutive completed rounds where the same player was the
    # exclusive real-action holder. LPS victory requires lps_rounds_required
    # consecutive rounds (default 3).
    lps_consecutive_exclusive_rounds: int = Field(
        0,
        alias="lpsConsecutiveExclusiveRounds",
    )
    # Configurable LPS threshold: how many consecutive exclusive rounds
    # are required for LPS victory. Default is 3 (canonical), can be
    # adjusted for shorter/longer games.
    lps_rounds_required: int = Field(
        3,
        alias="lpsRoundsRequired",
    )
    # The player who has been exclusive for consecutive rounds.
    lps_consecutive_exclusive_player: Optional[int] = Field(
        None,
        alias="lpsConsecutiveExclusivePlayer",
    )
    # One count of last-player-standing rounds per starting seat (RR-CANON-R172):
    # seat -> app.rules.lps_counts.LpsCount. The single-value lps_* fields above
    # report one of them.
    lps_counts: dict[int, LpsCount] = Field(default_factory=dict, alias="lpsCounts")
    # RR-CANON-R172 evidence, present only in explicit-v2 recordings.
    turn_evidence: Optional[list[tuple[StrictInt, StrictInt, StrictInt, StrictInt, StrictInt, StrictInt]]] = Field(
        None, alias="turnEvidence"
    )
    # Optional per-game rules configuration (e.g., swap rule / pie rule).
    # Mirrors the RulesOptions bag in src/shared/types/game.ts; callers
    # currently use this primarily for swapRuleEnabled in 2-player games.
    rules_options: Optional[dict[str, object]] = Field(
        default=None,
        alias="rulesOptions",
    )
    # Only with rulesOptions.scoring, from the first move on.
    turn_points: Optional[TurnPoints] = Field(None, alias="turnPoints")
    real_moves: Optional[RealMoveCount] = Field(None, alias="realMoves")
    # Per RR-CANON-R123: When True, player must choose a stack for line
    # elimination via an explicit eliminate_rings_from_stack move.
    # Set after process_line or choose_line_option (Option 1) applies.
    pending_line_reward_elimination: bool = Field(
        default=False,
        alias="pendingLineRewardElimination",
    )


def _check_wire_stacks(state: GameState) -> GameState:
    """Reject contradictory live requests without guessing a stack's direction.

    The server converts TS stacks exactly once. Flipping on an owner mismatch
    would miss stacks with the same colour at both ends. Leave the separate
    legacy replay reader free to inspect malformed historical positions.
    """
    from ..rules.core import calculate_cap_height

    for key, stack in state.board.stacks.items():
        rings = stack.rings
        if (
            not rings
            or len(rings) != stack.stack_height
            or rings[-1] != stack.controlling_player
            or calculate_cap_height(rings) != stack.cap_height
        ):
            raise ValueError(f"Inconsistent stack at {key}: expected bottom-to-top rings and matching heights")
    return state


WireGameState = Annotated[GameState, AfterValidator(_check_wire_stacks)]


def _check_ai_board(state: GameState) -> GameState:
    require_ai_board(state.board.type)
    require_ai_board(state.board_type)
    return state


#: A state for a computer player, without and with the check of its stacks.
UncheckedAIGameState = Annotated[GameState, AfterValidator(_check_ai_board)]
AIGameState = Annotated[WireGameState, AfterValidator(_check_ai_board)]


class AIConfig(BaseModel):
    """AI configuration.

    This is an internal configuration model for Python AIs and is not part of
    the TS/JSON wire contract, so we keep field names Pythonic and avoid
    aliases that confuse static analysis.

    The ``rng_seed`` field drives per-instance pseudo-random behaviour for all
    AI implementations. When unset, each AI derives a deterministic seed from
    its difficulty and player number so that search and sampling remain
    reproducible. When provided (for example via the `/ai/move` ``seed`` query
    parameter or a `GameState.rngSeed` propagated from the Node backend), this
    value is used directly so that TS and Python can share a single
    cross-language RNG stream for debugging, parity harnesses, and datasets.

    The optional ``heuristic_profile_id`` and ``nn_model_id`` fields allow
    higher-level orchestration (difficulty ladder, training scripts, or
    tournaments) to pin a particular HeuristicAI weight set or neural network
    checkpoint to an AI instance without changing the external difficulty
    ladder contract. When unset, callers fall back to the built-in defaults
    (current v1 heuristics and the default neural-network model path).

    The optional ``heuristic_eval_mode`` field is consulted only by
    :class:`HeuristicAI`. It controls whether the heuristic evaluator runs in
    ``"full"`` mode (all feature tiers enabled, current production default) or
    ``"light"`` mode (structural/global Tier-2 features disabled for faster
    evaluation). When unset or set to an unknown value, HeuristicAI treats the
    mode as ``"full"`` to preserve existing behaviour for all callers that do
    not opt in explicitly.

    The optional ``training_move_sample_limit`` field is consulted only by
    :class:`HeuristicAI` during training/evaluation contexts. When set to a
    positive integer, the AI will randomly sample at most that many moves
    for evaluation instead of evaluating all valid moves. This is intended
    for training performance optimization on large boards where move counts
    can exceed thousands. The sampling is deterministic when ``rng_seed`` is
    provided. This field has NO effect on other AI types (Minimax, MCTS, etc.)
    and NO effect on production game play (only training harnesses set this).
    The optional ``use_neural_net`` flag allows higher-level tooling to
    explicitly disable neural-network-backed evaluation for AIs that support
    it (for example :class:`NeuralNetAI`, :class:`DescentAI`, or MCTS-based
    agents). When set to ``False``, these agents should avoid instantiating
    heavy neural-network models entirely and fall back to pure heuristic
    evaluation. When unset, callers retain the current behaviour (neural nets
    enabled where available).
    """
    model_config = ConfigDict(populate_by_name=True)

    difficulty: int = Field(ge=1, le=10)
    think_time: Optional[int] = None
    # Opt-in wall-clock cap (ms) honoured inside the Gumbel MCTS CPU search;
    # None (default) leaves the search unchanged.
    hard_deadline_ms: Optional[int] = None
    randomness: Optional[float] = Field(None, ge=0, le=1)
    rng_seed: Optional[int] = Field(None, alias="rngSeed")
    heuristic_profile_id: Optional[str] = None
    nn_model_id: Optional[str] = None
    nn_model_version: Optional[str] = Field(
        default=None,
        description=(
            "When provided, specifies the neural network architecture version to use "
            "(e.g., 'v2', 'v3', 'v4', 'v5-heavy', 'v5-heavy-large'). This controls "
            "which model class is instantiated when loading checkpoints. When None, "
            "defaults to 'v2' for backwards compatibility. Required when loading "
            "non-v2 architecture checkpoints (e.g., v5-heavy models)."
        ),
    )
    feature_version: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Optional feature-encoding contract version for neural-network-backed "
            "runtime inference. Training/self-play harnesses set this when a "
            "checkpoint requires a non-default encoder variant, such as hex fv3."
        ),
    )
    nn_state_dict: Optional[dict] = Field(
        default=None,
        description=(
            "When provided, NeuralNetAI loads weights from this in-memory state "
            "dict instead of from disk. This enables zero-disk-IO evaluation for "
            "BackgroundEvaluator and other in-process inference paths. The dict "
            "should be a PyTorch state_dict (parameter name -> tensor mapping). "
            "Takes precedence over nn_model_id when both are set."
        ),
    )
    heuristic_eval_mode: Optional[str] = None
    use_neural_net: Optional[bool] = Field(
        default=None,
        description=(
            "When explicitly set to False, disables neural-network-backed "
            "evaluation for AIs that support it (e.g. DescentAI), forcing "
            "purely heuristic search. When True or None, neural nets remain "
            "enabled subject to model availability and environment flags."
        ),
    )
    use_incremental_search: Optional[bool] = Field(
        default=None,
        description="True: search with make/unmake on MutableGameState "
        "(fast, but its phase model is simplified: a move ends the turn, so "
        "chain captures, lines, territory and their costs are not searched). "
        "False: search with apply_move() (slower, real rules). None: each AI's "
        "default - minimax, descent and MCTS use apply_move (equal-time wins "
        "against make/unmake, Dec 2026: level 4 76-44, level 6 15-6, level 7 "
        "36-21)."
    )
    turn_guard: Optional[Literal["win", "full"]] = Field(
        None,
        alias="turnGuard",
        description="Whole-turn checks in front of any method "
        "(app/ai/turn_guard.py). win: play a win that needs the rest of this "
        "turn. full: also leave out moves that let the opponent win next turn. "
        "None: off.",
    )
    race_scoring: bool = Field(
        False,
        alias="raceScoring",
        description="HeuristicAI and the searches built on it, two players on square8 and hex8. "
        "True: load no value network and value positions by points_value "
        "(app/ai/points_value.py) in games with points, else by the ring race "
        "(static_value in app/ai/turn_race.py). Positions neither covers get "
        "the hand evaluation. On for square8 and hex8 levels 4 to 10 in two-player "
        "games with points (app/ai/points_judgement.py).",
    )
    network_history: Optional[Literal["blank", "copies", "real"]] = Field(
        None,
        alias="networkHistory",
        description="What fills the three earlier positions in the main "
        "network's input (app/ai/position_history.py). real: the positions "
        "before this one, as in training. None: the network's entry in "
        "NETWORK_HISTORY, or else each player's old filling (blank; copies of "
        "the position now for MCTS on hex boards).",
    )
    turn_tactics: Optional[bool] = Field(
        default=None,
        description="DescentAI only. True: before searching, play a win "
        "that needs the rest of this turn (app/ai/turn_tactics.py). None: the "
        "RINGRIFT_DESCENT_TURN_WIN setting (off by default). The opponent-win "
        "safety check is separate (RINGRIFT_DESCENT_TURN_SAFETY, off)."
    )
    training_move_sample_limit: Optional[int] = Field(
        default=None,
        description="When set to a positive integer, HeuristicAI will "
        "randomly sample at most this many moves for evaluation during "
        "training. Set to None (default) to evaluate all moves. Only "
        "affects HeuristicAI in training contexts; other AIs ignore this."
    )
    allow_fresh_weights: bool = Field(
        default=False,
        description=(
            "When True, NeuralNetAI may proceed with randomly initialized "
            "weights when a checkpoint cannot be found or loaded. This is "
            "intended for offline training/experimentation only; production "
            "paths should keep this False so missing models fail loudly and "
            "callers can fall back to heuristic evaluation."
        ),
    )
    weight_noise: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "When set (0.0-1.0), HeuristicAI applies multiplicative noise to "
            "evaluation weights for training diversity. Each WEIGHT_* constant "
            "is multiplied by a factor in [1-noise, 1+noise]. For example, "
            "weight_noise=0.1 means ±10% variation. Uses the AI's per-instance "
            "RNG for reproducibility."
        ),
    )

    # ------------------------------------------------------------------
    # Self-play exploration knobs (internal only).
    #
    # These fields are used by search-based AIs (notably MCTSAI) to enable
    # AlphaZero-style exploration during offline self-play/training runs.
    # They are NOT part of the TS/JSON wire contract.
    # ------------------------------------------------------------------

    self_play: bool = Field(
        default=False,
        description=(
            "When True, enables self-play exploration features in search-based "
            "AIs (e.g., Dirichlet root noise and temperature sampling for MCTS). "
            "Production and evaluation paths should keep this False."
        ),
    )
    root_dirichlet_alpha: Optional[float] = Field(
        default=None,
        ge=0.0,
        description=(
            "Dirichlet alpha parameter for root noise in self-play MCTS. When "
            "None, a board-specific default is used."
        ),
    )
    root_noise_fraction: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Epsilon mix fraction for root Dirichlet noise in self-play MCTS. "
            "When None, defaults to 0.25."
        ),
    )
    temperature: Optional[float] = Field(
        default=None,
        ge=0.0,
        description=(
            "Override temperature for self-play MCTS move sampling. When None, "
            "a default schedule based on move count is used."
        ),
    )
    temperature_cutoff_moves: Optional[int] = Field(
        default=None,
        ge=0,
        description=(
            "Move-count cutoff for high-temperature self-play MCTS. When None, "
            "uses board-specific defaults."
        ),
    )

    # ------------------------------------------------------------------
    # NNUE Policy Model Configuration
    # ------------------------------------------------------------------

    use_policy_ordering: Optional[bool] = Field(
        default=None,
        description=(
            "When True, MinimaxAI uses NNUE policy model for move ordering, "
            "evaluating high-probability moves first for better pruning. "
            "When None, defaults to True for difficulty >= 4 if a policy "
            "model is available."
        ),
    )
    use_nnue_policy_priors: Optional[bool] = Field(
        default=None,
        description=(
            "When True, MCTSAI uses NNUE policy model for move priors when "
            "no neural network is available. Provides informed exploration "
            "guidance without the overhead of a full neural net. "
            "When None, defaults to True when no neural net is loaded."
        ),
    )
    prior_uniform_mix: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Blend factor between policy priors and uniform distribution for MCTS. "
            "0.0 = pure policy priors, 1.0 = pure uniform distribution. "
            "Useful for self-play with value-only models where policy accuracy is low. "
            "When None, defaults to 0.5 in MCTSAI."
        ),
    )

    # ------------------------------------------------------------------
    # Policy-Only AI Configuration
    # ------------------------------------------------------------------

    policy_temperature: Optional[float] = Field(
        default=1.0,
        ge=0.01,
        le=10.0,
        description=(
            "Temperature for policy softmax in policy-only mode. Lower values "
            "(e.g., 0.1) make the policy more deterministic (greedy), higher "
            "values (e.g., 2.0) increase exploration. Default is 1.0."
        ),
    )

    # ------------------------------------------------------------------
    # Gumbel MCTS Configuration
    # ------------------------------------------------------------------

    gumbel_num_sampled_actions: Optional[int] = Field(
        default=16,
        ge=2,
        le=64,
        description=(
            "Number of actions to sample via Gumbel-Top-K at the root for "
            "Gumbel MCTS. Higher values explore more actions but require "
            "more simulations. Default is 16."
        ),
    )
    gumbel_simulation_budget: Optional[int] = Field(
        default=100,
        ge=10,
        le=5000,
        description=(
            "Total simulation budget for Gumbel MCTS Sequential Halving. "
            "Budget is divided across phases to progressively narrow down "
            "the best action. Default is 100. For quality selfplay on large "
            "boards (square19, hexagonal), use 2400. Max 5000."
        ),
    )
    use_gpu_tree: bool = Field(
        default=False,
        description=(
            "When True, uses GPU-accelerated tensor tree MCTS for 170x speedup. "
            "Requires CUDA and uses Structure-of-Arrays tensor tree with batched "
            "heuristic evaluation. Falls back to CPU MCTS on error."
        ),
    )
    gpu_tree_eval_mode: str = Field(
        default="hybrid",
        description=(
            "Evaluation mode for GPU tensor tree MCTS. Options: "
            "'heuristic' (fastest, ~100ms), 'nn' (most accurate, ~1-2s), "
            "'hybrid' (heuristic for phases + NN for final selection, ~300ms). "
            "Only used when use_gpu_tree=True."
        ),
    )
    gumbel_network_tree: bool = Field(
        default=False,
        description=(
            "Gumbel MCTS with use_gpu_tree and a network only. True: search a "
            "real-rules tree below every root move and plan enough simulations "
            "to use the whole think time, whatever RINGRIFT_GUMBEL_TREE_SEARCH, "
            "_TREE_PRIOR, _ROOT_WIDTH, _SIGMA and _RANK_NOISE say. Hex8 "
            "2-player levels 9-10 use it with gpu_tree_eval_mode 'nn'. False: "
            "those settings and their defaults apply."
        ),
    )

    # ------------------------------------------------------------------
    # HybridNN Configuration (fast heuristic + NN value ranking)
    # ------------------------------------------------------------------

    hybrid_top_k: int = Field(
        default=8,
        ge=2,
        le=32,
        description=(
            "Number of top candidate moves to evaluate with NN value head "
            "in HybridNN mode. Higher values increase accuracy but reduce speed. "
            "Default is 8 (good balance of speed and quality)."
        ),
    )
    hybrid_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description=(
            "Temperature for move selection in HybridNN mode. "
            "0.0 = greedy (always pick best), higher = more random. "
            "Default is 0.1 (mostly greedy with slight exploration)."
        ),
    )
    board_type: Optional[str] = Field(
        default=None,
        description=(
            "Board type for AI initialization (e.g., 'square8', 'hex8'). "
            "Used by HybridNNAI and other board-aware AIs. When None, "
            "defaults to 'square8'."
        ),
    )
    num_players: int = Field(
        default=2,
        ge=2,
        le=4,
        description=(
            "Number of players in the game. Used by HybridNNAI and other "
            "player-count-aware AIs. Default is 2."
        ),
    )

    # Hybrid NN + Heuristic Evaluation (RR-CANON-HYBRID-001)
    heuristic_blend_alpha: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "When set, GumbelMCTSAI uses hybrid evaluation blending NN value with "
            "normalized heuristic score. Formula: alpha * nn_value + (1-alpha) * heuristic. "
            "Recommended value: 0.6 (60% NN, 40% heuristic). When None, uses pure NN."
        ),
    )
    heuristic_fallback_enabled: bool = Field(
        default=True,
        description=(
            "When True, GumbelMCTSAI uses heuristic evaluation as fallback when NN "
            "evaluation fails. When False, returns 0.0 on NN failure (legacy behavior)."
        ),
    )

    # ------------------------------------------------------------------
    # Minimax Quiescence Search Configuration (Dec 2025)
    #
    # These fields control quiescence search behavior in MinimaxAI.
    # Quiescence search configuration (Dec 2025)
    #
    # IMPORTANT: Quiescence is DISABLED by default for RingRift because:
    # 1. RingRift has multi-phase turns where "noisy" moves (captures, line
    #    formations) are MANDATORY phase completions, not optional extensions
    # 2. The main search already explores all phases of a turn naturally
    # 3. Quiescence is redundant and wastes computation on large boards
    #
    # Quiescence was designed for chess where captures are optional. In RingRift,
    # the phase machine requires these moves before the turn ends. Enable only
    # for experimentation.
    # ------------------------------------------------------------------

    quiescence_enabled: bool = Field(
        default=False,
        description=(
            "When True, MinimaxAI uses quiescence search at leaf nodes "
            "to explore captures and line formations. DISABLED by default because "
            "RingRift's multi-phase turns make quiescence redundant - the main "
            "search already explores all mandatory phase moves. Enable only for "
            "experimentation or if turn-based depth is disabled."
        ),
    )
    quiescence_depth: Optional[int] = Field(
        default=None,
        ge=0,
        le=5,
        description=(
            "Maximum depth for quiescence search. When None, uses adaptive depth "
            "based on board size: 3 for small boards (<100 cells), 2 for medium "
            "(100-200), 1 for large (>200). Explicit values override this."
        ),
    )
    quiescence_node_limit: Optional[int] = Field(
        default=None,
        ge=100,
        le=100000,
        description=(
            "Maximum nodes to visit in quiescence search across all leaf nodes. "
            "When None, uses a default of 10000 nodes. Helps enforce time limits "
            "on large boards where quiescence can explore thousands of positions."
        ),
    )

    # ------------------------------------------------------------------
    # Turn-Based Depth and Branching Factor Optimization (Dec 2025)
    #
    # RingRift has multi-phase turns where a player may make 5-10+ moves
    # before the turn passes. Traditional per-move depth counting means
    # "depth 3" might only represent 1 actual turn on complex boards.
    # ------------------------------------------------------------------

    turn_based_depth: bool = Field(
        default=True,
        description=(
            "When True (default), MinimaxAI counts depth by turns (player changes) "
            "rather than individual moves. This ensures 'depth 3' means 3 full turns "
            "of lookahead regardless of phase complexity. When False, uses traditional "
            "per-move depth counting where each move decrements depth by 1."
        ),
    )
    max_branching_factor: Optional[int] = Field(
        default=None,
        ge=10,
        le=1000,
        description=(
            "Maximum number of moves to consider at each node. When None, evaluates "
            "all legal moves. When set, uses move ordering (killer moves, policy, "
            "heuristics) to select the top N moves, pruning the rest. Helps manage "
            "large boards (hexagonal: 469 cells) where branching can exceed 100+."
        ),
    )
    forced_move_extension: bool = Field(
        default=True,
        description=(
            "When True (default), positions with only one legal move are handled "
            "instantly without decrementing depth. This accelerates search through "
            "forced sequences (single captures, territory decisions with one option)."
        ),
    )


class LineRewardChoiceOption(str, Enum):
    """Line reward choice options, mirroring TypeScript LineRewardChoice."""
    OPTION_1 = "option_1_collapse_all_and_eliminate"
    OPTION_2 = "option_2_min_collapse_no_elimination"


class LineRewardChoiceRequest(BaseModel):
    """Request model for AI-backed line reward choices.

    This mirrors the core fields of the TypeScript LineRewardChoice plus
    the AI configuration metadata the service needs. GameState is not
    required for the initial implementation but can be added later if we
    want the Python service to make more context-aware decisions.
    """
    model_config = ConfigDict(populate_by_name=True)

    game_state: Optional[AIGameState] = Field(None, alias="gameState")
    player_number: int = Field(alias="playerNumber")
    difficulty: int = Field(ge=1, le=MOST_LEVELS, default=5)
    ai_type: Optional[AIType] = Field(None, alias="aiType")
    options: list[LineRewardChoiceOption]


class LineRewardChoiceResponse(BaseModel):
    """Response model for AI-backed line reward choices."""
    model_config = ConfigDict(populate_by_name=True)

    selected_option: LineRewardChoiceOption = Field(alias="selectedOption")
    ai_type: str = Field(alias="aiType")
    difficulty: int


class RingEliminationChoiceOption(BaseModel):
    """Option for ring elimination choice.

    Mirrors the TypeScript RingEliminationChoice option shape:
    { stackPosition, capHeight, totalHeight }.
    """
    model_config = ConfigDict(populate_by_name=True)

    stack_position: Position = Field(alias="stackPosition")
    cap_height: int = Field(alias="capHeight")
    total_height: int = Field(alias="totalHeight")


class RingEliminationChoiceRequest(BaseModel):
    """Request model for AI-backed ring elimination choices.

    Carries the same metadata as LineRewardChoiceRequest plus the
    ring-elimination specific option list.
    """
    model_config = ConfigDict(populate_by_name=True)

    game_state: Optional[AIGameState] = Field(None, alias="gameState")
    player_number: int = Field(alias="playerNumber")
    difficulty: int = Field(ge=1, le=MOST_LEVELS, default=5)
    ai_type: Optional[AIType] = Field(None, alias="aiType")
    options: list[RingEliminationChoiceOption]


class RingEliminationChoiceResponse(BaseModel):
    """Response model for AI-backed ring elimination choices."""
    model_config = ConfigDict(populate_by_name=True)

    selected_option: RingEliminationChoiceOption = Field(
        alias="selectedOption"
    )
    ai_type: str = Field(alias="aiType")
    difficulty: int


class RegionOrderChoiceOption(BaseModel):
    """Option for region order choice.

    Mirrors the TypeScript RegionOrderChoice option shape:
    { regionId, size, representativePosition }.
    """
    model_config = ConfigDict(populate_by_name=True)

    region_id: str = Field(alias="regionId")
    size: int
    representative_position: Position = Field(alias="representativePosition")


class ProgressSnapshot(BaseModel):
    """
    Canonical, engine-agnostic progress snapshot used for invariant checks
    and history entries. S is defined as markers + collapsed + eliminated.
    """
    markers: int
    collapsed: int
    eliminated: int
    S: int


class RegionOrderChoiceRequest(BaseModel):
    """Request model for AI-backed region order choices."""
    model_config = ConfigDict(populate_by_name=True)

    game_state: Optional[AIGameState] = Field(None, alias="gameState")
    player_number: int = Field(alias="playerNumber")
    difficulty: int = Field(ge=1, le=MOST_LEVELS, default=5)
    ai_type: Optional[AIType] = Field(None, alias="aiType")
    options: list[RegionOrderChoiceOption]


class RegionOrderChoiceResponse(BaseModel):
    """Response model for AI-backed region order choices."""
    model_config = ConfigDict(populate_by_name=True)

    selected_option: RegionOrderChoiceOption = Field(alias="selectedOption")
    ai_type: str = Field(alias="aiType")
    difficulty: int


class LineOrderChoiceLine(BaseModel):
    """Single line option for line_order choice.

    Mirrors the TypeScript LineOrderChoice option shape:
    { lineId, markerPositions }.
    """
    model_config = ConfigDict(populate_by_name=True)

    line_id: str = Field(alias="lineId")
    marker_positions: list[Position] = Field(alias="markerPositions")


class LineOrderChoiceRequest(BaseModel):
    """Request model for AI-backed line order choices.

    Carries the same metadata pattern as other choice requests. The
    current implementation does not require full GameState but accepts
    it for future, more context-aware heuristics.
    """
    model_config = ConfigDict(populate_by_name=True)

    game_state: Optional[AIGameState] = Field(None, alias="gameState")
    player_number: int = Field(alias="playerNumber")
    difficulty: int = Field(ge=1, le=MOST_LEVELS, default=5)
    ai_type: Optional[AIType] = Field(None, alias="aiType")
    options: list[LineOrderChoiceLine]


class LineOrderChoiceResponse(BaseModel):
    """Response model for AI-backed line order choices."""
    model_config = ConfigDict(populate_by_name=True)

    selected_option: LineOrderChoiceLine = Field(alias="selectedOption")
    ai_type: str = Field(alias="aiType")
    difficulty: int


class CaptureDirectionChoiceOption(BaseModel):
    """Option for capture_direction choice.

    Mirrors the TypeScript CaptureDirectionChoice option shape:
    { targetPosition, landingPosition, capturedCapHeight }.
    """
    model_config = ConfigDict(populate_by_name=True)

    target_position: Position = Field(alias="targetPosition")
    landing_position: Position = Field(alias="landingPosition")
    captured_cap_height: int = Field(alias="capturedCapHeight")


class CaptureDirectionChoiceRequest(BaseModel):
    """Request model for AI-backed capture direction choices."""
    model_config = ConfigDict(populate_by_name=True)

    game_state: Optional[AIGameState] = Field(None, alias="gameState")
    player_number: int = Field(alias="playerNumber")
    difficulty: int = Field(ge=1, le=MOST_LEVELS, default=5)
    ai_type: Optional[AIType] = Field(None, alias="aiType")
    options: list[CaptureDirectionChoiceOption]


class CaptureDirectionChoiceResponse(BaseModel):
    """Response model for AI-backed capture direction choices."""
    model_config = ConfigDict(populate_by_name=True)

    selected_option: CaptureDirectionChoiceOption = Field(
        alias="selectedOption"
    )
    ai_type: str = Field(alias="aiType")
    difficulty: int
