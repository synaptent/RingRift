"""GPU batch game state for parallel games.

This module provides the BatchGameState class for GPU-accelerated parallel
game simulation. Extracted from gpu_parallel_games.py for modularity.

December 2025: Extracted as part of R21 refactoring.

BatchGameState is the core data structure that holds:
- Board state tensors (stacks, markers, territory)
- Player state tensors (rings, elimination status)
- Game metadata (phase, turn, winner)
- Move history for training data

All tensors have shape (batch_size, ...) and are stored on GPU.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from app.rules.legacy.move_type_aliases import convert_legacy_move_type
from app.rules.leave_ring import may_leave_rings
from app.rules.core import uses_land_target
from app.rules.multiplier_scoring import one_owner_claims, uses_multiplier_scoring
from app.rules.real_moves import counts_real_moves
from app.utils.victory_type import STALEMATE_TURN_ACTIONS

from .gpu_batch import get_device
from .gpu_game_types import (
    MAX_RING_STACK_DEPTH,
    GamePhase,
    GameStatus,
    MoveType,
)

if TYPE_CHECKING:
    from app.models import GameState

logger = logging.getLogger(__name__)


# =============================================================================
# CPU to GPU MoveType Mapping
# =============================================================================

# Mapping from CPU MoveType string values to GPU MoveType integer values
# CPU MoveType is a string enum, GPU MoveType is an IntEnum
# December 2025: Updated for canonical parity with phase-specific types
_CPU_TO_GPU_MOVE_TYPE = {
    # Placement moves
    'place_ring': MoveType.PLACEMENT,
    'skip_placement': MoveType.SKIP_PLACEMENT,
    'no_placement_action': MoveType.NO_PLACEMENT_ACTION,
    # Movement moves
    'move_stack': MoveType.MOVEMENT,
    'no_movement_action': MoveType.NO_MOVEMENT_ACTION,
    # Capture moves (canonical types)
    'overtaking_capture': MoveType.OVERTAKING_CAPTURE,
    'continue_capture_segment': MoveType.CONTINUE_CAPTURE_SEGMENT,
    'skip_capture': MoveType.SKIP_CAPTURE,
    # Line moves (GPU uses 'process_line' for line formation detection)
    'process_line': MoveType.LINE_FORMATION,  # GPU-CPU interop mapping
    'no_line_action': MoveType.NO_LINE_ACTION,
    'choose_line_option': MoveType.CHOOSE_LINE_OPTION,
    # Territory moves (RR-CANON: use canonical names in new code)
    # NOTE: GPU MoveType lacks a distinct skip_territory_processing; map to NO_TERRITORY_ACTION.
    'skip_territory_processing': MoveType.NO_TERRITORY_ACTION,
    'no_territory_action': MoveType.NO_TERRITORY_ACTION,
    'choose_territory_option': MoveType.CHOOSE_TERRITORY_OPTION,
    'eliminate_rings_from_stack': MoveType.ELIMINATE_RINGS_FROM_STACK,
    # Recovery moves
    'recovery_slide': MoveType.RECOVERY_SLIDE,
    'skip_recovery': MoveType.SKIP_RECOVERY,
    # Other
    'swap_sides': MoveType.SKIP,
    'forced_elimination': MoveType.FORCED_ELIMINATION,
}

# Record types that count as acting for the RR-CANON-R173 last-actor tie-break:
# the types the rules engine counts, plus the legacy generic capture and claim.
GPU_TURN_ACTIONS = tuple(sorted(
    {int(gpu) for cpu, gpu in _CPU_TO_GPU_MOVE_TYPE.items() if cpu in STALEMATE_TURN_ACTIONS}
    | {int(MoveType.CAPTURE), int(MoveType.TERRITORY_CLAIM)}
))


def _cpu_move_type_to_gpu(cpu_move_type: MoveType | str | Any) -> int:
    """Convert CPU MoveType to GPU MoveType integer value."""
    if hasattr(cpu_move_type, 'value'):
        # It's an enum, get the string value
        value = cpu_move_type.value
    else:
        value = cpu_move_type

    value = convert_legacy_move_type(str(value), warn=False)
    gpu_type = _CPU_TO_GPU_MOVE_TYPE.get(value, MoveType.SKIP)
    return int(gpu_type)


# What the last two history columns hold, for the kinds that do not name a captured stack.
_LAST_COLUMNS = {
    MoveType.RECOVERY_SLIDE: "extraction_stack",
    MoveType.LINE_FORMATION: "line_end",
    MoveType.CHOOSE_LINE_OPTION: "line_end",
}


def _last_columns(move_type: int, first: int, second: int) -> dict[str, Any]:
    """Name the last two history columns of a record, or return {} when they are unused."""
    if move_type == MoveType.CHOOSE_TERRITORY_OPTION:
        return {"region_border": first} if first >= 0 else {}
    if first < 0 or second < 0:
        return {}
    return {_LAST_COLUMNS.get(move_type, "capture_target"): (first, second)}


# =============================================================================
# Batch Game State
# =============================================================================


@dataclass
class BatchGameState:
    """Batched game state representation for parallel simulation.

    All tensors have shape (batch_size, ...) and are stored on GPU.
    """

    # Board state: (batch_size, board_size, board_size)
    stack_owner: torch.Tensor      # 0=empty, 1-4=player
    stack_height: torch.Tensor     # 0-5 (total rings in stack)
    cap_height: torch.Tensor       # 0-5 (consecutive top rings of owner's color per RR-CANON-R101)
    ring_under_cap: torch.Tensor   # 0=none, 1-4=player (December 2025 - ownership transfer fix)
    ring_stack: torch.Tensor       # (batch, board_size, board_size, 16) full ring composition bottom-to-top
    marker_owner: torch.Tensor     # 0=none, 1-4=player
    territory_owner: torch.Tensor  # 0=neutral, 1-4=player
    is_collapsed: torch.Tensor     # bool

    # Player state: (batch_size, num_players)
    rings_in_hand: torch.Tensor
    territory_count: torch.Tensor
    is_eliminated: torch.Tensor    # bool
    eliminated_rings: torch.Tensor # Rings LOST BY this player (not for victory check)
    buried_rings: torch.Tensor     # Rings buried in stacks (captured but not removed)
    rings_caused_eliminated: torch.Tensor  # Rings CAUSED TO BE ELIMINATED BY this player (RR-CANON-R060)

    # Game metadata: (batch_size,)
    current_player: torch.Tensor   # 1-4
    current_phase: torch.Tensor    # GamePhase enum
    move_count: torch.Tensor
    game_status: torch.Tensor      # GameStatus enum
    winner: torch.Tensor           # 0=none, 1-4=player
    swap_offered: torch.Tensor     # bool: whether swap_sides (pie rule) was offered to P2

    # Per-turn movement constraint (RR-CANON-R090):
    # When a placement occurs, the subsequent movement/capture must originate
    # from that exact stack. -1 indicates "no constraint".
    must_move_from_y: torch.Tensor  # int16 (batch_size,)
    must_move_from_x: torch.Tensor  # int16 (batch_size,)

    # Capture chain tracking (December 2025 - canonical phases)
    # Track if game is in a capture chain sequence (for CHAIN_CAPTURE phase)
    in_capture_chain: torch.Tensor  # bool (batch_size,)
    capture_chain_depth: torch.Tensor  # int16 (batch_size,) - 0 = no chain

    # Forced elimination detection (December 2025 - RR-CANON-R100)
    # Track if player took a "real" action this turn (placement, movement, capture)
    # If turn ends with no real action and player has stacks → FORCED_ELIMINATION
    turn_had_real_action: torch.Tensor  # bool (batch_size,)

    # Buried ring position tracking (December 2025 - recovery fix)
    # Track how many buried rings each player has at each board position.
    # This enables recovery to correctly decrement stack height when extracting.
    # Shape: (batch_size, num_players + 1, board_size, board_size)
    buried_at: torch.Tensor  # int8 count of buried rings at this position

    # LPS tracking (RR-CANON-R172): tensor mirrors of GameState fields.
    # A round may start at any seat, so one count runs from each starting seat
    # (the ``_by_start`` tensors, index 1 = that seat). The fields without that
    # suffix report the count that is furthest along.
    lps_round_index: torch.Tensor  # int32 (batch_size,)
    lps_current_round_first_player: torch.Tensor  # int8 (batch_size,) 0=unset
    lps_current_round_seen_mask: torch.Tensor  # bool (batch_size, num_players+1)
    lps_current_round_real_action_mask: torch.Tensor  # bool (batch_size, num_players+1)
    lps_exclusive_player_for_completed_round: torch.Tensor  # int8 (batch_size,) 0=none
    lps_consecutive_exclusive_rounds: torch.Tensor  # int16 (batch_size,)
    lps_consecutive_exclusive_player: torch.Tensor  # int8 (batch_size,) 0=none
    lps_seen_by_start: torch.Tensor  # bool (batch_size, num_players+1, num_players+1): [start, player]
    lps_real_action_by_start: torch.Tensor  # bool (batch_size, num_players+1, num_players+1): [start, player]
    lps_exclusive_rounds_by_start: torch.Tensor  # int16 (batch_size, num_players+1)
    lps_exclusive_player_by_start: torch.Tensor  # int8 (batch_size, num_players+1) 0=none

    # RR-CANON-R123: Pending line elimination tracking
    # When True, player must eliminate one ring via explicit move before
    # continuing with line processing. Set after Option 1 line collapse.
    pending_line_elimination: torch.Tensor  # bool (batch_size,)

    # Move history: (batch_size, max_moves, 9)
    # Columns: [move_type, player, from_y, from_x, to_y, to_x, phase, capture_target_y, capture_target_x]
    # -1 indicates unused slot or N/A (e.g., capture_target for non-capture moves)
    # A recovery keeps the stack that paid for it in the last two columns, and a line its
    # other end. A territory region keeps the color of the markers around it in column 7,
    # 0 if it has none: together with the cell in to_y, to_x that names one region.
    # Phase column enables canonical export with phase tracking (December 2025)
    # Capture target columns enable canonical export of capture moves (December 2025)
    move_history: torch.Tensor
    max_history_moves: int

    # LPS configuration: consecutive exclusive rounds required for victory.
    lps_rounds_required: int

    # Configuration
    device: torch.device
    batch_size: int
    board_size: int
    num_players: int

    @classmethod
    def create_batch(
        cls,
        batch_size: int,
        board_size: int = 8,
        num_players: int = 2,
        device: torch.device | None = None,
        max_history_moves: int = 500,
        lps_rounds_required: int = 3,
        rings_per_player: int | None = None,
        board_type: str | None = None,
    ) -> BatchGameState:
        """Create a batch of initialized game states.

        Args:
            batch_size: Number of parallel games
            board_size: Board dimension (8, 19) or hex embedding (25)
            num_players: Number of players (2-4)
            device: GPU device (auto-detected if None)
            max_history_moves: Maximum moves to track in history
            rings_per_player: Starting rings per player (None = board default)
            board_type: Board type string ("square8", "square19", "hex8", "hexagonal").
                        None means hex8 for size 9 and hexagonal for size 25. On hex
                        boards, canvas cells outside the hex are marked as collapsed.

        Returns:
            Initialized BatchGameState with all games ready to start
        """
        if device is None:
            device = get_device()

        # Handle board_size if passed as tuple (e.g., (8, 8) instead of 8)
        if isinstance(board_size, tuple):
            board_size = board_size[0]  # Use first dimension

        # Only the hex boards use these canvas sizes
        if board_type is None:
            board_type = {9: "hex8", 25: "hexagonal"}.get(board_size)

        # Determine starting rings based on board type or size
        if rings_per_player is None:
            if board_type == "hexagonal":
                rings_per_player = 96  # Canonical hex ring count
            elif board_type == "hex8":
                rings_per_player = 18  # Hex8 ring count (parallel to square8)
            elif board_type == "square19":
                rings_per_player = 72  # 19x19 ring count
            elif board_size <= 8:
                rings_per_player = 18
            elif board_size <= 13:
                rings_per_player = 24
            else:
                rings_per_player = 36

        # Create tensors
        state = cls(
            # Board state
            stack_owner=torch.zeros((batch_size, board_size, board_size), dtype=torch.int8, device=device),
            stack_height=torch.zeros((batch_size, board_size, board_size), dtype=torch.int8, device=device),
            cap_height=torch.zeros((batch_size, board_size, board_size), dtype=torch.int8, device=device),
            ring_under_cap=torch.zeros((batch_size, board_size, board_size), dtype=torch.int8, device=device),
            ring_stack=torch.zeros((batch_size, board_size, board_size, MAX_RING_STACK_DEPTH), dtype=torch.int8, device=device),
            marker_owner=torch.zeros((batch_size, board_size, board_size), dtype=torch.int8, device=device),
            territory_owner=torch.zeros((batch_size, board_size, board_size), dtype=torch.int8, device=device),
            is_collapsed=torch.zeros((batch_size, board_size, board_size), dtype=torch.bool, device=device),

            # Player state (index 0 unused, 1-4 for players)
            # Note: rings_in_hand uses int32 because MPS requires it for index_put_ with accumulate=True
            rings_in_hand=torch.zeros((batch_size, num_players + 1), dtype=torch.int32, device=device),
            territory_count=torch.zeros((batch_size, num_players + 1), dtype=torch.int32, device=device),
            is_eliminated=torch.zeros((batch_size, num_players + 1), dtype=torch.bool, device=device),
            eliminated_rings=torch.zeros((batch_size, num_players + 1), dtype=torch.int32, device=device),
            buried_rings=torch.zeros((batch_size, num_players + 1), dtype=torch.int32, device=device),
            rings_caused_eliminated=torch.zeros((batch_size, num_players + 1), dtype=torch.int32, device=device),

            # Game metadata
            current_player=torch.ones(batch_size, dtype=torch.int8, device=device),
            current_phase=torch.full((batch_size,), GamePhase.RING_PLACEMENT, dtype=torch.int8, device=device),
            move_count=torch.zeros(batch_size, dtype=torch.int32, device=device),
            game_status=torch.full((batch_size,), GameStatus.ACTIVE, dtype=torch.int8, device=device),
            winner=torch.zeros(batch_size, dtype=torch.int8, device=device),
            swap_offered=torch.zeros(batch_size, dtype=torch.bool, device=device),

            # Movement constraints
            must_move_from_y=torch.full((batch_size,), -1, dtype=torch.int16, device=device),
            must_move_from_x=torch.full((batch_size,), -1, dtype=torch.int16, device=device),

            # Capture chain tracking (December 2025 - canonical phases)
            in_capture_chain=torch.zeros(batch_size, dtype=torch.bool, device=device),
            capture_chain_depth=torch.zeros(batch_size, dtype=torch.int16, device=device),

            # Forced elimination detection (December 2025 - RR-CANON-R100)
            turn_had_real_action=torch.zeros(batch_size, dtype=torch.bool, device=device),

            # RR-CANON-R123: Pending line elimination tracking
            pending_line_elimination=torch.zeros(batch_size, dtype=torch.bool, device=device),

            # Buried ring position tracking (December 2025 - recovery fix)
            # Changed from bool to int32 to track count of buried rings at each position
            # (MPS backend requires int32 for index_put_ operations)
            buried_at=torch.zeros((batch_size, num_players + 1, board_size, board_size), dtype=torch.int32, device=device),

            # LPS tracking tensors (RR-CANON-R172)
            lps_round_index=torch.zeros(batch_size, dtype=torch.int32, device=device),
            lps_current_round_first_player=torch.zeros(batch_size, dtype=torch.int8, device=device),
            lps_current_round_seen_mask=torch.zeros((batch_size, num_players + 1), dtype=torch.bool, device=device),
            lps_current_round_real_action_mask=torch.zeros((batch_size, num_players + 1), dtype=torch.bool, device=device),
            lps_exclusive_player_for_completed_round=torch.zeros(batch_size, dtype=torch.int8, device=device),
            lps_consecutive_exclusive_rounds=torch.zeros(batch_size, dtype=torch.int16, device=device),
            lps_consecutive_exclusive_player=torch.zeros(batch_size, dtype=torch.int8, device=device),
            lps_seen_by_start=torch.zeros((batch_size, num_players + 1, num_players + 1), dtype=torch.bool, device=device),
            lps_real_action_by_start=torch.zeros((batch_size, num_players + 1, num_players + 1), dtype=torch.bool, device=device),
            lps_exclusive_rounds_by_start=torch.zeros((batch_size, num_players + 1), dtype=torch.int16, device=device),
            lps_exclusive_player_by_start=torch.zeros((batch_size, num_players + 1), dtype=torch.int8, device=device),

            # Move history (9 columns: move_type, player, from_y, from_x, to_y, to_x, phase, capture_target_y, capture_target_x)
            move_history=torch.full((batch_size, max_history_moves, 9), -1, dtype=torch.int16, device=device),
            max_history_moves=max_history_moves,

            # LPS configuration
            lps_rounds_required=lps_rounds_required,

            # Configuration
            device=device,
            batch_size=batch_size,
            board_size=board_size,
            num_players=num_players,
        )

        # Initialize rings per player
        for p in range(1, num_players + 1):
            state.rings_in_hand[:, p] = rings_per_player

        # Mark hex out-of-bounds cells as collapsed if using hexagonal board
        if board_type in ("hexagonal", "hex8"):
            # Hexagonal boards use a grid with corners cut off
            # hexagonal: radius 12, 25x25 grid, 469 cells
            # hex8: radius 4, 9x9 grid, 61 cells
            radius = center = board_size // 2
            for r in range(board_size):
                for c in range(board_size):
                    # Axial distance from center for hex grid
                    dr = r - center
                    dc = c - center
                    # Hex distance
                    hex_dist = max(abs(dr), abs(dc), abs(dr + dc))
                    if hex_dist > radius:
                        state.is_collapsed[:, r, c] = True

        return state

    def clone(self) -> BatchGameState:
        """Create a deep copy of this BatchGameState.

        All tensors are cloned to new memory, allowing independent modification.
        This is essential for MCTS tree branch simulation.

        Returns:
            New BatchGameState with copied tensors
        """
        return BatchGameState(
            # Board state
            stack_owner=self.stack_owner.clone(),
            stack_height=self.stack_height.clone(),
            cap_height=self.cap_height.clone(),
            ring_under_cap=self.ring_under_cap.clone(),
            ring_stack=self.ring_stack.clone(),
            marker_owner=self.marker_owner.clone(),
            territory_owner=self.territory_owner.clone(),
            is_collapsed=self.is_collapsed.clone(),

            # Player state
            rings_in_hand=self.rings_in_hand.clone(),
            territory_count=self.territory_count.clone(),
            is_eliminated=self.is_eliminated.clone(),
            eliminated_rings=self.eliminated_rings.clone(),
            buried_rings=self.buried_rings.clone(),
            rings_caused_eliminated=self.rings_caused_eliminated.clone(),

            # Game metadata
            current_player=self.current_player.clone(),
            current_phase=self.current_phase.clone(),
            move_count=self.move_count.clone(),
            game_status=self.game_status.clone(),
            winner=self.winner.clone(),
            swap_offered=self.swap_offered.clone(),

            # Movement constraints
            must_move_from_y=self.must_move_from_y.clone(),
            must_move_from_x=self.must_move_from_x.clone(),

            # Capture chain tracking
            in_capture_chain=self.in_capture_chain.clone(),
            capture_chain_depth=self.capture_chain_depth.clone(),

            # Forced elimination
            turn_had_real_action=self.turn_had_real_action.clone(),

            # Pending line elimination
            pending_line_elimination=self.pending_line_elimination.clone(),

            # Buried ring tracking
            buried_at=self.buried_at.clone(),

            # LPS tracking
            lps_round_index=self.lps_round_index.clone(),
            lps_current_round_first_player=self.lps_current_round_first_player.clone(),
            lps_current_round_seen_mask=self.lps_current_round_seen_mask.clone(),
            lps_current_round_real_action_mask=self.lps_current_round_real_action_mask.clone(),
            lps_exclusive_player_for_completed_round=self.lps_exclusive_player_for_completed_round.clone(),
            lps_consecutive_exclusive_rounds=self.lps_consecutive_exclusive_rounds.clone(),
            lps_consecutive_exclusive_player=self.lps_consecutive_exclusive_player.clone(),
            lps_seen_by_start=self.lps_seen_by_start.clone(),
            lps_real_action_by_start=self.lps_real_action_by_start.clone(),
            lps_exclusive_rounds_by_start=self.lps_exclusive_rounds_by_start.clone(),
            lps_exclusive_player_by_start=self.lps_exclusive_player_by_start.clone(),

            # Move history
            move_history=self.move_history.clone(),
            max_history_moves=self.max_history_moves,

            # LPS configuration
            lps_rounds_required=self.lps_rounds_required,

            # Configuration
            device=self.device,
            batch_size=self.batch_size,
            board_size=self.board_size,
            num_players=self.num_players,
        )

    def expand_to_batch(self, n_copies: int) -> BatchGameState:
        """Expand single game state to a batch of n_copies identical states.

        Useful for MCTS when simulating multiple rollouts from the same position.

        Args:
            n_copies: Number of copies to create

        Returns:
            BatchGameState with batch_size = n_copies, all identical to self[0]
        """
        if self.batch_size != 1:
            raise ValueError(f"expand_to_batch requires batch_size=1, got {self.batch_size}")
        if isinstance(n_copies, bool) or not isinstance(n_copies, int) or n_copies < 1:
            raise ValueError(f"n_copies must be a positive integer, got {n_copies!r}")

        return BatchGameState(
            # Board state - expand along batch dimension
            stack_owner=self.stack_owner.expand(n_copies, -1, -1).clone(),
            stack_height=self.stack_height.expand(n_copies, -1, -1).clone(),
            cap_height=self.cap_height.expand(n_copies, -1, -1).clone(),
            ring_under_cap=self.ring_under_cap.expand(n_copies, -1, -1).clone(),
            ring_stack=self.ring_stack.expand(n_copies, -1, -1, -1).clone(),
            marker_owner=self.marker_owner.expand(n_copies, -1, -1).clone(),
            territory_owner=self.territory_owner.expand(n_copies, -1, -1).clone(),
            is_collapsed=self.is_collapsed.expand(n_copies, -1, -1).clone(),

            # Player state
            rings_in_hand=self.rings_in_hand.expand(n_copies, -1).clone(),
            territory_count=self.territory_count.expand(n_copies, -1).clone(),
            is_eliminated=self.is_eliminated.expand(n_copies, -1).clone(),
            eliminated_rings=self.eliminated_rings.expand(n_copies, -1).clone(),
            buried_rings=self.buried_rings.expand(n_copies, -1).clone(),
            rings_caused_eliminated=self.rings_caused_eliminated.expand(n_copies, -1).clone(),

            # Game metadata
            current_player=self.current_player.expand(n_copies).clone(),
            current_phase=self.current_phase.expand(n_copies).clone(),
            move_count=self.move_count.expand(n_copies).clone(),
            game_status=self.game_status.expand(n_copies).clone(),
            winner=self.winner.expand(n_copies).clone(),
            swap_offered=self.swap_offered.expand(n_copies).clone(),

            # Movement constraints
            must_move_from_y=self.must_move_from_y.expand(n_copies).clone(),
            must_move_from_x=self.must_move_from_x.expand(n_copies).clone(),

            # Capture chain tracking
            in_capture_chain=self.in_capture_chain.expand(n_copies).clone(),
            capture_chain_depth=self.capture_chain_depth.expand(n_copies).clone(),

            # Forced elimination
            turn_had_real_action=self.turn_had_real_action.expand(n_copies).clone(),

            # Pending line elimination
            pending_line_elimination=self.pending_line_elimination.expand(n_copies).clone(),

            # Buried ring tracking
            buried_at=self.buried_at.expand(n_copies, -1, -1, -1).clone(),

            # LPS tracking
            lps_round_index=self.lps_round_index.expand(n_copies).clone(),
            lps_current_round_first_player=self.lps_current_round_first_player.expand(n_copies).clone(),
            lps_current_round_seen_mask=self.lps_current_round_seen_mask.expand(n_copies, -1).clone(),
            lps_current_round_real_action_mask=self.lps_current_round_real_action_mask.expand(n_copies, -1).clone(),
            lps_exclusive_player_for_completed_round=self.lps_exclusive_player_for_completed_round.expand(n_copies).clone(),
            lps_consecutive_exclusive_rounds=self.lps_consecutive_exclusive_rounds.expand(n_copies).clone(),
            lps_consecutive_exclusive_player=self.lps_consecutive_exclusive_player.expand(n_copies).clone(),
            lps_seen_by_start=self.lps_seen_by_start.expand(n_copies, -1, -1).clone(),
            lps_real_action_by_start=self.lps_real_action_by_start.expand(n_copies, -1, -1).clone(),
            lps_exclusive_rounds_by_start=self.lps_exclusive_rounds_by_start.expand(n_copies, -1).clone(),
            lps_exclusive_player_by_start=self.lps_exclusive_player_by_start.expand(n_copies, -1).clone(),

            # Move history
            move_history=self.move_history.expand(n_copies, -1, -1).clone(),
            max_history_moves=self.max_history_moves,

            # LPS configuration
            lps_rounds_required=self.lps_rounds_required,

            # Configuration
            device=self.device,
            batch_size=n_copies,
            board_size=self.board_size,
            num_players=self.num_players,
        )

    @classmethod
    def from_single_game(
        cls,
        game_state: GameState,
        device: torch.device | None = None,
        max_history_moves: int = 500,
        lps_rounds_required: int = 3,
    ) -> BatchGameState:
        """Create a BatchGameState from a single CPU GameState.

        Args:
            game_state: CPU GameState to convert
            device: GPU device (auto-detected if None)
            max_history_moves: Maximum moves to track in history

        Returns:
            BatchGameState with batch_size=1 matching the input state
        """
        if device is None:
            device = get_device()

        # Delegate to from_game_states for the actual conversion
        return cls.from_game_states([game_state], device, max_history_moves, lps_rounds_required)

    @classmethod
    def from_game_states(
        cls,
        game_states: list[GameState],
        device: torch.device | None = None,
        max_history_moves: int = 500,
        lps_rounds_required: int = 3,
    ) -> BatchGameState:
        """Create a BatchGameState from multiple CPU GameStates.

        Args:
            game_states: List of CPU GameStates to convert
            device: GPU device (auto-detected if None)
            max_history_moves: Maximum moves to track in history

        Returns:
            BatchGameState with batch_size=len(game_states)
        """
        if device is None:
            device = get_device()

        if not game_states:
            raise ValueError("game_states list cannot be empty")
        if any(
            uses_multiplier_scoring(state) or one_owner_claims(state) or uses_land_target(state.rules_options)
            or counts_real_moves(state) or may_leave_rings(state)
            or any((state.rules_options or {}).get(name) for name in ("territoryClaim", "recovery", "landSpaces"))
            for state in game_states
        ):
            raise ValueError(
                "The GPU engine does not know rulesOptions.scoring, territoryClaim, recovery, landTarget, landSpaces, "
                "claimStacks, territoryRules, realMoves and leaveRing"
            )

        from app.models import BoardType, require_ai_board
        from app.rules.core import get_rings_per_player

        batch_size = len(game_states)
        first_game = game_states[0]
        require_ai_board(first_game.board.type)
        board_size = first_game.board.size
        # Get num_players from max_players attribute or count active players
        num_players = first_game.max_players if hasattr(first_game, 'max_players') else len(first_game.players)

        # Detect board type string from enum
        board_type_str = None
        board_type_enum = first_game.board_type if hasattr(first_game, 'board_type') else first_game.board.type
        if board_type_enum == BoardType.HEXAGONAL:
            board_type_str = "hexagonal"
        elif board_type_enum == BoardType.HEX8:
            board_type_str = "hex8"
        elif board_type_enum == BoardType.SQUARE19:
            board_type_str = "square19"
        else:
            board_type_str = "square8"

        # Get rings per player from rules
        rings_per_player = get_rings_per_player(board_type_enum)

        # Create empty batch
        batch = cls.create_batch(
            batch_size=batch_size,
            board_size=board_size,
            num_players=num_players,
            device=device,
            max_history_moves=max_history_moves,
            lps_rounds_required=lps_rounds_required,
            rings_per_player=rings_per_player,
            board_type=board_type_str,
        )

        # For hex boards, compute radius for cube→canvas coordinate conversion
        is_hex = board_type_enum in (BoardType.HEXAGONAL, BoardType.HEX8)
        radius = (board_size - 1) // 2 if is_hex else 0

        def parse_position_key(key: str) -> tuple[int, int]:
            """Parse position key to (row, col) tensor indices.

            For hex boards: key is 'x,y,z' in cube coords, convert to canvas (row, col)
            For square boards: key is 'col,row' in canvas coords
            """
            parts = key.split(',')
            if len(parts) == 3:
                # Cube coords: x,y,z where x+y+z=0
                cube_x, cube_y = int(parts[0]), int(parts[1])
                col = cube_x + radius
                row = cube_y + radius
                return row, col
            else:
                # Square boards: key is 'col,row' (x,y format)
                return int(parts[1]), int(parts[0])

        # Copy state from each game
        for g, game_state in enumerate(game_states):
            board = game_state.board

            # Copy stacks from dictionary
            for pos_key, stack in board.stacks.items():
                row, col = parse_position_key(pos_key)
                batch.stack_owner[g, row, col] = stack.controlling_player
                batch.stack_height[g, row, col] = stack.stack_height
                batch.cap_height[g, row, col] = stack.cap_height
                # Copy full ring composition (December 2025 - ring_stack tensor)
                if hasattr(stack, 'rings') and stack.rings:
                    rings_seq = list(stack.rings)
                    for i, ring_owner in enumerate(rings_seq):
                        if i < MAX_RING_STACK_DEPTH:
                            batch.ring_stack[g, row, col, i] = ring_owner
                    # Populate ring_under_cap and buried_at for recovery / capture parity
                    cap_h = int(stack.cap_height)
                    below_cap = rings_seq[:-cap_h] if 0 < cap_h < len(rings_seq) else []
                    if below_cap:
                        batch.ring_under_cap[g, row, col] = below_cap[-1]
                        for buried_owner in below_cap:
                            if 1 <= buried_owner <= num_players:
                                batch.buried_at[g, buried_owner, row, col] += 1

            # Copy collapsed spaces
            for pos_key, territory_owner in board.collapsed_spaces.items():
                row, col = parse_position_key(pos_key)
                batch.is_collapsed[g, row, col] = True
                if territory_owner and territory_owner > 0:
                    batch.territory_owner[g, row, col] = territory_owner
                    batch.territory_count[g, territory_owner] += 1

            # Copy markers if present
            for pos_key, marker_info in board.markers.items():
                row, col = parse_position_key(pos_key)
                if hasattr(marker_info, 'player'):
                    batch.marker_owner[g, row, col] = marker_info.player
                elif hasattr(marker_info, 'owner'):
                    batch.marker_owner[g, row, col] = marker_info.owner

            # Copy territories if present
            for pos_key, territory in board.territories.items():
                row, col = parse_position_key(pos_key)
                if hasattr(territory, 'owner') and territory.owner > 0:
                    batch.territory_owner[g, row, col] = territory.owner

            # Copy player state - players is a list, find by player_number
            for player in game_state.players:
                p = player.player_number
                if 1 <= p <= num_players:
                    batch.rings_in_hand[g, p] = player.rings_in_hand
                    # Check for is_eliminated attribute (may not exist in all versions)
                    if hasattr(player, 'is_eliminated'):
                        batch.is_eliminated[g, p] = player.is_eliminated
                    if hasattr(player, 'buried_rings'):
                        batch.buried_rings[g, p] = player.buried_rings
                    if hasattr(player, 'territory_spaces'):
                        batch.territory_count[g, p] = player.territory_spaces

            batch.set_eliminated_rings(g, game_state)

            # Copy game metadata
            batch.current_player[g] = game_state.current_player
            batch.move_count[g] = len(game_state.move_history)

            # Map phase from CPU to GPU enum (December 2025: canonical phase mapping)
            from app.models import GamePhase as CPUGamePhase
            phase_map = {
                CPUGamePhase.RING_PLACEMENT: GamePhase.RING_PLACEMENT,
                CPUGamePhase.MOVEMENT: GamePhase.MOVEMENT,
                CPUGamePhase.CAPTURE: GamePhase.CAPTURE,
                CPUGamePhase.CHAIN_CAPTURE: GamePhase.CHAIN_CAPTURE,
                CPUGamePhase.LINE_PROCESSING: GamePhase.LINE_PROCESSING,
                CPUGamePhase.TERRITORY_PROCESSING: GamePhase.TERRITORY_PROCESSING,
                CPUGamePhase.FORCED_ELIMINATION: GamePhase.FORCED_ELIMINATION,
                CPUGamePhase.GAME_OVER: GamePhase.GAME_OVER,
            }
            batch.current_phase[g] = phase_map.get(game_state.current_phase, GamePhase.RING_PLACEMENT)

            # Game status
            if game_state.winner:
                batch.game_status[g] = GameStatus.COMPLETED
                batch.winner[g] = game_state.winner
            else:
                batch.game_status[g] = GameStatus.ACTIVE

            # Copy must_move_from constraint if present
            if hasattr(game_state, 'must_move_from') and game_state.must_move_from:
                batch.must_move_from_y[g] = game_state.must_move_from[0]
                batch.must_move_from_x[g] = game_state.must_move_from[1]
            elif getattr(game_state, 'must_move_from_stack_key', None):
                m_row, m_col = parse_position_key(game_state.must_move_from_stack_key)
                batch.must_move_from_y[g] = m_row
                batch.must_move_from_x[g] = m_col

            # Copy LPS tracking state if present
            if hasattr(game_state, 'lps_round_index'):
                batch.lps_round_index[g] = game_state.lps_round_index
            if hasattr(game_state, 'lps_current_round_first_player') and game_state.lps_current_round_first_player:
                batch.lps_current_round_first_player[g] = game_state.lps_current_round_first_player
            if hasattr(game_state, 'lps_current_round_seen'):
                for p in game_state.lps_current_round_seen:
                    batch.lps_current_round_seen_mask[g, p] = True
            if hasattr(game_state, 'lps_current_round_real_action'):
                for p in game_state.lps_current_round_real_action:
                    batch.lps_current_round_real_action_mask[g, p] = True
            if hasattr(game_state, 'lps_exclusive_player_for_completed_round') and game_state.lps_exclusive_player_for_completed_round:
                batch.lps_exclusive_player_for_completed_round[g] = game_state.lps_exclusive_player_for_completed_round
            if hasattr(game_state, 'lps_consecutive_exclusive_rounds'):
                batch.lps_consecutive_exclusive_rounds[g] = game_state.lps_consecutive_exclusive_rounds
            if hasattr(game_state, 'lps_consecutive_exclusive_player') and game_state.lps_consecutive_exclusive_player:
                batch.lps_consecutive_exclusive_player[g] = game_state.lps_consecutive_exclusive_player
            # The engine keeps one count, from one starting seat. The others start afresh.
            start = getattr(game_state, 'lps_current_round_first_player', None)
            if start:
                for p, had_real_action in (getattr(game_state, 'lps_current_round_actor_mask', None) or {}).items():
                    batch.lps_seen_by_start[g, start, int(p)] = True
                    batch.lps_real_action_by_start[g, start, int(p)] = bool(had_real_action)
                batch.lps_exclusive_rounds_by_start[g, start] = batch.lps_consecutive_exclusive_rounds[g]
                batch.lps_exclusive_player_by_start[g, start] = batch.lps_consecutive_exclusive_player[g]

            # Copy move history (columns: [move_type, player, from_y, from_x, to_y, to_x, phase, cap_y, cap_x])
            for i, move in enumerate(game_state.move_history[:max_history_moves]):
                # Convert CPU MoveType (string enum) to GPU MoveType (int enum)
                batch.move_history[g, i, 0] = _cpu_move_type_to_gpu(move.type)
                batch.move_history[g, i, 1] = move.player
                if move.from_pos:
                    fx = move.from_pos.x if hasattr(move.from_pos, 'x') else move.from_pos[0]
                    fy = move.from_pos.y if hasattr(move.from_pos, 'y') else move.from_pos[1]
                    batch.move_history[g, i, 2] = (fy + radius) if is_hex else fy
                    batch.move_history[g, i, 3] = (fx + radius) if is_hex else fx
                # Move uses 'to' field, not 'to_pos'
                if move.to:
                    tx = move.to.x if hasattr(move.to, 'x') else move.to[0]
                    ty = move.to.y if hasattr(move.to, 'y') else move.to[1]
                    batch.move_history[g, i, 4] = (ty + radius) if is_hex else ty
                    batch.move_history[g, i, 5] = (tx + radius) if is_hex else tx
                # Copy capture_target into columns 7-8 if present
                cap_target = getattr(move, 'capture_target', None)
                if cap_target is not None:
                    cx = cap_target.x if hasattr(cap_target, 'x') else cap_target[0]
                    cy = cap_target.y if hasattr(cap_target, 'y') else cap_target[1]
                    batch.move_history[g, i, 7] = (cy + radius) if is_hex else cy
                    batch.move_history[g, i, 8] = (cx + radius) if is_hex else cx
                # Copy phase from move if present (column 6) - December 2025: canonical mapping
                if hasattr(move, 'phase') and move.phase is not None:
                    # Map CPU phase to GPU phase (canonical phases)
                    # move.phase is str, convert to CPUGamePhase for lookup
                    from app.models import GamePhase as CPUGamePhase
                    try:
                        cpu_phase = CPUGamePhase(move.phase)
                    except ValueError:
                        cpu_phase = CPUGamePhase.RING_PLACEMENT
                    move_phase_map = {
                        CPUGamePhase.RING_PLACEMENT: GamePhase.RING_PLACEMENT,
                        CPUGamePhase.MOVEMENT: GamePhase.MOVEMENT,
                        CPUGamePhase.CAPTURE: GamePhase.CAPTURE,
                        CPUGamePhase.CHAIN_CAPTURE: GamePhase.CHAIN_CAPTURE,
                        CPUGamePhase.LINE_PROCESSING: GamePhase.LINE_PROCESSING,
                        CPUGamePhase.TERRITORY_PROCESSING: GamePhase.TERRITORY_PROCESSING,
                        CPUGamePhase.FORCED_ELIMINATION: GamePhase.FORCED_ELIMINATION,
                        CPUGamePhase.GAME_OVER: GamePhase.GAME_OVER,
                    }
                    batch.move_history[g, i, 6] = move_phase_map.get(cpu_phase, GamePhase.RING_PLACEMENT)

        return batch

    def set_eliminated_rings(self, game_idx: int, game_state: GameState) -> None:
        """Fill both elimination counts of one game from the engine's state.

        The engine's ``eliminated_rings`` is the victory count: rings this player
        removed, whoever owned them. It keeps no count of rings a player lost, so
        those are the rings that are neither on the board nor in hand.
        """
        from app.rules.core import get_rings_per_player

        supply = get_rings_per_player(game_state.board.type)
        on_board: dict[int, int] = {}
        for stack in game_state.board.stacks.values():
            for owner in stack.rings or ():
                on_board[owner] = on_board.get(owner, 0) + 1
        for player in game_state.players:
            p = player.player_number
            if 1 <= p <= self.num_players:
                self.rings_caused_eliminated[game_idx, p] = player.eliminated_rings
                self.eliminated_rings[game_idx, p] = max(0, supply - player.rings_in_hand - on_board.get(p, 0))

    def to_game_state(self, game_idx: int) -> GameState:
        """Convert a single game from the batch back to a CPU GameState.

        Args:
            game_idx: Index of the game in the batch

        Returns:
            CPU GameState matching the batch state for shadow validation
        """
        from datetime import datetime

        from app.models import (
            BoardState,
            BoardType,
            GamePhase as CPUGamePhase,
            GameState,
            GameStatus as CPUGameStatus,
            MarkerInfo,
            Player,
            Position,
            RingStack,
            TimeControl,
        )
        from app.rules.core import get_rings_per_player, infer_total_rings_in_play

        # Determine board type from size
        if self.board_size == 19:
            board_type = BoardType.SQUARE19
        elif self.board_size == 25:
            board_type = BoardType.HEXAGONAL
        elif self.board_size == 9:
            board_type = BoardType.HEX8
        else:
            board_type = BoardType.SQUARE8

        rings_per_player = get_rings_per_player(board_type)

        # Pre-extract numpy arrays for this game to avoid repeated .item() calls
        # This provides ~10x speedup for to_game_state() (Dec 2025 optimization)
        stack_owner_np = self.stack_owner[game_idx].cpu().numpy()
        stack_height_np = self.stack_height[game_idx].cpu().numpy()
        cap_height_np = self.cap_height[game_idx].cpu().numpy()
        ring_stack_np = self.ring_stack[game_idx].cpu().numpy()
        marker_owner_np = self.marker_owner[game_idx].cpu().numpy()
        is_collapsed_np = self.is_collapsed[game_idx].cpu().numpy()
        territory_owner_np = self.territory_owner[game_idx].cpu().numpy()

        # Build stacks dict from pre-extracted numpy arrays
        stacks: dict[str, RingStack] = {}
        markers: dict[str, MarkerInfo] = {}
        collapsed_spaces: dict[str, int] = {}

        # For hex boards, compute radius for canvas→cube coordinate conversion
        # Cube coords use x,y,z where x+y+z=0 and each in [-radius, radius]
        is_hex = board_type in (BoardType.HEXAGONAL, BoardType.HEX8)
        radius = (self.board_size - 1) // 2 if is_hex else 0

        # Populate stacks, markers, and collapsed spaces by scanning only occupied
        # cells (np.argwhere preserves exact row-major order and skips empty cells).
        for row, col in np.argwhere((stack_owner_np > 0) & (stack_height_np > 0)).tolist():
            if is_hex:
                cube_x = col - radius
                cube_y = row - radius
                cube_z = -cube_x - cube_y
                pos_key = f"{cube_x},{cube_y},{cube_z}"
                position = Position(x=cube_x, y=cube_y, z=cube_z)
            else:
                pos_key = f"{col},{row}"
                position = Position(x=col, y=row)

            owner = int(stack_owner_np[row, col])
            height = int(stack_height_np[row, col])
            cap_h = int(cap_height_np[row, col])
            ring_row = ring_stack_np[row, col, :height].tolist()
            rings = [r if r > 0 else owner for r in ring_row]

            stacks[pos_key] = RingStack(
                position=position,
                rings=rings,
                stackHeight=height,
                capHeight=cap_h,
                controllingPlayer=owner,
            )

        for row, col in np.argwhere(marker_owner_np > 0).tolist():
            if is_hex:
                cube_x = col - radius
                cube_y = row - radius
                cube_z = -cube_x - cube_y
                pos_key = f"{cube_x},{cube_y},{cube_z}"
                position = Position(x=cube_x, y=cube_y, z=cube_z)
            else:
                pos_key = f"{col},{row}"
                position = Position(x=col, y=row)

            markers[pos_key] = MarkerInfo(
                player=int(marker_owner_np[row, col]),
                position=position,
                type="regular",
            )

        for row, col in np.argwhere(is_collapsed_np & (territory_owner_np > 0)).tolist():
            if is_hex:
                cube_x = col - radius
                cube_y = row - radius
                cube_z = -cube_x - cube_y
                pos_key = f"{cube_x},{cube_y},{cube_z}"
            else:
                pos_key = f"{col},{row}"
            collapsed_spaces[pos_key] = int(territory_owner_np[row, col])

        # Create BoardState
        board = BoardState(
            type=board_type,
            size=self.board_size,
            stacks=stacks,
            markers=markers,
            collapsedSpaces=collapsed_spaces,
        )

        # Pre-extract player arrays and scalar values in batched transfers
        # The engine's eliminated_rings is the victory count (rings this player removed).
        eliminated_rings_np = self.rings_caused_eliminated[game_idx].cpu().numpy()
        rings_in_hand_np = self.rings_in_hand[game_idx].cpu().numpy()
        territory_count_np = self.territory_count[game_idx].cpu().numpy()
        lps_action_mask_np = self.lps_current_round_real_action_mask[game_idx].cpu().numpy()

        # Stack all 9 scalar fields into a single GPU→CPU sync
        (
            gpu_phase_val,
            gpu_status,
            winner_val,
            current_player_val,
            mmy,
            mmx,
            lps_round_idx,
            lps_first_player,
            lps_excl,
        ) = torch.stack(
            (
                self.current_phase[game_idx].to(torch.int32),
                self.game_status[game_idx].to(torch.int32),
                self.winner[game_idx].to(torch.int32),
                self.current_player[game_idx].to(torch.int32),
                self.must_move_from_y[game_idx].to(torch.int32),
                self.must_move_from_x[game_idx].to(torch.int32),
                self.lps_round_index[game_idx].to(torch.int32),
                self.lps_current_round_first_player[game_idx].to(torch.int32),
                self.lps_exclusive_player_for_completed_round[game_idx].to(torch.int32),
            )
        ).cpu().tolist()

        # Create Player objects (using pre-extracted numpy)
        players: list[Player] = []
        total_rings_eliminated = 0
        for p in range(1, self.num_players + 1):
            elim_rings = int(eliminated_rings_np[p])
            total_rings_eliminated += elim_rings
            players.append(
                Player(
                    id=f"player-{p}",
                    username=f"Player{p}",
                    type="ai",
                    playerNumber=p,
                    isReady=True,
                    timeRemaining=600000,  # 10 min default
                    ringsInHand=int(rings_in_hand_np[p]),
                    eliminatedRings=elim_rings,
                    territorySpaces=int(territory_count_np[p]),
                )
            )

        # Map GPU phase to CPU phase (December 2025: canonical phases)
        phase_map = {
            GamePhase.RING_PLACEMENT.value: CPUGamePhase.RING_PLACEMENT,
            GamePhase.MOVEMENT.value: CPUGamePhase.MOVEMENT,
            GamePhase.LINE_PROCESSING.value: CPUGamePhase.LINE_PROCESSING,
            GamePhase.TERRITORY_PROCESSING.value: CPUGamePhase.TERRITORY_PROCESSING,
            GamePhase.END_TURN.value: CPUGamePhase.MOVEMENT,  # Legacy fallback
            GamePhase.CAPTURE.value: CPUGamePhase.CAPTURE,
            GamePhase.CHAIN_CAPTURE.value: CPUGamePhase.CHAIN_CAPTURE,
            # Recovery is a movement-phase action in canonical rules.
            GamePhase.RECOVERY.value: CPUGamePhase.MOVEMENT,
            GamePhase.FORCED_ELIMINATION.value: CPUGamePhase.FORCED_ELIMINATION,
            GamePhase.GAME_OVER.value: CPUGamePhase.GAME_OVER,
        }
        cpu_phase = phase_map.get(gpu_phase_val, CPUGamePhase.RING_PLACEMENT)

        # Map GPU game status to CPU status
        status_map = {
            GameStatus.ACTIVE.value: CPUGameStatus.ACTIVE,
            GameStatus.COMPLETED.value: CPUGameStatus.COMPLETED,
        }
        cpu_status = status_map.get(gpu_status, CPUGameStatus.ACTIVE)

        total_rings_in_play = infer_total_rings_in_play(players, board)

        # Current timestamp for metadata
        now = datetime.now()

        # Create GameState with all required fields
        game_state = GameState(
            id=f"gpu-game-{game_idx}",
            boardType=board_type,
            board=board,
            players=players,
            currentPhase=cpu_phase,
            currentPlayer=current_player_val,
            moveHistory=[],
            timeControl=TimeControl(initialTime=600000, increment=0, type="none"),
            gameStatus=cpu_status,
            winner=winner_val if winner_val > 0 else None,
            createdAt=now,
            lastMoveAt=now,
            isRated=False,
            maxPlayers=self.num_players,
            totalRingsInPlay=total_rings_in_play,
            totalRingsEliminated=total_rings_eliminated,
            victoryThreshold=rings_per_player,
            territoryVictoryThreshold=50,  # Default 50%
        )

        # Set must_move_from constraint via stack key (cube coords for hex, x,y for square)
        if mmy >= 0 and mmx >= 0:
            if is_hex:
                cube_x = mmx - radius
                cube_y = mmy - radius
                cube_z = -cube_x - cube_y
                game_state.must_move_from_stack_key = f"{cube_x},{cube_y},{cube_z}"
            else:
                game_state.must_move_from_stack_key = f"{mmx},{mmy}"

        # Set LPS tracking state
        game_state.lps_round_index = lps_round_idx
        game_state.lps_current_round_first_player = lps_first_player if lps_first_player > 0 else None

        # LPS actor mask (dict[int, bool]) - using pre-extracted numpy
        lps_mask: dict[int, bool] = {}
        for p in range(1, self.num_players + 1):
            if lps_action_mask_np[p]:
                lps_mask[p] = True
        game_state.lps_current_round_actor_mask = lps_mask

        game_state.lps_exclusive_player_for_completed_round = lps_excl if lps_excl > 0 else None

        return game_state

    def get_active_mask(self) -> torch.Tensor:
        """Return a boolean mask of games still in progress.

        Returns:
            (batch_size,) bool tensor, True for active games
        """
        return self.game_status == GameStatus.ACTIVE

    def count_active(self) -> int:
        """Return the number of games still in progress."""
        return int(self.get_active_mask().sum().item())

    def to_feature_tensor(self, history_length: int = 4) -> torch.Tensor:
        """Convert batch state to neural network input tensor.

        Creates a multi-channel representation suitable for CNN input:
        - Channels 0-4: Current player stack ownership (one-hot)
        - Channels 5-9: Stack heights (normalized)
        - Channels 10-14: Marker ownership
        - Channels 15-19: Territory ownership
        - Channel 20: Collapsed cells
        - Channels 21+: Historical board states

        Args:
            history_length: Number of historical states to include

        Returns:
            (batch_size, channels, board_size, board_size) float tensor
        """
        device = self.device
        bs = self.batch_size
        bz = self.board_size
        np = self.num_players

        # Base channels without history
        base_channels = 5 + 5 + 5 + 5 + 1  # 21 channels
        total_channels = base_channels + history_length * 5  # Add history

        features = torch.zeros((bs, total_channels, bz, bz), dtype=torch.float32, device=device)

        # Stack ownership (one-hot encoded)
        for p in range(np + 1):
            features[:, p, :, :] = (self.stack_owner == p).float()

        # Stack heights (normalized to 0-1)
        features[:, 5, :, :] = self.stack_height.float() / 5.0

        # Cap heights (normalized)
        features[:, 6, :, :] = self.cap_height.float() / 5.0

        # Marker ownership
        for p in range(np + 1):
            features[:, 10 + p, :, :] = (self.marker_owner == p).float()

        # Territory ownership
        for p in range(np + 1):
            features[:, 15 + p, :, :] = (self.territory_owner == p).float()

        # Collapsed cells
        features[:, 20, :, :] = self.is_collapsed.float()

        return features

    def extract_move_history(self, game_idx: int) -> list[dict[str, Any]]:
        """Extract move history for a single game as a list of dictionaries.

        Args:
            game_idx: Index of the game in the batch

        Returns:
            List of move dictionaries with keys: move_type, player, from_pos, to_pos, phase
        """
        # Transfer game history once to CPU instead of 7 .item() syncs per move
        history_rows = self.move_history[game_idx].cpu().tolist()
        moves = []
        for row in history_rows:
            move_type = row[0]
            if move_type < 0:
                break

            player = row[1]
            from_y = row[2]
            from_x = row[3]
            to_y = row[4]
            to_x = row[5]
            phase = row[6]
            capture_target_y = row[7] if len(row) > 7 else -1
            capture_target_x = row[8] if len(row) > 8 else -1

            move: dict[str, Any] = {
                "move_type": MoveType(move_type).name,
                "player": player,
                "from_pos": (from_y, from_x) if from_y >= 0 else None,
                "to_pos": (to_y, to_x) if to_y >= 0 else None,
                "phase": GamePhase(phase).name if phase >= 0 else None,
            }
            move.update(_last_columns(move_type, capture_target_y, capture_target_x))
            moves.append(move)

        return moves

    def extract_move_history_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract move history for all games as tensors (vectorized).

        Returns:
            Tuple of (history_tensor, valid_mask):
            - history_tensor: (batch_size, max_moves, 9) raw move history
            - valid_mask: (batch_size, max_moves) bool mask for valid moves

        This is much faster than calling extract_move_history() in a loop
        as it avoids .item() calls and returns GPU tensors directly.
        """
        # Valid moves have move_type >= 0
        valid_mask = self.move_history[:, :, 0] >= 0
        return self.move_history, valid_mask

    def extract_move_history_batch_dicts(self) -> list[list[dict[str, Any]]]:
        """Extract move history for all games as list of dicts (optimized).

        Returns:
            List of move history lists, one per game.

        Optimized version that does a single CPU transfer instead of
        repeated .item() calls. ~10x faster than calling extract_move_history()
        in a loop for large batches.
        """
        # Transfer all history to CPU once
        history_cpu = self.move_history.cpu().numpy()

        all_moves = []
        for g in range(self.batch_size):
            game_moves = []
            for i in range(self.max_history_moves):
                move_type = int(history_cpu[g, i, 0])
                if move_type < 0:
                    break

                player = int(history_cpu[g, i, 1])
                from_y = int(history_cpu[g, i, 2])
                from_x = int(history_cpu[g, i, 3])
                to_y = int(history_cpu[g, i, 4])
                to_x = int(history_cpu[g, i, 5])
                phase = int(history_cpu[g, i, 6])
                # December 2025: Extract capture_target from columns 7-8 for chain captures
                capture_target_y = int(history_cpu[g, i, 7]) if history_cpu.shape[2] > 7 else -1
                capture_target_x = int(history_cpu[g, i, 8]) if history_cpu.shape[2] > 8 else -1

                move = {
                    "move_type": MoveType(move_type).name,
                    "player": player,
                    "from_pos": (from_y, from_x) if from_y >= 0 else None,
                    "to_pos": (to_y, to_x) if to_y >= 0 else None,
                    "phase": GamePhase(phase).name if phase >= 0 else None,
                }
                move.update(_last_columns(move_type, capture_target_y, capture_target_x))
                game_moves.append(move)
            all_moves.append(game_moves)

        return all_moves

    def derive_victory_type(self, game_idx: int, max_moves: int) -> tuple[str, str | None]:
        """Derive the victory type and tiebreaker for a finished game.

        This analyzes the final game state to determine how the winner won,
        which is needed for accurate training data labeling.

        Args:
            game_idx: Index of the game in the batch
            max_moves: Maximum moves allowed (for stalemate detection)

        Returns:
            Tuple of (victory_type, tiebreaker_used) where:
            - victory_type: "territory", "ring_elimination", "line", "stalemate", "lps", etc.
            - tiebreaker_used: "territory", "eliminations", "markers", etc. or None
        """
        from app.models import BoardType
        from app.rules.core import get_territory_victory_minimum, get_victory_threshold

        # Map board size to board type
        if self.board_size == 19:
            board_type = BoardType.SQUARE19
        elif self.board_size == 25:
            board_type = BoardType.HEXAGONAL
        elif self.board_size == 9:
            board_type = BoardType.HEX8
        else:
            board_type = BoardType.SQUARE8

        territory_threshold = get_territory_victory_minimum(board_type, self.num_players)
        elim_threshold = get_victory_threshold(board_type, self.num_players)

        winner = self.winner[game_idx].item()
        if winner <= 0:
            return "in_progress", None

        # Check for LPS victory (RR-CANON-R172)
        if self.lps_consecutive_exclusive_rounds[game_idx].item() >= self.lps_rounds_required:
            lps_winner = self.lps_consecutive_exclusive_player[game_idx].item()
            if lps_winner == winner:
                return "lps", None

        # Check territory victory
        winner_territory = self.territory_count[game_idx, winner].item()
        opponent_territory = (
            self.territory_count[game_idx, 1:self.num_players + 1].sum().item()
            - winner_territory
        )
        if winner_territory >= territory_threshold and winner_territory > opponent_territory:
            return "territory", None

        # Check ring elimination victory
        # Note: rings_caused_eliminated counts rings YOU eliminated (from any player, including yourself)
        if self.rings_caused_eliminated[game_idx, winner].item() >= elim_threshold:
            return "ring_elimination", None

        # Global stalemate (RR-CANON-R173) can only happen once no stacks remain.
        if not bool((self.stack_owner[game_idx] > 0).any().item()):
            tiebreaker = self._determine_tiebreaker(game_idx)
            return "stalemate", tiebreaker

        # Check line victory (need to look at board state)
        # detect_lines_vectorized returns (in_line_mask, line_position_counts)
        # where line_position_counts > 0 means the player has a line
        from app.ai.gpu_line_detection import detect_lines_vectorized
        try:
            _, line_counts = detect_lines_vectorized(self, winner)
            if line_counts[game_idx].item() > 0:
                return "line", None
        except (RuntimeError, ValueError, TypeError, IndexError) as e:
            # Line detection may fail on edge cases, fall through to unknown
            logger.debug("Line detection failed for victory type: %s", e)

        # Default fallback
        return "unknown", None

    STALEMATE_RUNGS = ("territory", "eliminations", "markers", "last_actor")

    def resolve_global_stalemate(
        self, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the RR-CANON-R173 stalemate ladder to the games in ``mask``.

        Rungs, each comparing only the players still tied after the rungs
        above it: territory, eliminated rings (rings in hand count as
        eliminated), markers on the board, then the tied player who most
        recently completed a turn action (bookkeeping no-action moves and
        skips do not count).

        There is no seat or turn-order fallback. If the move records cannot
        show which tied player acted last, the game is left unresolved.

        Returns ``(winner, rung)``: ``winner`` is the 1-indexed winner per
        game (0 outside ``mask`` or if unresolved); ``rung`` is the index into
        ``STALEMATE_RUNGS`` of the rung that left a single player (-1 where
        ``winner`` is 0). The state is not modified.
        """
        n = self.num_players
        device = self.device
        players = torch.arange(1, n + 1, device=device)

        territory = self.territory_count[:, 1 : n + 1].long()
        eliminated = (
            self.rings_caused_eliminated[:, 1 : n + 1].long()
            + self.rings_in_hand[:, 1 : n + 1].long()
        )
        markers = (
            (self.marker_owner.long().unsqueeze(1) == players.view(1, n, 1, 1))
            .flatten(2)
            .sum(dim=2)
        )

        tied = mask.view(-1, 1).expand(-1, n).clone()
        rung = torch.full((self.batch_size,), -1, dtype=torch.long, device=device)
        for r, key in enumerate((territory, eliminated, markers)):
            best = key.masked_fill(~tied, -1).max(dim=1, keepdim=True).values
            tied = tied & (key == best)
            rung[mask & (rung < 0) & (tied.sum(dim=1) == 1)] = r

        # Last rung. Records past ``max_history_moves`` are not stored, so a
        # game longer than that cannot be settled from its history.
        complete = self.move_count.long() <= self.max_history_moves
        rows = torch.where(mask & (rung < 0) & complete)[0]
        if len(rows) > 0:
            types = self.move_history[rows, :, 0].long()
            actors = self.move_history[rows, :, 1].long()
            turn_actions = torch.tensor(GPU_TURN_ACTIONS, device=device)
            by_tied = torch.gather(
                torch.cat([torch.zeros_like(tied[rows, :1]), tied[rows]], dim=1),
                1,
                actors.clamp(0, n),
            )
            index = torch.arange(types.shape[1], device=device).expand_as(types)
            last = (
                index.masked_fill(~(torch.isin(types, turn_actions) & by_tied), -1)
                .max(dim=1)
                .values
            )
            found = last >= 0
            last_actor = actors.gather(1, last.clamp(min=0).view(-1, 1))
            tied[rows] = tied[rows] & found.view(-1, 1) & (players.view(1, n) == last_actor)
            rung[rows[found]] = len(self.STALEMATE_RUNGS) - 1

        winner = torch.where(
            rung >= 0, tied.long().argmax(dim=1) + 1, torch.zeros_like(rung)
        )
        return winner, rung

    def _determine_tiebreaker(self, game_idx: int) -> str:
        """Name the RR-CANON-R173 rung that decided game ``game_idx``'s stalemate.

        Returns one of ``STALEMATE_RUNGS``, or "none" when the game has no winner.
        """
        if int(self.winner[game_idx].item()) <= 0:
            return "none"
        mask = torch.zeros(self.batch_size, dtype=torch.bool, device=self.device)
        mask[game_idx] = True
        rung = int(self.resolve_global_stalemate(mask)[1][game_idx].item())
        return self.STALEMATE_RUNGS[rung] if rung >= 0 else "none"

    def derive_victory_types_batch(self, max_moves: int) -> tuple[list[str], list[str | None]]:
        """Derive victory types for all games in batch (optimized).

        Returns:
            Tuple of (victory_types, tiebreakers) lists.

        Optimized version that does a single CPU transfer and uses
        vectorized comparisons where possible.
        """
        from app.models import BoardType
        from app.rules.core import get_territory_victory_minimum, get_victory_threshold

        # Map board size to board type
        if self.board_size == 19:
            board_type = BoardType.SQUARE19
        elif self.board_size == 25:
            board_type = BoardType.HEXAGONAL
        elif self.board_size == 9:
            board_type = BoardType.HEX8
        else:
            board_type = BoardType.SQUARE8

        territory_threshold = get_territory_victory_minimum(board_type, self.num_players)
        elim_threshold = get_victory_threshold(board_type, self.num_players)

        # Transfer all needed tensors to CPU once
        winners_cpu = self.winner.cpu().numpy()
        lps_rounds_cpu = self.lps_consecutive_exclusive_rounds.cpu().numpy()
        lps_player_cpu = self.lps_consecutive_exclusive_player.cpu().numpy()
        territory_cpu = self.territory_count.cpu().numpy()
        elims_cpu = self.rings_caused_eliminated.cpu().numpy()
        bare_board = ~(self.stack_owner > 0).flatten(1).any(dim=1)
        bare_board_cpu = bare_board.cpu().numpy()
        _, stalemate_rungs = self.resolve_global_stalemate(bare_board & (self.winner > 0))
        stalemate_rungs_cpu = stalemate_rungs.cpu().numpy()

        # Precompute line detection for all games at once
        from app.ai.gpu_line_detection import detect_lines_vectorized
        line_winners = {}
        for p in range(1, self.num_players + 1):
            try:
                _, line_counts = detect_lines_vectorized(self, p)
                line_winners[p] = line_counts.cpu().numpy()
            except (RuntimeError, ValueError, TypeError, IndexError) as e:
                logger.debug("Line detection failed for player %d: %s", p, e)
                line_winners[p] = None

        victory_types = []
        tiebreakers = []

        for g in range(self.batch_size):
            winner = int(winners_cpu[g])

            if winner <= 0:
                victory_types.append("in_progress")
                tiebreakers.append(None)
                continue

            # Check LPS victory
            if (
                lps_rounds_cpu[g] >= self.lps_rounds_required
                and lps_player_cpu[g] == winner
            ):
                victory_types.append("lps")
                tiebreakers.append(None)
                continue

            # Check territory victory
            winner_territory = territory_cpu[g, winner]
            opponent_territory = territory_cpu[g, 1:self.num_players + 1].sum() - winner_territory
            if winner_territory >= territory_threshold and winner_territory > opponent_territory:
                victory_types.append("territory")
                tiebreakers.append(None)
                continue

            # Check ring elimination victory
            if elims_cpu[g, winner] >= elim_threshold:
                victory_types.append("ring_elimination")
                tiebreakers.append(None)
                continue

            # Global stalemate (RR-CANON-R173): only possible on a bare board.
            if bare_board_cpu[g]:
                victory_types.append("stalemate")
                rung = int(stalemate_rungs_cpu[g])
                tiebreakers.append(self.STALEMATE_RUNGS[rung] if rung >= 0 else "none")
                continue

            # Check line victory
            if line_winners.get(winner) is not None and line_winners[winner][g] > 0:
                victory_types.append("line")
                tiebreakers.append(None)
                continue

            # Default
            victory_types.append("unknown")
            tiebreakers.append(None)

        return victory_types, tiebreakers

    def encode_for_nn(
        self,
        player_perspective: torch.Tensor | None = None,
        base_channels: int = 14,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode batch state directly to neural network input format.

        This is a GPU-native encoding that avoids round-tripping through
        Python GameState objects. Provides 5-10x speedup for batch NN evaluation.

        Supports multiple architectures:
        - Square v2/v3/v4: 14 base channels
        - Square v2_Lite/v3_Lite: 12 base channels
        - Hex v2 (HexStateEncoder): 10 base channels
        - Hex v3 (HexStateEncoderV3): 16 base channels

        Channel layout (14 channels - Square):
        - Channels 0-1: Stack heights (my/opponent, normalized 0-1)
        - Channels 2-3: Markers (my/opponent, binary)
        - Channels 4-5: Collapsed spaces (my/opponent territory, binary)
        - Channels 6-7: Reserved for liberties (zeros for now)
        - Channels 8-9: Reserved for line potential (zeros for now)
        - Channels 10-11: Cap presence (my/opponent, binary)
        - Channel 12: Valid board position mask
        - Channel 13: Reserved (zeros)

        Channel layout (12 channels - Square Lite models):
        - Channels 0-1: Stack heights (my/opponent, normalized 0-1)
        - Channels 2-3: Markers (my/opponent, binary)
        - Channels 4-5: Collapsed spaces (my/opponent territory, binary)
        - Channels 6-7: Reserved for liberties (zeros)
        - Channels 8-9: Cap presence (my/opponent, binary)
        - Channels 10-11: Valid mask + reserved

        Channel layout (10 channels - Hex V2):
        - Channels 0-1: Stack heights (my/opponent, normalized 0-1)
        - Channels 2-3: Markers (my/opponent, binary)
        - Channels 4-5: Collapsed spaces (territory)
        - Channels 6-7: Liberties (normalized empty neighbors)
        - Channels 8-9: Line potential (friendly marker neighbors)

        Channel layout (16 channels - Hex V3):
        - Channels 0-9: Same as Hex V2
        - Channels 10-11: Contestation (cells with both friendly & enemy neighbors)
        - Channels 12-13: Stack height gradient (sum of neighboring heights)
        - Channels 14-15: Ring placement validity

        Args:
            player_perspective: Optional (batch_size,) tensor of player numbers
                for the perspective. If None, uses current_player.
            base_channels: Number of base feature channels

        Returns:
            (features, globals) tuple:
                features: [batch, base_channels, H, W] tensor of board features
                globals: [batch, 20] tensor of global features
        """
        # Detect board type from board_size
        is_hex = self.board_size in (9, 25)  # hex8 = 9, hexagonal = 25

        if is_hex and base_channels in (10, 16):
            return self._encode_for_nn_hex(player_perspective, base_channels)
        else:
            return self._encode_for_nn_square(player_perspective, base_channels)

    def _encode_for_nn_square(
        self,
        player_perspective: torch.Tensor | None = None,
        base_channels: int = 14,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode square board state to neural network input format.

        Internal implementation for square boards (8x8, 19x19).
        """
        B = self.batch_size
        H = W = self.board_size
        device = self.device

        # Determine "my" player for each game
        if player_perspective is None:
            my_player = self.current_player  # (B,)
        else:
            my_player = player_perspective

        # Initialize feature tensor with correct channel count
        features = torch.zeros((B, base_channels, H, W), dtype=torch.float32, device=device)

        # Expand my_player for broadcasting: (B, 1, 1)
        my_player_3d = my_player.view(B, 1, 1)

        # Common masks
        my_mask = (self.stack_owner == my_player_3d)  # (B, H, W)
        opp_mask = (self.stack_owner > 0) & (self.stack_owner != my_player_3d)

        # Channel 0: My stacks (height normalized)
        features[:, 0] = torch.where(
            my_mask,
            self.stack_height.float() / 5.0,
            torch.zeros_like(self.stack_height, dtype=torch.float32)
        ).clamp(max=1.0)

        # Channel 1: Opponent stacks (height normalized)
        features[:, 1] = torch.where(
            opp_mask,
            self.stack_height.float() / 5.0,
            torch.zeros_like(self.stack_height, dtype=torch.float32)
        ).clamp(max=1.0)

        # Channel 2: My markers
        features[:, 2] = (self.marker_owner == my_player_3d).float()

        # Channel 3: Opponent markers
        features[:, 3] = ((self.marker_owner > 0) & (self.marker_owner != my_player_3d)).float()

        # Channel 4: My collapsed/territory spaces
        features[:, 4] = (self.territory_owner == my_player_3d).float()

        # Channel 5: Opponent collapsed/territory spaces
        features[:, 5] = ((self.territory_owner > 0) & (self.territory_owner != my_player_3d)).float()

        # Channels 6-7: Reserved for liberties (zeros in both layouts)

        if base_channels >= 14:
            # Full model layout (14 channels)
            # Channels 8-9: Reserved for line potential (zeros)
            # Channel 10: My cap presence
            features[:, 10] = my_mask.float()
            # Channel 11: Opponent cap presence
            features[:, 11] = opp_mask.float()
            # Channel 12: Valid board position mask
            features[:, 12] = 1.0
            # Channel 13: Reserved (zeros)
        else:
            # Lite model layout (12 channels)
            # Channels 8-9: Cap presence (my/opponent)
            features[:, 8] = my_mask.float()
            features[:, 9] = opp_mask.float()
            # Channel 10: Valid board position mask
            features[:, 10] = 1.0
            # Channel 11: Reserved (zeros)

        # Global features (20 dimensions) - fully vectorized
        globals_vec = torch.zeros((B, 20), dtype=torch.float32, device=device)

        # Gather my rings in hand using advanced indexing
        batch_indices = torch.arange(B, device=device, dtype=torch.long)
        my_player_clamped = my_player.clamp(1, self.num_players).long()

        # My rings in hand (normalized) - gather using player index
        globals_vec[:, 0] = self.rings_in_hand[batch_indices, my_player_clamped].float() / 24.0

        # Opponent rings (total - my) / (num_players - 1)
        total_rings = self.rings_in_hand[:, 1:self.num_players + 1].sum(dim=1).float()
        my_rings = self.rings_in_hand[batch_indices, my_player_clamped].float()
        opp_count = self.num_players - 1
        if opp_count > 0:
            globals_vec[:, 4] = ((total_rings - my_rings) / opp_count) / 24.0

        # Stack counts (vectorized over batch, sum over H*W)
        my_stack_mask = (self.stack_owner == my_player_3d)  # (B, H, W)
        globals_vec[:, 8] = my_stack_mask.sum(dim=(1, 2)).float() / (H * W)
        globals_vec[:, 9] = opp_mask.sum(dim=(1, 2)).float() / (H * W)

        # Phase encoding
        globals_vec[:, 10] = self.current_phase.float() / 10.0

        # Move count (normalized, clamped)
        globals_vec[:, 11] = (self.move_count.float() / 200.0).clamp(max=1.0)

        # Territory counts per player (vectorized)
        for tp in range(1, min(self.num_players + 1, 5)):
            globals_vec[:, 11 + tp] = self.territory_count[:, tp].float() / (H * W)

        return features, globals_vec

    def _encode_for_nn_hex(
        self,
        player_perspective: torch.Tensor | None = None,
        base_channels: int = 10,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode hex board state to neural network input format.

        Internal implementation for hex boards (hex8: 9x9, hexagonal: 25x25).

        Hex V2 (10 channels):
        - 0-1: Stack heights (my/opponent)
        - 2-3: Markers
        - 4-5: Collapsed spaces (territory)
        - 6-7: Liberties (normalized empty neighbors)
        - 8-9: Line potential (friendly marker neighbors)

        Hex V3 (16 channels):
        - 0-9: Same as V2
        - 10-11: Contestation
        - 12-13: Stack height gradient
        - 14-15: Ring placement validity
        """
        B = self.batch_size
        H = W = self.board_size
        device = self.device
        radius = (self.board_size - 1) // 2  # 4 for hex8, 12 for hexagonal

        # Determine "my" player for each game
        if player_perspective is None:
            my_player = self.current_player  # (B,)
        else:
            my_player = player_perspective

        # Initialize feature tensor
        features = torch.zeros((B, base_channels, H, W), dtype=torch.float32, device=device)

        # Expand my_player for broadcasting: (B, 1, 1)
        my_player_3d = my_player.view(B, 1, 1)

        # Build valid hex cell mask (cells within the hex boundary)
        # Hex boundary uses axial distance: max(|q|, |r|, |q+r|) <= radius
        # where q = cx - center, r = cy - center
        center = self.board_size // 2
        cy_coords = torch.arange(H, device=device).view(1, H, 1)
        cx_coords = torch.arange(W, device=device).view(1, 1, W)
        q = cx_coords - center
        r = cy_coords - center
        hex_dist = torch.maximum(torch.abs(q), torch.maximum(torch.abs(r), torch.abs(q + r)))
        valid_hex_mask = (hex_dist <= radius)  # (1, H, W)

        # Common masks
        my_mask = (self.stack_owner == my_player_3d)  # (B, H, W)
        opp_mask = (self.stack_owner > 0) & (self.stack_owner != my_player_3d)
        my_marker_mask = (self.marker_owner == my_player_3d)
        opp_marker_mask = (self.marker_owner > 0) & (self.marker_owner != my_player_3d)

        # Channel 0: My stacks (height normalized)
        features[:, 0] = torch.where(
            my_mask,
            self.stack_height.float() / 5.0,
            torch.zeros_like(self.stack_height, dtype=torch.float32)
        ).clamp(max=1.0)

        # Channel 1: Opponent stacks (height normalized)
        features[:, 1] = torch.where(
            opp_mask,
            self.stack_height.float() / 5.0,
            torch.zeros_like(self.stack_height, dtype=torch.float32)
        ).clamp(max=1.0)

        # Channel 2: My markers
        features[:, 2] = my_marker_mask.float()

        # Channel 3: Opponent markers
        features[:, 3] = opp_marker_mask.float()

        # Channel 4: My collapsed/territory spaces
        # For hex, territory_owner stores valid collapsed spaces
        # But out-of-bounds cells also have territory_owner set to 127
        my_territory = (self.territory_owner == my_player_3d) & valid_hex_mask
        features[:, 4] = my_territory.float()

        # Channel 5: Opponent collapsed/territory spaces
        opp_territory = ((self.territory_owner > 0) &
                        (self.territory_owner != my_player_3d) &
                        (self.territory_owner < 127) &  # Exclude out-of-bounds marker
                        valid_hex_mask)
        features[:, 5] = opp_territory.float()

        # Channels 6-7: Liberties (empty neighbors count normalized)
        # For hex boards, max neighbors = 6
        # Compute using convolution-like approach for efficiency
        has_stack = (self.stack_owner > 0).float()  # (B, H, W)
        has_collapsed = self.is_collapsed.float()
        empty_or_marker = (1.0 - has_stack) * (1.0 - has_collapsed)  # Cells that count as liberties

        # 6-direction hex neighbor kernel (axial coordinates)
        # Directions: (1,0), (0,1), (-1,1), (-1,0), (0,-1), (1,-1)
        # For a simple approximation, use padding and shifts
        liberty_count = torch.zeros((B, H, W), dtype=torch.float32, device=device)
        # Shift in 6 hex directions and sum empty neighbors
        # Direction offsets in (row, col) format for canvas coords
        hex_offsets = [(0, 1), (1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1)]
        padded = torch.nn.functional.pad(empty_or_marker, (1, 1, 1, 1), mode='constant', value=0)
        for dr, dc in hex_offsets:
            shifted = padded[:, 1+dr:1+dr+H, 1+dc:1+dc+W]
            liberty_count = liberty_count + shifted

        features[:, 6] = torch.where(my_mask, liberty_count / 6.0, torch.zeros_like(liberty_count)).clamp(max=1.0)
        features[:, 7] = torch.where(opp_mask, liberty_count / 6.0, torch.zeros_like(liberty_count)).clamp(max=1.0)

        # Channels 8-9: Line potential (same-color marker neighbors)
        # Count adjacent markers of same color
        my_markers_float = my_marker_mask.float()
        opp_markers_float = opp_marker_mask.float()

        my_marker_neighbors = torch.zeros((B, H, W), dtype=torch.float32, device=device)
        opp_marker_neighbors = torch.zeros((B, H, W), dtype=torch.float32, device=device)
        padded_my = torch.nn.functional.pad(my_markers_float, (1, 1, 1, 1), mode='constant', value=0)
        padded_opp = torch.nn.functional.pad(opp_markers_float, (1, 1, 1, 1), mode='constant', value=0)
        for dr, dc in hex_offsets:
            my_marker_neighbors = my_marker_neighbors + padded_my[:, 1+dr:1+dr+H, 1+dc:1+dc+W]
            opp_marker_neighbors = opp_marker_neighbors + padded_opp[:, 1+dr:1+dr+H, 1+dc:1+dc+W]

        # Normalize by 3 (typical for line building potential)
        features[:, 8] = torch.where(my_marker_mask, my_marker_neighbors / 3.0, torch.zeros_like(my_marker_neighbors)).clamp(max=1.0)
        features[:, 9] = torch.where(opp_marker_mask, opp_marker_neighbors / 3.0, torch.zeros_like(opp_marker_neighbors)).clamp(max=1.0)

        # V3 additional channels (10-15)
        if base_channels >= 16:
            # Channels 10-11: Contestation (cells with both friendly & enemy neighbors)
            # For each cell, count if it has both friendly and enemy stacks/markers nearby
            friendly_nearby = torch.zeros((B, H, W), dtype=torch.float32, device=device)
            enemy_nearby = torch.zeros((B, H, W), dtype=torch.float32, device=device)

            padded_my_stack = torch.nn.functional.pad(my_mask.float(), (1, 1, 1, 1), mode='constant', value=0)
            padded_opp_stack = torch.nn.functional.pad(opp_mask.float(), (1, 1, 1, 1), mode='constant', value=0)

            for dr, dc in hex_offsets:
                friendly_nearby = friendly_nearby + padded_my_stack[:, 1+dr:1+dr+H, 1+dc:1+dc+W]
                friendly_nearby = friendly_nearby + padded_my[:, 1+dr:1+dr+H, 1+dc:1+dc+W]
                enemy_nearby = enemy_nearby + padded_opp_stack[:, 1+dr:1+dr+H, 1+dc:1+dc+W]
                enemy_nearby = enemy_nearby + padded_opp[:, 1+dr:1+dr+H, 1+dc:1+dc+W]

            contested = (friendly_nearby > 0) & (enemy_nearby > 0)
            features[:, 10] = torch.where(contested, (friendly_nearby / 3.0).clamp(max=1.0), torch.zeros_like(friendly_nearby))
            features[:, 11] = torch.where(contested, (enemy_nearby / 3.0).clamp(max=1.0), torch.zeros_like(enemy_nearby))

            # Channels 12-13: Stack height gradient (sum of neighboring heights)
            stack_heights = self.stack_height.float() / 5.0  # (B, H, W)
            my_height_gradient = torch.zeros((B, H, W), dtype=torch.float32, device=device)
            opp_height_gradient = torch.zeros((B, H, W), dtype=torch.float32, device=device)

            padded_my_heights = torch.nn.functional.pad(
                torch.where(my_mask, stack_heights, torch.zeros_like(stack_heights)),
                (1, 1, 1, 1), mode='constant', value=0
            )
            padded_opp_heights = torch.nn.functional.pad(
                torch.where(opp_mask, stack_heights, torch.zeros_like(stack_heights)),
                (1, 1, 1, 1), mode='constant', value=0
            )

            for dr, dc in hex_offsets:
                my_height_gradient = my_height_gradient + padded_my_heights[:, 1+dr:1+dr+H, 1+dc:1+dc+W]
                opp_height_gradient = opp_height_gradient + padded_opp_heights[:, 1+dr:1+dr+H, 1+dc:1+dc+W]

            # Normalize by 6 (max neighbors)
            features[:, 12] = (my_height_gradient / 6.0).clamp(max=1.0)
            features[:, 13] = (opp_height_gradient / 6.0).clamp(max=1.0)

            # Channels 14-15: Ring placement validity
            # Cell is valid for ring placement if: no stack, no collapsed, valid hex cell
            can_place = ((self.stack_owner == 0) & ~self.is_collapsed & valid_hex_mask)
            features[:, 14] = can_place.float()

            # Accessibility score (count of non-collapsed neighbors)
            non_collapsed = (1.0 - has_collapsed)
            padded_nc = torch.nn.functional.pad(non_collapsed, (1, 1, 1, 1), mode='constant', value=0)
            accessibility = torch.zeros((B, H, W), dtype=torch.float32, device=device)
            for dr, dc in hex_offsets:
                accessibility = accessibility + padded_nc[:, 1+dr:1+dr+H, 1+dc:1+dc+W]
            features[:, 15] = torch.where(can_place, (accessibility / 6.0).clamp(max=1.0), torch.zeros_like(accessibility))

        # Mask out invalid hex cells in all channels
        features = features * valid_hex_mask.float()

        # Global features (20 dimensions) - hex-specific layout
        globals_vec = torch.zeros((B, 20), dtype=torch.float32, device=device)

        # Phase one-hot encoding (indices 0-4) using actual GPU GamePhase enum values
        phase = self.current_phase  # (B,)
        globals_vec[:, 0] = (phase == GamePhase.RING_PLACEMENT).float()
        globals_vec[:, 1] = ((phase == GamePhase.MOVEMENT) | (phase == GamePhase.RECOVERY)).float()
        globals_vec[:, 2] = ((phase == GamePhase.CAPTURE) | (phase == GamePhase.CHAIN_CAPTURE)).float()
        globals_vec[:, 3] = (phase == GamePhase.LINE_PROCESSING).float()
        globals_vec[:, 4] = (
            (phase == GamePhase.TERRITORY_PROCESSING)
            | (phase == GamePhase.FORCED_ELIMINATION)
        ).float()

        # Rings info (indices 5-8)
        batch_indices = torch.arange(B, device=device, dtype=torch.long)
        my_player_clamped = my_player.clamp(1, self.num_players).long()

        # Infer rings_per_player from board size
        rings_per_player = 96.0 if self.board_size == 25 else 18.0

        # My rings in hand (normalized)
        globals_vec[:, 5] = self.rings_in_hand[batch_indices, my_player_clamped].float() / rings_per_player

        # Opponent rings (average of opponents)
        total_rings = self.rings_in_hand[:, 1:self.num_players + 1].sum(dim=1).float()
        my_rings = self.rings_in_hand[batch_indices, my_player_clamped].float()
        opp_count = self.num_players - 1
        if opp_count > 0:
            globals_vec[:, 6] = ((total_rings - my_rings) / opp_count) / rings_per_player

        # Rings removed by each player (indices 7-8), as in training/encoding.py
        globals_vec[:, 7] = self.rings_caused_eliminated[batch_indices, my_player_clamped].float() / rings_per_player
        # Opponent eliminated (average)
        total_elim = self.rings_caused_eliminated[:, 1:self.num_players + 1].sum(dim=1).float()
        my_elim = self.rings_caused_eliminated[batch_indices, my_player_clamped].float()
        if opp_count > 0:
            globals_vec[:, 8] = ((total_elim - my_elim) / opp_count) / rings_per_player

        # Turn indicator (index 9)
        globals_vec[:, 9] = 1.0

        # Player count indicators (indices 10-11)
        globals_vec[:, 10] = 1.0 if self.num_players == 3 else 0.0
        globals_vec[:, 11] = 1.0 if self.num_players == 4 else 0.0

        # Territory counts (indices 12-13)
        max_cells = 469.0 if self.board_size == 25 else 61.0  # Canonical valid hex cells
        my_territory_count = self.territory_count[batch_indices, my_player_clamped].float()
        globals_vec[:, 12] = (my_territory_count / max_cells).clamp(max=1.0)

        # Opponent territory (average)
        total_terr = self.territory_count[:, 1:self.num_players + 1].sum(dim=1).float()
        if opp_count > 0:
            globals_vec[:, 13] = (((total_terr - my_territory_count) / opp_count) / max_cells).clamp(max=1.0)

        # Marker counts (indices 14-15)
        max_markers = 50.0
        my_marker_count = my_marker_mask.sum(dim=(1, 2)).float()
        opp_marker_count = opp_marker_mask.sum(dim=(1, 2)).float()
        globals_vec[:, 14] = (my_marker_count / max_markers).clamp(max=1.0)
        globals_vec[:, 15] = (opp_marker_count / max_markers).clamp(max=1.0)

        # Stack counts (indices 16-17)
        max_stacks = 30.0
        my_stack_count = my_mask.sum(dim=(1, 2)).float()
        opp_stack_count = opp_mask.sum(dim=(1, 2)).float()
        globals_vec[:, 16] = (my_stack_count / max_stacks).clamp(max=1.0)
        globals_vec[:, 17] = (opp_stack_count / max_stacks).clamp(max=1.0)

        # Move progress (index 18)
        globals_vec[:, 18] = (self.move_count.float() / 200.0).clamp(max=1.0)

        # Reserved (index 19)
        globals_vec[:, 19] = 0.0

        return features, globals_vec


__all__ = [
    'BatchGameState',
]
