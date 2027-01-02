"""Make/unmake state that follows the rules engine exactly.

``MutableGameState`` uses a simplified phase model: it ends the turn after any
movement or capture and skips the capture, line and territory phases. Several
AIs depend on that behaviour, so it is left alone. ``ExactMutableGameState``
is the exact variant, used only by minimax's opt-in incremental search. See
``scripts/mutable_state_parity.py`` for the check against the engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from app.models import GameState, GameStatus, LineInfo, Move, Territory
from app.rules.mutable_state import (
    _ABSENT,
    MoveUndo,
    MutableGameState,
    MutableMarker,
    MutablePlayerState,
    MutableStack,
)


def _rules_engine():
    """The host rules engine legacy search uses (imported late: cycle)."""
    from app.rules.factory import get_rules_engine

    return get_rules_engine()


@dataclass(slots=True)
class ExactMoveUndo(MoveUndo):
    """Undo token: also the engine state and containers replaced wholesale."""

    prev_canonical: GameState | None = None
    prev_players: dict[int, MutablePlayerState | None] = field(default_factory=dict)
    prev_board_eliminated_all: dict[str, int] | None = None
    prev_move_history: list[Move] | None = None
    prev_formed_lines: list[LineInfo] | None = None
    prev_territories: dict[str, Territory] | None = None
    prev_last_move_at: datetime | None = None


def _dropping_engine_state(name: str) -> property:
    """The base property; a direct write also drops the cached engine state."""
    base = getattr(MutableGameState, name)

    def write(self, value) -> None:
        base.fset(self, value)
        self._canonical = None

    return property(base.fget, write, doc=base.__doc__)


class ExactMutableGameState(MutableGameState):
    """MutableGameState whose make/unmake applies moves with the rules engine."""

    def __init__(self) -> None:
        super().__init__()
        # The engine state equal to this view, or None when it must be rebuilt.
        self._canonical: GameState | None = None

    @classmethod
    def from_immutable(cls, state: GameState) -> ExactMutableGameState:
        mutable = super().from_immutable(state)
        mutable._canonical = state  # never mutated: apply_move copies
        return mutable

    def copy(self) -> ExactMutableGameState:
        return type(self).from_immutable(self.to_immutable())

    def to_immutable(self) -> GameState:
        """The engine state this view mirrors. Shared, so do not mutate it."""
        return self._canonical if self._canonical is not None else self._build_immutable()

    def _build_immutable(self) -> GameState:
        """Build a GameState from the view's own fields."""
        return super().to_immutable()

    lps_consecutive_exclusive_rounds = _dropping_engine_state("lps_consecutive_exclusive_rounds")
    lps_consecutive_exclusive_player = _dropping_engine_state("lps_consecutive_exclusive_player")
    lps_round_index = _dropping_engine_state("lps_round_index")
    lps_current_round_first_player = _dropping_engine_state("lps_current_round_first_player")
    lps_exclusive_player_for_completed_round = _dropping_engine_state("lps_exclusive_player_for_completed_round")

    def make_move(self, move: Move) -> ExactMoveUndo:
        """Apply ``move`` with the rules engine and mirror what it changed.

        Raises ``ValueError`` for an invalid move, as the engine does.
        """
        before = self._canonical
        if before is None:
            before = self._build_immutable()
        after = _rules_engine().apply_move(before, move)

        undo = ExactMoveUndo(move=move)
        undo.prev_canonical = before
        self._capture_turn_fields(undo)
        undo.prev_board_eliminated_all = self._board_eliminated_rings
        undo.prev_move_history = self._move_history
        undo.prev_formed_lines = self._formed_lines
        undo.prev_territories = self._territories
        undo.prev_last_move_at = self._last_move_at

        self._sync_board(before, after, undo)
        self._sync_players(after, undo)

        self._phase = after.current_phase
        self._active_player = after.current_player
        self._chain_capture_state = after.chain_capture_state
        self._left_rings = after.board.left_rings
        self._pending_line_reward_elimination = after.pending_line_reward_elimination
        self._turn_points = after.turn_points
        self._real_moves = after.real_moves
        self._must_move_from_stack_key = after.must_move_from_stack_key
        self._total_rings_eliminated = after.total_rings_eliminated
        self._game_status = after.game_status
        self._winner = after.winner
        self._lps_counts = after.lps_counts
        self._lps_round_index = after.lps_round_index
        self._lps_current_round_actor_mask = dict(after.lps_current_round_actor_mask)
        self._lps_current_round_first_player = after.lps_current_round_first_player
        self._lps_exclusive_player_for_completed_round = (
            after.lps_exclusive_player_for_completed_round
        )
        self._lps_consecutive_exclusive_rounds = after.lps_consecutive_exclusive_rounds
        self._lps_consecutive_exclusive_player = after.lps_consecutive_exclusive_player
        self._move_history = after.move_history
        self._last_move_at = after.last_move_at
        self._zobrist_hash = after.zobrist_hash or 0
        self._canonical = after
        return undo

    def _capture_turn_fields(self, undo: MoveUndo) -> None:
        """Record the scalar turn, phase and LPS fields before a move."""
        undo.prev_zobrist_hash = self._zobrist_hash
        undo.prev_phase = self._phase
        undo.prev_player = self._active_player
        undo.prev_chain_capture_state = self._chain_capture_state
        undo.prev_left_rings = self._left_rings
        undo.prev_pending_line_reward_elimination = self._pending_line_reward_elimination
        undo.prev_turn_points = self._turn_points
        undo.prev_real_moves = self._real_moves
        undo.prev_must_move_from_stack_key = self._must_move_from_stack_key
        undo.prev_total_rings_eliminated = self._total_rings_eliminated
        undo.prev_game_status = self._game_status
        undo.prev_winner = self._winner
        undo.prev_move_history_len = len(self._move_history)
        undo.prev_lps_counts = self._lps_counts
        undo.prev_lps_round_index = self._lps_round_index
        undo.prev_lps_actor_mask = dict(self._lps_current_round_actor_mask)
        undo.prev_lps_current_round_first_player = self._lps_current_round_first_player
        undo.prev_lps_exclusive_player = self._lps_exclusive_player_for_completed_round
        undo.prev_lps_consecutive_exclusive_rounds = self._lps_consecutive_exclusive_rounds
        undo.prev_lps_consecutive_exclusive_player = self._lps_consecutive_exclusive_player

    def _sync_board(self, before: GameState, after: GameState, undo: MoveUndo) -> None:
        """Write the engine's board changes into the view, recording undo.

        The engine never mutates a stack or marker object (it replaces dict
        entries), so an entry that is the same object as before is unchanged.
        View objects are replaced, never mutated, so undo can keep them.
        """
        old_stacks, new_stacks = before.board.stacks, after.board.stacks
        for key, stack in new_stacks.items():
            if old_stacks.get(key) is not stack:
                previous = self._stacks.get(key)
                if previous is None:
                    undo.added_stacks.add(key)
                else:
                    undo.modified_stacks[key] = previous
                self._stacks[key] = MutableStack.from_ring_stack(stack)
        for key in [k for k in old_stacks if k not in new_stacks]:
            undo.removed_stacks[key] = self._stacks.pop(key)

        old_markers, new_markers = before.board.markers, after.board.markers
        for key, marker in new_markers.items():
            if old_markers.get(key) is not marker:
                previous = self._markers.get(key)
                if previous is None:
                    undo.added_markers.add(key)
                else:
                    undo.modified_markers[key] = previous
                self._markers[key] = MutableMarker.from_marker_info(marker)
        for key in [k for k in old_markers if k not in new_markers]:
            undo.removed_markers[key] = self._markers.pop(key)

        old_collapsed, new_collapsed = before.board.collapsed_spaces, after.board.collapsed_spaces
        for key, owner in new_collapsed.items():
            previous = old_collapsed.get(key, _ABSENT)
            if previous is _ABSENT:
                undo.added_collapsed.add(key)
            elif previous != owner:
                undo.removed_collapsed[key] = previous
            else:
                continue
            self._collapsed[key] = owner
        for key in [k for k in old_collapsed if k not in new_collapsed]:
            undo.removed_collapsed[key] = self._collapsed.pop(key)

        self._board_eliminated_rings = dict(after.board.eliminated_rings)
        self._formed_lines = after.board.formed_lines
        self._territories = after.board.territories

    def _sync_players(self, after: GameState, undo: MoveUndo) -> None:
        """Replace each player whose engine record changed, recording undo."""
        for player in after.players:
            pnum = player.player_number
            current = self._players.get(pnum)
            if current is not None and (
                current.rings_in_hand == player.rings_in_hand
                and current.eliminated_rings == player.eliminated_rings
                and current.territory_spaces == player.territory_spaces
                and current.id == player.id
                and current.username == player.username
                and current.player_type == player.type
                and current.ai_difficulty == player.ai_difficulty
                and current.time_remaining == player.time_remaining
                and current.is_ready == player.is_ready
            ):
                continue
            undo.prev_players.setdefault(pnum, current)
            self._players[pnum] = MutablePlayerState.from_player(player)

    def unmake_move(self, undo: MoveUndo) -> None:
        """Restore the objects and fields ``make_move`` replaced."""
        for key, stack in (undo.original_stacks or {}).items():
            if stack is _ABSENT:
                self._stacks.pop(key, None)
            else:
                self._stacks[key] = stack
        for key, marker in (undo.original_markers or {}).items():
            if marker is _ABSENT:
                self._markers.pop(key, None)
            else:
                self._markers[key] = marker
        for key, owner in (undo.original_collapsed or {}).items():
            if owner is _ABSENT:
                self._collapsed.pop(key, None)
            else:
                self._collapsed[key] = owner
        for pnum, player in undo.prev_players.items():
            if player is None:
                self._players.pop(pnum, None)
            else:
                self._players[pnum] = player

        self._board_eliminated_rings = undo.prev_board_eliminated_all
        self._formed_lines = undo.prev_formed_lines
        self._territories = undo.prev_territories
        self._move_history = undo.prev_move_history
        self._last_move_at = undo.prev_last_move_at

        self._zobrist_hash = undo.prev_zobrist_hash
        self._phase = undo.prev_phase
        self._active_player = undo.prev_player
        self._chain_capture_state = undo.prev_chain_capture_state
        self._left_rings = undo.prev_left_rings
        self._pending_line_reward_elimination = undo.prev_pending_line_reward_elimination
        self._turn_points = undo.prev_turn_points
        self._real_moves = undo.prev_real_moves
        self._must_move_from_stack_key = undo.prev_must_move_from_stack_key
        self._total_rings_eliminated = undo.prev_total_rings_eliminated
        self._game_status = undo.prev_game_status
        self._winner = undo.prev_winner
        self._lps_counts = undo.prev_lps_counts
        self._lps_round_index = undo.prev_lps_round_index
        self._lps_current_round_actor_mask = dict(undo.prev_lps_actor_mask)
        self._lps_current_round_first_player = undo.prev_lps_current_round_first_player
        self._lps_exclusive_player_for_completed_round = undo.prev_lps_exclusive_player
        self._lps_consecutive_exclusive_rounds = undo.prev_lps_consecutive_exclusive_rounds
        self._lps_consecutive_exclusive_player = undo.prev_lps_consecutive_exclusive_player
        self._canonical = undo.prev_canonical

    def is_game_over(self) -> bool:
        """The engine decides when a game ends."""
        return self._game_status != GameStatus.ACTIVE

    def get_winner(self) -> int | None:
        return self._winner
