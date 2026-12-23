"""Game endings and game-length bounds for the GPU parallel game runner."""

from __future__ import annotations

import logging

import torch

from .gpu_game_types import GameStatus
from .gpu_move_generation import generate_placement_moves_batch

logger = logging.getLogger(__name__)


class GPUGameEndMixin:
    """Global stalemate detection (RR-CANON-R173) and the proven move bound."""

    def _maybe_apply_global_stalemate_at_turn_start(self, mask: torch.Tensor) -> None:
        """End games in a global stalemate (RR-CANON-R173) with a single winner.

        A global stalemate needs a bare board (with any stack on the board,
        someone has a movement, capture or forced elimination) and no player
        able to place: either nobody has rings in hand, or no empty cell
        admits a legal placement. On a bare board placement legality does not
        depend on the player (no captures are possible), so one generator call
        answers it for everyone. The winner comes from the R173 ladder in
        ``BatchGameState.resolve_global_stalemate``; there are no draws.

        Without this check such games would record no-action moves until the
        move cap and be scored as draws.
        """
        active_mask = mask & self.state.get_active_mask()
        if not active_mask.any():
            return

        state = self.state
        bare = active_mask & ~(state.stack_owner > 0).flatten(1).any(dim=1)
        if not bare.any():
            return

        has_rings_in_hand = (state.rings_in_hand[:, 1 : self.num_players + 1] > 0).any(dim=1)
        to_check = bare & has_rings_in_hand
        can_place = torch.zeros_like(bare)
        if to_check.any():
            placements = generate_placement_moves_batch(state, to_check)
            can_place = to_check & (placements.moves_per_game > 0)

        stalemate = bare & ~can_place
        if not stalemate.any():
            return

        winners, _ = state.resolve_global_stalemate(stalemate)
        resolved = stalemate & (winners > 0)
        state.winner[resolved] = winners[resolved].to(state.winner.dtype)
        state.game_status[resolved] = GameStatus.COMPLETED

        unresolved = stalemate & (winners == 0)
        if unresolved.any():
            # A full record always names a last actor; never guess a seat.
            logger.error(
                "Unresolved stalemate tie in games %s: no turn action by a tied player on record",
                torch.where(unresolved)[0].tolist(),
            )
            state.game_status[unresolved] = GameStatus.MAX_MOVES

    @staticmethod
    def _history_capacity(max_moves: int) -> int:
        """Record buffer size for games capped at ``max_moves`` records.

        A turn can add a few records after the cap check, so keep a margin.
        """
        return int(max_moves) + 16

    def _max_game_moves_bound(self) -> int:
        """Proven maximum number of move records in a legal game."""
        from app.models import BoardType
        from app.rules.core import get_max_game_moves

        board_type = None
        if isinstance(self.board_type, BoardType):
            board_type = self.board_type
        elif self.board_type:
            try:
                board_type = BoardType(str(self.board_type).lower())
            except ValueError:
                board_type = None
        if board_type is None:
            board_type = {
                8: BoardType.SQUARE8,
                9: BoardType.HEX8,
                19: BoardType.SQUARE19,
                25: BoardType.HEXAGONAL,
            }.get(self.board_size, BoardType.SQUARE8)
        return get_max_game_moves(board_type, self.num_players, self.rings_per_player)
