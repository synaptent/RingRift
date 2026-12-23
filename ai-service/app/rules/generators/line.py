"""Line processing move generator.

This module implements line processing move enumeration, extracted from
GameEngine._get_line_processing_moves to establish SSoT.

Canonical Spec References:
- RR-CANON-R076: Interactive decision moves only
- RR-CANON-R120: Line formation conditions
- RR-CANON-R123: Line elimination reward (pending_line_reward_elimination)

Architecture Note (2025-12):
    This generator uses BoardManager.find_all_lines (SSoT) for line detection
    and creates Move objects for:
    - PROCESS_LINE: Decision to process a specific line
    - CHOOSE_LINE_OPTION: Choice between collapse-all and minimum-collapse
    - ELIMINATE_RINGS_FROM_STACK: Follow-up elimination when pending
"""

from app.board_manager import BoardManager
from app.models import BoardState, BoardType, GameState, Move, MoveType
from app.rules.core import get_effective_line_length
from app.rules.interfaces import Generator

_DEFAULT_FIND_ALL_LINES = BoardManager.find_all_lines
_SQUARE_LINE_DIRS: tuple[tuple[int, int], ...] = (
    (1, 0),
    (1, 1),
    (0, 1),
    (1, -1),
)
_HEX_LINE_DIRS: tuple[tuple[int, int, int], ...] = (
    (1, 0, -1),
    (1, -1, 0),
    (0, -1, 1),
)


def _has_candidate_player_line(
    board: BoardState,
    player: int,
    required_len: int,
) -> bool:
    """Fast sound pre-filter: True iff player has >= required_len unblocked
    markers forming at least one contiguous run in a canonical line direction.

    When False, BoardManager.find_all_lines cannot contain any line for
    `player`, allowing LineGenerator to skip full multi-player line detection.
    """
    markers = board.markers
    if len(markers) < required_len:
        return False

    collapsed = board.collapsed_spaces
    stacks = board.stacks

    if board.type in (BoardType.HEXAGONAL, BoardType.HEX8):
        coords_3d: set[tuple[int, int, int]] = set()
        for key, marker in markers.items():
            if marker.player == player and key not in collapsed and key not in stacks:
                pos = marker.position
                z = pos.z if pos.z is not None else -pos.x - pos.y
                coords_3d.add((pos.x, pos.y, z))
        if len(coords_3d) < required_len:
            return False
        for dx, dy, dz in _HEX_LINE_DIRS:
            for x, y, z in coords_3d:
                if (x - dx, y - dy, z - dz) in coords_3d:
                    continue
                run = 1
                nx, ny, nz = x + dx, y + dy, z + dz
                while (nx, ny, nz) in coords_3d:
                    run += 1
                    if run >= required_len:
                        return True
                    nx += dx
                    ny += dy
                    nz += dz
        return False

    coords_2d: set[tuple[int, int]] = set()
    for key, marker in markers.items():
        if marker.player == player and key not in collapsed and key not in stacks:
            pos = marker.position
            coords_2d.add((pos.x, pos.y))
    if len(coords_2d) < required_len:
        return False
    for dx, dy in _SQUARE_LINE_DIRS:
        for x, y in coords_2d:
            if (x - dx, y - dy) in coords_2d:
                continue
            run = 1
            nx, ny = x + dx, y + dy
            while (nx, ny) in coords_2d:
                run += 1
                if run >= required_len:
                    return True
                nx += dx
                ny += dy
    return False


class LineGenerator(Generator):
    """Generator for line processing moves.

    Enumerates canonical line-processing **decision** moves for a player.

    Per RR-CANON-R076, this returns **only interactive moves**:
    - One PROCESS_LINE move per exact-length line
    - For longer lines, CHOOSE_LINE_OPTION for collapse-all and each minimum segment

    It does NOT fabricate NO_LINE_ACTION bookkeeping moves. When the
    player has no lines to process, generate() returns an empty list
    and get_phase_requirement surfaces NO_LINE_ACTION_REQUIRED.
    """

    def generate(self, state: GameState, player: int) -> list[Move]:
        """Generate all legal line processing moves for the player.

        Args:
            state: Current game state
            player: Player number to generate moves for

        Returns:
            List of legal Move objects for line processing
        """
        # RR-CANON-R123: If pending_line_reward_elimination, enumerate elimination targets
        if state.pending_line_reward_elimination:
            return self._enumerate_elimination_moves(state, player)

        return self._enumerate_line_decisions(state, player)

    def _enumerate_elimination_moves(
        self,
        state: GameState,
        player: int,
    ) -> list[Move]:
        """Enumerate eliminate_rings_from_stack moves for line processing.

        Per RR-CANON-R123: When pending_line_reward_elimination is True,
        the player must choose which stack to eliminate one ring from.
        All controlled stacks are eligible targets.

        Returns one ELIMINATE_RINGS_FROM_STACK move per eligible stack.
        """
        board = state.board
        moves: list[Move] = []

        for stack_key, stack in board.stacks.items():
            if stack.controlling_player == player and stack.stack_height > 0:
                pos = stack.position
                moves.append(
                    Move(
                        id=f"eliminate-line-{stack_key}",
                        type=MoveType.ELIMINATE_RINGS_FROM_STACK,
                        player=player,
                        to=pos,
                        eliminatedRings=({"player": player, "count": 1},),
                        eliminationContext="line",
                        timestamp=state.last_move_at,
                        thinkTime=0,
                        moveNumber=len(state.move_history) + 1,
                    )
                )

        return moves

    def _enumerate_line_decisions(
        self,
        state: GameState,
        player: int,
    ) -> list[Move]:
        """Enumerate line decision moves (PROCESS_LINE and CHOOSE_LINE_OPTION).

        This mirrors TS enumerateLineDecisionMoves semantics:
        - If line_len < required_len: no choose-line-option moves
        - If line_len == required_len: single PROCESS_LINE move
        - If line_len > required_len: collapse-all + minimum-collapse variants
        """
        num_players = len(state.players)
        required_len = get_effective_line_length(state.board.type, num_players)
        if (
            BoardManager.find_all_lines is _DEFAULT_FIND_ALL_LINES
            and not _has_candidate_player_line(state.board, player, required_len)
        ):
            return []

        lines = BoardManager.find_all_lines(state.board, num_players)
        player_lines = [line for line in lines if line.player == player]

        if not player_lines:
            # No interactive line decisions – hosts must satisfy the phase via
            # a NO_LINE_ACTION_REQUIRED phase requirement.
            return []

        moves: list[Move] = []
        move_number = len(state.move_history) + 1

        for idx, line in enumerate(player_lines):
            first_pos = line.positions[0]
            line_key = first_pos.to_key()

            # PROCESS_LINE decision for this line
            line_len = len(line.positions)
            if line_len < required_len:
                continue

            # The older PROCESS_LINE spelling for collapse-all on a long
            # line remains readable, but cannot be an extra search action.
            if line_len == required_len:
                moves.append(
                    Move(
                        id=f"process-line-{idx}-{line_key}",
                        type=MoveType.PROCESS_LINE,
                        player=player,
                        to=first_pos,
                        formedLines=(line,),
                        timestamp=state.last_move_at,
                        thinkTime=0,
                        moveNumber=move_number,
                    )
                )
                continue

            # Overlength line (> required_len)
            # Option 1: collapse all markers
            moves.append(
                Move(
                    id=f"choose-line-option-{idx}-{line_key}-all",
                    type=MoveType.CHOOSE_LINE_OPTION,
                    player=player,
                    to=first_pos,
                    formedLines=(line,),
                    collapsedMarkers=tuple(line.positions),
                    timestamp=state.last_move_at,
                    thinkTime=0,
                    moveNumber=move_number,
                )
            )

            # Option 2: enumerate all valid minimum-collapse segments
            max_start = line_len - required_len
            for start in range(max_start + 1):
                segment = tuple(line.positions[start : start + required_len])
                moves.append(
                    Move(
                        id=f"choose-line-option-{idx}-{line_key}-min-{start}",
                        type=MoveType.CHOOSE_LINE_OPTION,
                        player=player,
                        to=first_pos,
                        formedLines=(line,),
                        collapsedMarkers=segment,
                        timestamp=state.last_move_at,
                        thinkTime=0,
                        moveNumber=move_number,
                    )
                )

        return moves
