import { serializeBoardState } from '../../shared/engine/contracts/serialization';
import type { GameState } from '../../shared/types/game';
import { withoutBoardListings } from '../utils/boardListings';
import { withDisplayName } from '../utils/deletedUsers';

/** Join and turn updates must mark moves for the same seat, even after a colour swap. */
export function isPlayersTurn(state: GameState, userId: string | undefined): boolean {
  return (
    state.gameStatus === 'active' &&
    !!userId &&
    state.players.some(
      (player) => player.playerNumber === state.currentPlayer && player.id === userId
    )
  );
}

/**
 * The state as sent to clients: board Maps become plain objects, which the
 * client's hydrateBoardState() turns back into Maps.
 *
 * The history goes without its board listings. Sent after every move they made
 * updates of 1-2 MB in long games on large boards, and those waiting for a slow
 * connection could fill the server's memory.
 *
 * Deleted accounts are called "Deleted Player" here only: the saved game keeps the
 * state as it is.
 */
export function toClientState(state: GameState): GameState {
  return {
    ...state,
    board: serializeBoardState(state.board),
    ...(state.players && { players: state.players.map(withDisplayName) }),
    ...(state.history && { history: withoutBoardListings(state.history) }),
  } as unknown as GameState;
}
