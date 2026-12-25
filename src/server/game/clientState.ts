import { serializeBoardState } from '../../shared/engine/contracts/serialization';
import type { GameState } from '../../shared/types/game';
import { withDisplayName } from '../utils/deletedUsers';

/**
 * The state as sent to clients: board Maps become plain objects, which the
 * client's hydrateBoardState() turns back into Maps.
 *
 * Each history entry describes the whole board four times (two summaries and two
 * state hashes, which are full text listings). Only the saved record needs them.
 * Sent after every move they made updates of 1-2 MB in long games on large boards,
 * and those waiting for a slow connection could fill the server's memory.
 *
 * Deleted accounts are called "Deleted Player" here only: the saved game keeps the
 * state as it is.
 */
export function toClientState(state: GameState): GameState {
  return {
    ...state,
    board: serializeBoardState(state.board),
    ...(state.players && { players: state.players.map(withDisplayName) }),
    ...(state.history && {
      history: state.history.map((entry) => {
        const sent = { ...entry };
        delete sent.boardBeforeSummary;
        delete sent.boardAfterSummary;
        delete sent.stateHashBefore;
        delete sent.stateHashAfter;
        return sent;
      }),
    }),
  } as unknown as GameState;
}
