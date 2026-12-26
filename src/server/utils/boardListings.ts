import type { GameHistoryEntry } from '../../shared/types/game';

/**
 * History entries without their pictures of the whole board.
 *
 * Each entry describes the board four times: two summaries and two state hashes,
 * which are full text listings. On a large board that is over 10 KB per move. They
 * help to compare engines step by step. Nothing reads them from the database or from
 * an update to a client: the server loads a game by replaying its saved moves.
 */
export function withoutBoardListings(history: readonly GameHistoryEntry[]): GameHistoryEntry[] {
  return history.map((entry) => {
    const rest = { ...entry };
    delete rest.boardBeforeSummary;
    delete rest.boardAfterSummary;
    delete rest.stateHashBefore;
    delete rest.stateHashAfter;
    return rest;
  });
}
