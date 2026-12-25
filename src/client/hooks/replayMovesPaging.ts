/**
 * Shared helper that loads every move of a replay game in server-sized pages.
 *
 * The replay server (ai-service/app/routes/replay.py, `get_moves`) refuses any
 * `limit` above 1000 with a 422, so a long game cannot be fetched in one request.
 */

import type { ReplayService } from '../services/ReplayService';
import type { ReplayMovesResponse } from '../types/replay';

/** Largest `limit` the replay server accepts per request (`le=1000` on `get_moves`). */
export const REPLAY_MOVES_MAX_PAGE_SIZE = 1000;

export interface FetchAllReplayMovesOptions {
  /**
   * Smallest `limit` to send for a page (default 1). A page asks for
   * `min(1000, max(movesStillExpected, minLimit))` moves.
   */
  minLimit?: number;
}

/**
 * Fetch all `expectedTotal` moves of a game, one page of at most 1000 at a time.
 *
 * Stops when the server reports no more moves, a page is empty, or `expectedTotal`
 * moves have been collected. A game with no moves makes no request (the server
 * refuses `limit=0`). Reject failures and discontinuous rows. The archive uses
 * zero-based row numbers, so row i must describe the move to position i + 1.
 */
export async function fetchAllReplayMoves(
  service: Pick<ReplayService, 'getMoves'>,
  gameId: string,
  expectedTotal: number,
  options: FetchAllReplayMovesOptions = {}
): Promise<ReplayMovesResponse> {
  const minLimit = options.minLimit ?? 1;
  const moves: ReplayMovesResponse['moves'] = [];
  let hasMore = false;
  let previousFirstMoveNumber: number | undefined;

  while (moves.length < expectedTotal) {
    const start = moves.length;
    const limit = Math.min(REPLAY_MOVES_MAX_PAGE_SIZE, Math.max(expectedTotal - start, minLimit));
    const page = await service.getMoves(gameId, start, undefined, limit);
    hasMore = page.hasMore;
    if (page.moves.length === 0) break;

    const firstMoveNumber = page.moves[0]?.moveNumber;
    if (previousFirstMoveNumber !== undefined && firstMoveNumber === previousFirstMoveNumber) {
      throw new Error(
        `Replay server returned the same page of moves twice (start ${start}) for game ${gameId}`
      );
    }
    previousFirstMoveNumber = firstMoveNumber;

    for (const move of page.moves) {
      if (move?.moveNumber !== moves.length) {
        throw new Error(
          `Replay ${gameId} expected move ${moves.length}, received ${move?.moveNumber}`
        );
      }
      moves.push(move);
    }
    if (!page.hasMore) break;
  }

  return { moves, hasMore: hasMore && moves.length < expectedTotal };
}
