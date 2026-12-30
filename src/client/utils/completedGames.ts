import { z } from 'zod';
import type { GameSummary, UserGamesResponse } from '../services/api';

// A summary has no saved rules. Both scoring modes use ring_elimination,
// so only a full recording can tell us which target the winner reached.
export const SCORE_ENDING_LABEL = 'Points or ring elimination';

// Reject the whole page before showing or exporting a misleading partial result.
// Older games can lack dates, player counts or a human winner (AI victories).
const profileGame = z
  .object({
    id: z
      .string()
      .regex(/^[A-Za-z0-9._~-]{1,64}$/)
      .refine((id) => id !== '.' && id !== '..'),
    boardType: z.enum(['square8', 'square19', 'hex8', 'hexagonal']),
    status: z.literal('completed'),
    maxPlayers: z.number().int().min(2).max(4),
    playerCount: z.number().int().positive().nullish(),
    winnerId: z.string().regex(/^\S+$/).nullish(),
    winnerSeat: z.number().int().positive().nullish(),
    outcomeAvailable: z.boolean().optional(),
    moveCount: z.number().int().nonnegative().safe().optional(),
    isRated: z.boolean().optional(),
    outcome: z.string().nullish(),
    resultReason: z.string().nullish(),
  })
  .refine(
    (game) =>
      (game.playerCount ?? 0) <= game.maxPlayers && (game.winnerSeat ?? 0) <= game.maxPlayers
  );

// The paged browser and downloads display move counts. The older profile
// projection did not always include them or full pagination metadata.
const completedGame = profileGame.refine((row) => row.moveCount !== undefined);

function validRows(rows: GameSummary[], limit: number, schema: z.ZodType) {
  return (
    Array.isArray(rows) &&
    rows.length <= limit &&
    rows.every((row) => schema.safeParse(row).success) &&
    new Set(rows.map((row) => row.id)).size === rows.length
  );
}

const profilePagination = z
  .object({
    offset: z.literal(0).optional(),
    total: z.number().int().nonnegative().safe().optional(),
    limit: z.number().int().positive().safe().optional(),
    hasMore: z.boolean().optional(),
  })
  .optional();

export function isProfileHistory(data: UserGamesResponse, limit: number): boolean {
  const rows = data?.games;
  if (!validRows(rows, limit, profileGame)) return false;
  const meta = profilePagination.safeParse(data.pagination);
  if (!meta.success) return false;
  const { total, hasMore, limit: pageSize } = meta.data ?? {};
  if (pageSize !== undefined && rows.length > pageSize) return false;
  if (!rows.length) return !total && !hasMore;
  return total === undefined || total >= rows.length;
}

export function isCompletedPage(data: UserGamesResponse, limit: number, offset = 0): boolean {
  const rows = data?.games;
  const pagination = data?.pagination;
  return (
    validRows(rows, limit, completedGame) &&
    pagination?.offset === offset &&
    pagination.limit === limit &&
    Number.isSafeInteger(pagination.total) &&
    pagination.total >= 0 &&
    (rows.length ? pagination.total >= offset + rows.length : pagination.total <= offset)
  );
}

// The replay list also renders seat counts and sources. Confirm a whole
// batch before adding it so a retry can reuse the last accepted offset.
export function isReplayPage(data: UserGamesResponse, limit: number, offset: number): boolean {
  if (!isCompletedPage(data, limit, offset)) return false;
  const { games, pagination } = data;
  const hasMore = offset + games.length < pagination.total;
  if (pagination.hasMore !== hasMore) return false;
  return games.every(
    (game) =>
      game.playerCount != null &&
      (game.numPlayers == null || game.numPlayers === game.playerCount) &&
      typeof game.createdAt === 'string' &&
      (game.source == null || typeof game.source === 'string') &&
      (game.sourceAvailable === undefined || typeof game.sourceAvailable === 'boolean')
  );
}

type RecordedResult = Pick<
  GameSummary,
  'winnerId' | 'winnerSeat' | 'outcomeAvailable' | 'outcome' | 'resultReason'
>;

// Hosted games store game_completed in the draw category, even when a
// tiebreak selected a winner. Keep the detailed reason for display.
export function recordedReason(game: RecordedResult) {
  if (game.outcome === 'draw' && game.resultReason === 'game_completed') return game.resultReason;
  const reason = game.outcome || game.resultReason || null;
  // Older summaries can lack the tiebreak detail. The category alone
  // cannot explain a win, and a winning account does not identify a seat.
  return reason === 'draw' && (game.winnerId || game.winnerSeat != null) ? null : reason;
}

export function historyResult(game: RecordedResult, userId: string) {
  if (game.winnerId === userId) return 'Win';
  if (game.winnerId || game.winnerSeat != null) return 'Loss';
  if (game.outcomeAvailable === false) return 'Unavailable';
  return recordedReason(game) === 'abandonment' ? 'Abandoned' : 'Draw';
}

// Imported games can share a prefix and have identical board and result details.
export function countIdPrefixes(ids: readonly string[]) {
  const counts = new Map<string, number>();
  for (const id of ids) {
    const prefix = id.slice(0, 8);
    counts.set(prefix, (counts.get(prefix) ?? 0) + 1);
  }
  return counts;
}

// Keep the short form only when it identifies one game in this list.
export function gameIdLabels(games: readonly Pick<GameSummary, 'id'>[]) {
  const ids = games.map((game) => game.id);
  const counts = countIdPrefixes(ids);
  return new Map(
    ids.map((id) => {
      const prefix = id.slice(0, 8);
      return [id, prefix !== id && counts.get(prefix) === 1 ? prefix + '…' : id];
    })
  );
}

export function historyDate(value: unknown) {
  if (typeof value !== 'string' || !value) return null;
  const date = new Date(value);
  // userGamesRoute substitutes the Unix epoch when createdAt is unreadable.
  const timestamp = date.getTime();
  return Number.isFinite(timestamp) && timestamp !== 0 ? date : null;
}
