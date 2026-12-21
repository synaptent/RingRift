import { z } from 'zod';
import type { GameSummary, UserGamesResponse } from '../services/api';

// Reject the whole page before showing or exporting a misleading partial result.
// Older games can lack dates, player counts or a human winner (AI victories).
const completedGame = z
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
    moveCount: z.number().int().nonnegative().safe(),
    isRated: z.boolean().optional(),
    outcome: z.string().nullish(),
    resultReason: z.string().nullish(),
  })
  .refine(
    (game) =>
      (game.playerCount ?? 0) <= game.maxPlayers && (game.winnerSeat ?? 0) <= game.maxPlayers
  );

export function isCompletedPage(data: UserGamesResponse, limit: number, offset = 0): boolean {
  const rows = data?.games;
  const pagination = data?.pagination;
  return (
    Array.isArray(rows) &&
    rows.length <= limit &&
    rows.every((row) => completedGame.safeParse(row).success) &&
    new Set(rows.map((row) => row.id)).size === rows.length &&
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
      (game.source == null || typeof game.source === 'string')
  );
}

// Hosted games store game_completed in the draw category, even when a
// tiebreak selected a winner. Keep the detailed reason for display.
export function recordedReason(game: GameSummary) {
  if (game.outcome === 'draw' && game.resultReason === 'game_completed') return game.resultReason;
  return game.outcome || game.resultReason || null;
}

export function historyResult(game: GameSummary, userId: string) {
  if (game.winnerId === userId) return 'Win';
  return game.winnerId || game.winnerSeat != null ? 'Loss' : 'Draw';
}

export function historyDate(value: unknown) {
  if (typeof value !== 'string' || !value) return null;
  const date = new Date(value);
  return Number.isFinite(date.getTime()) ? date : null;
}
