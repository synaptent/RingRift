/** @jest-environment-options {"customExportConditions":["node","node-addons"]} */
/**
 * A game must have the same result on a player's public profile as on their
 * history, home and own profile pages. Both real routes read the same stored rows.
 */
import express, { Router, type NextFunction, type Request, type Response } from 'express';
import request from 'supertest';
import type { AuthenticatedRequest } from '../../src/server/middleware/auth';
import { useLoopbackApp } from '../helpers/loopbackApp';

const me = '550e8400-e29b-41d4-a716-446655440001';
const foe = '550e8400-e29b-41d4-a716-446655440002';
const mockGameFind = jest.fn();
const mockUserFind = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  withQueryTimeoutStrict: async (p: Promise<unknown>) => ({ success: true, data: await p }),
  getDatabaseClient: () => ({
    game: { findMany: mockGameFind, count: async () => 1 },
    user: { findUnique: mockUserFind },
  }),
}));
jest.mock('../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), error: jest.fn(), warn: jest.fn(), debug: jest.fn() },
  httpLogger: { info: jest.fn(), error: jest.fn(), warn: jest.fn() },
  getRequestContext: jest.fn(() => ({})),
  withRequestContext: jest.fn((_req: unknown, meta: unknown) => meta),
}));
jest.mock('../../src/server/middleware/rateLimiter', () => {
  const pass = (_req: unknown, _res: unknown, next: () => void) => next();
  return {
    consumeRateLimit: jest.fn(),
    adaptiveRateLimiter: jest.fn(() => pass),
    dataExportRateLimiter: pass,
    userRatingRateLimiter: pass,
    userSearchRateLimiter: pass,
  };
});
jest.mock('../../src/server/services/RatingService', () => ({
  RatingService: { getRatingHistory: jest.fn().mockResolvedValue({ history: [] }) },
}));

import { registerUserGamesRoute } from '../../src/server/routes/game/userGamesRoute';
import userRoutes from '../../src/server/routes/user';
import { historyResult } from '../../src/client/utils/completedGames';

const createApp = useLoopbackApp(() => {
  const app = express();
  app.use((req: Request, _res: Response, next: NextFunction) => {
    (req as AuthenticatedRequest).user = {
      id: me,
      username: 'Viewer',
      email: 'viewer@example.invalid',
      role: 'user',
    };
    next();
  });
  const games = Router();
  registerUserGamesRoute(games);
  app.use('/api/games', games);
  app.use('/api/users', userRoutes);
  return app;
});

const base = {
  id: 'game-1',
  boardType: 'square8',
  status: 'completed',
  maxPlayers: 2,
  isRated: false,
  allowSpectators: true,
  player1Id: me,
  player2Id: foe,
  player3Id: null,
  player4Id: null,
  player1: { id: me, username: 'Viewer' },
  player2: { id: foe, username: 'Opponent' },
  player3: null,
  player4: null,
  winnerId: null as string | null,
  winner: null,
  createdAt: new Date('2026-01-01T00:00:00Z'),
  endedAt: new Date('2026-01-01T01:00:00Z'),
  _count: { moves: 5 },
  gameState: '{}' as unknown,
  finalState: null as unknown,
  outcome: null as string | null,
  recordMetadata: { source: 'online_game' },
};
type Row = typeof base;

/** The columns the server writes when a game ends. */
const ended = (reason: string, winner?: number, winnerId: string | null = null): Row => ({
  ...base,
  winnerId,
  gameState: JSON.stringify({ result: { reason, ...(winner && { winner }) } }),
  finalState: { gameStatus: 'completed', ...(winner && { winner }) },
  outcome: reason === 'game_completed' ? 'draw' : reason,
});

const reasons = [
  'ring_elimination',
  'territory_control',
  'last_player_standing',
  'timeout',
  'resignation',
  'abandonment',
  'draw',
  'game_completed',
];

const cases: Array<[string, string, Row]> = [
  ...reasons.flatMap((reason): Array<[string, string, Row]> => [
    ['Win', `won by ${reason}`, ended(reason, 1, me)],
    ['Loss', `lost to a player by ${reason}`, ended(reason, 2, foe)],
    ['Loss', `lost to a computer by ${reason}`, ended(reason, 2)],
  ]),
  ['Abandoned', 'abandoned without a winner', ended('abandonment')],
  ['Abandoned', 'abandoned, outcome column only', { ...base, outcome: 'abandonment' }],
  ['Draw', 'a draw', ended('draw')],
  ['Draw', 'a stalemate without a winner', ended('game_completed')],
  ['Draw', 'a draw, outcome column only', { ...base, outcome: 'draw' }],
  ['Draw', 'a draw, final state only', { ...base, finalState: { gameResult: { reason: 'draw' } } }],
  ['Draw', 'a draw beside a text board', { ...base, outcome: 'draw', finalState: '{"board":{}}' }],
  ['Loss', 'an older computer win', { ...base, outcome: 'timeout', finalState: { winner: 2 } }],
  ['Loss', 'only a winning account', { ...base, winnerId: foe }],
  ['Unavailable', 'a resignation without a winner', { ...base, outcome: 'resignation' }],
  ['Unavailable', 'nothing recorded', base],
];

describe('public profile results', () => {
  it.each(cases)('shows %s on both for %s', async (expected, _name, row) => {
    // Honour select, so a column the route forgets to read stays missing.
    mockGameFind.mockImplementation(async ({ select }: { select?: Record<string, unknown> }) => [
      select
        ? Object.fromEntries(Object.keys(select).map((key) => [key, row[key as keyof Row]]))
        : row,
    ]);
    mockUserFind.mockResolvedValue({
      id: me,
      username: 'Viewer',
      rating: 1500,
      gamesPlayed: 1,
      gamesWon: 0,
      createdAt: new Date('2026-01-01T00:00:00Z'),
    });
    const app = createApp();
    const own = await request(app).get(`/api/games/user/${me}?status=completed`).expect(200);
    const open = await request(app).get(`/api/users/${me}/public-profile`).expect(200);
    const [shown] = open.body.data.recentGames;
    expect(historyResult(own.body.data.games[0], me)).toBe(expected);
    expect(historyResult(shown, me)).toBe(expected);

    const visible = ['id', 'boardType', 'winnerId', 'endedAt', 'maxPlayers'];
    visible.push('player1', 'player2', 'player3', 'player4');
    const result = ['winnerSeat', 'outcomeAvailable', 'resultReason'];
    expect(Object.keys(shown).filter((key) => ![...visible, ...result].includes(key))).toEqual([]);
  });
});
