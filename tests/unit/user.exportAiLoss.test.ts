import express from 'express';
import request from 'supertest';
import { mockDb, prismaStub, resetPrismaMockDb } from '../utils/prismaTestUtils';

type GameQuery = { where: { id?: { in: string[] } }; select: Record<string, unknown> };
const mockGameFindMany = jest.fn(async (_query: GameQuery): Promise<unknown[]> => []);
const mockPrismaStub = {
  ...prismaStub,
  game: {
    findMany: mockGameFindMany,
  },
};

jest.mock('../../src/server/middleware/rateLimiter', () => ({
  authRegisterRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  authPasswordResetRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  rateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  userSearchRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  userRatingRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  dataExportRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
}));

jest.mock('../../src/server/utils/logger', () => {
  const logger = {
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
    debug: jest.fn(),
  };
  const withRequestContext = (_req: unknown, meta: Record<string, unknown> = {}) => meta;
  const httpLogger = {
    info: (req: unknown, message: string, meta?: Record<string, unknown>) =>
      logger.info(message, withRequestContext(req, meta)),
    warn: (req: unknown, message: string, meta?: Record<string, unknown>) =>
      logger.warn(message, withRequestContext(req, meta)),
    error: (req: unknown, message: string, meta?: Record<string, unknown>) =>
      logger.error(message, withRequestContext(req, meta)),
    debug: (req: unknown, message: string, meta?: Record<string, unknown>) =>
      logger.debug(message, withRequestContext(req, meta)),
  };
  return {
    logger,
    httpLogger,
    withRequestContext,
    redactEmail: (email: string | null | undefined) => email ?? undefined,
    maskSensitiveData: (obj: unknown) => obj,
    maskHeaders: (headers: Record<string, string | string[] | undefined>) => headers,
    stream: { write: jest.fn() },
  };
});

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => mockPrismaStub,
  withQueryTimeoutStrict: async <T>(promise: Promise<T>) => ({
    success: true as const,
    data: await promise,
  }),
}));

jest.mock('../../src/server/services/RatingService', () => ({
  RatingService: {
    getRatingHistory: jest.fn(async () => ({ history: [] })),
    getPlayerRating: jest.fn(),
  },
}));

import userRoutes from '../../src/server/routes/user';
import { errorHandler } from '../../src/server/middleware/errorHandler';

const AUTH_USER = {
  id: 'human-player-1',
  email: 'player1@example.com',
  username: 'player1',
  role: 'USER',
};

const createTestApp = () => {
  const app = express();
  app.use(express.json());
  app.use('/api/users', (req, _res, next) => {
    (req as { user?: typeof AUTH_USER }).user = AUTH_USER;
    next();
  });
  app.use('/api/users', userRoutes);
  app.use(errorHandler);
  return app;
};

describe('GET /api/users/me/export AI loss vs draw regression (RR15-1)', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    resetPrismaMockDb();

    mockDb.users.push({
      id: AUTH_USER.id,
      email: AUTH_USER.email,
      username: AUTH_USER.username,
      passwordHash: 'hashed:Password123',
      role: 'USER',
      rating: 1200,
      gamesPlayed: 5,
      gamesWon: 1,
      emailVerified: true,
      isActive: true,
      createdAt: new Date('2026-01-01T00:00:00.000Z'),
      updatedAt: new Date('2026-01-02T00:00:00.000Z'),
      lastLoginAt: new Date('2026-01-02T00:00:00.000Z'),
      deletedAt: null,
      tokenVersion: 0,
    });
  });

  it('classifies human losses against AI (winnerId=null) as loss while preserving true draws and human results', async () => {
    const baseGame = {
      createdAt: new Date('2026-01-02T00:00:00.000Z'),
      startedAt: new Date('2026-01-02T00:00:05.000Z'),
      endedAt: new Date('2026-01-02T00:10:00.000Z'),
      status: 'completed',
      boardType: 'square8',
      maxPlayers: 2,
      isRated: false,
      player1Id: AUTH_USER.id,
      player2Id: null,
      player3Id: null,
      player4Id: null,
      player1: { id: AUTH_USER.id, username: AUTH_USER.username },
      player2: null,
      player3: null,
      player4: null,
      moves: [],
    };

    const rows = [
      {
        ...baseGame,
        id: 'game-ai-loss-full',
        winnerId: null,
        outcome: 'ring_elimination',
        gameState: {
          aiOpponents: { count: 1, difficulty: [5] },
          result: { winner: 2, reason: 'ring_elimination' },
        },
      },
      {
        ...baseGame,
        id: 'game-ai-loss-snapshot-only',
        winnerId: null,
        outcome: null,
        gameState: {
          aiOpponents: { count: 1, difficulty: [5] },
          result: { winner: 2, reason: 'territory_control' },
        },
      },
      {
        ...baseGame,
        id: 'game-ai-loss-outcome-only',
        winnerId: null,
        outcome: 'resignation',
        gameState: {},
      },
      {
        ...baseGame,
        id: 'old-tiebreak',
        status: 'finished',
        winnerId: null,
        outcome: 'draw',
        gameState: {},
        finalState: { winner: 2, history: ['synthetic-position'] },
      },
      {
        ...baseGame,
        id: 'awarded',
        winnerId: null,
        outcome: 'abandonment',
        gameState: {},
        finalState: JSON.stringify({ gameResult: { winner: 2, reason: 'abandonment' } }),
      },
      {
        ...baseGame,
        id: 'unawarded',
        winnerId: null,
        outcome: null,
        gameState: {},
        finalState: { gameResult: { reason: 'abandonment' } },
      },
      {
        ...baseGame,
        id: 'explicit-draw',
        winnerId: null,
        outcome: 'draw',
        gameState: { result: { winner: null, reason: 'draw' } },
        finalState: { winner: 2 },
      },
      {
        ...baseGame,
        id: 'bad-final',
        winnerId: null,
        outcome: null,
        gameState: { result: { winner: 2, reason: 'territory_control' } },
        finalState: 'unreadable',
      },
      {
        ...baseGame,
        id: 'game-true-draw',
        winnerId: null,
        outcome: 'draw',
        gameState: {
          result: { reason: 'draw' },
        },
      },
      {
        ...baseGame,
        id: 'game-human-win',
        winnerId: AUTH_USER.id,
        outcome: 'ring_elimination',
        gameState: {
          result: { winner: 1, reason: 'ring_elimination' },
        },
      },
      {
        ...baseGame,
        id: 'game-human-loss',
        winnerId: 'human-player-2',
        player2Id: 'human-player-2',
        player2: { id: 'human-player-2', username: 'player2' },
        outcome: 'territory_control',
        gameState: {
          result: { winner: 2, reason: 'territory_control' },
        },
      },
    ];
    // Like the database, return only the columns and rows each query asks for.
    mockGameFindMany.mockImplementation(async (query) => {
      const ids = query.where.id?.in;
      return rows
        .filter((row) => !ids || ids.includes(row.id))
        .map((row) =>
          Object.fromEntries(Object.entries(row).filter(([column]) => query.select[column]))
        );
    });

    const res = await request(createTestApp()).get('/api/users/me/export').expect(200);

    // The saved position is large, so it is read only where the outcome is not enough.
    const queries = mockGameFindMany.mock.calls.map(([query]) => query);
    expect(queries).toHaveLength(2);
    expect(queries[0].select).not.toHaveProperty('gameState');
    expect(queries[0].select).not.toHaveProperty('finalState');
    expect(queries[1].where.id?.in).toEqual([
      'game-ai-loss-snapshot-only',
      'old-tiebreak',
      'awarded',
      'unawarded',
      'explicit-draw',
      'bad-final',
      'game-true-draw',
    ]);
    expect(res.text).not.toMatch(/synthetic-position|gameState|finalState/);

    const byId = Object.fromEntries(
      (res.body.games as Array<{ id: string; result: string }>).map((g) => [g.id, g.result])
    );

    expect(byId['game-ai-loss-full']).toBe('loss');
    expect(byId['game-ai-loss-snapshot-only']).toBe('loss');
    expect(byId['game-ai-loss-outcome-only']).toBe('loss');

    expect([byId['old-tiebreak'], byId.awarded, byId['bad-final']]).toEqual([
      'loss',
      'loss',
      'loss',
    ]);

    expect(byId['explicit-draw']).toBe('draw');
    expect(byId.unawarded).toBe('abandoned');

    // Controls: true draw, human win, and human loss remain accurate.
    expect(byId['game-true-draw']).toBe('draw');
    expect(byId['game-human-win']).toBe('win');
    expect(byId['game-human-loss']).toBe('loss');
  });

  it('resolves only ambiguous games in bounded batches without changing export order', async () => {
    const rows = Array.from({ length: 21 }, (_, i) => ({
      id: 'game-' + i,
      status: 'completed',
      maxPlayers: 2,
      player1Id: AUTH_USER.id,
      winnerId: null,
      outcome: 'draw',
      moves: [],
    }));
    mockGameFindMany.mockImplementation(async ({ where, select }) => {
      if (!where.id) return rows;
      expect(select).toMatchObject({ gameState: true, finalState: true });
      return rows
        .filter((row) => where.id?.in.includes(row.id))
        .reverse()
        .map((row) => ({
          ...row,
          gameState: row.id === 'game-20' ? 'unreadable' : {},
          finalState: row.id === 'game-1' || row.id === 'game-20' ? { winner: 2 } : {},
        }));
    });

    const res = await request(createTestApp()).get('/api/users/me/export').expect(200);
    const batches = mockGameFindMany.mock.calls.slice(1).map(([query]) => query.where.id?.in);
    expect(batches.map((ids) => ids?.length)).toEqual([20, 1]);
    expect(res.body.games).toEqual(
      rows.map(({ id }) =>
        expect.objectContaining({
          id,
          result: id === 'game-1' || id === 'game-20' ? 'loss' : 'draw',
        })
      )
    );
  });
});
