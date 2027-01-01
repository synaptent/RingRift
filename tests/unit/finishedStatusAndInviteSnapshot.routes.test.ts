import express, { type Request, type Response, type NextFunction } from 'express';
import request from 'supertest';
import { useLoopbackApp } from '../helpers/loopbackApp';
import { withQueryTimeoutStrict } from '../../src/server/database/connection';
import { errorHandler } from '../../src/server/middleware/errorHandler';

const mockGameFindMany = jest.fn();
const mockGameCount = jest.fn();
const mockListPlayers = jest.fn();
const mockTransaction = jest.fn((read: (tx: unknown) => Promise<unknown>) =>
  read({
    game: { findMany: mockGameFindMany, count: mockGameCount },
    user: { findMany: mockListPlayers },
  })
);
const mockGameFindUnique = jest.fn();
const mockUserFindUnique = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => ({
    $transaction: mockTransaction,
    game: {
      findMany: mockGameFindMany,
      count: mockGameCount,
      findUnique: mockGameFindUnique,
    },
    user: {
      findUnique: mockUserFindUnique,
    },
  })),
  withQueryTimeoutStrict: jest.fn(async (promise: Promise<unknown>) => ({
    success: true,
    data: await promise,
  })),
}));

jest.mock('../../src/server/middleware/auth', () => ({
  authenticate: (req: Request, _res: Response, next: NextFunction) => {
    Object.assign(req, { user: { id: 'user-123' } });
    next();
  },
  getAuthUserId: (req: { user?: { id: string } }) => req.user?.id,
  AuthenticatedRequest: {},
}));

jest.mock('../../src/server/middleware/rateLimiter', () => {
  const pass = (_req: Request, _res: Response, next: NextFunction) => next();
  return {
    consumeRateLimit: jest.fn().mockResolvedValue({ allowed: true }),
    adaptiveRateLimiter: () => pass,
    sandboxAiRateLimiter: pass,
    dataExportRateLimiter: pass,
    userRatingRateLimiter: pass,
    userSearchRateLimiter: pass,
  };
});

jest.mock('../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), error: jest.fn(), warn: jest.fn(), debug: jest.fn() },
  httpLogger: { info: jest.fn(), error: jest.fn(), warn: jest.fn(), debug: jest.fn() },
  getRequestContext: jest.fn(() => ({})),
  withRequestContext: jest.fn((_req: unknown, meta: unknown) => meta),
}));

jest.mock('../../src/server/config', () => ({
  config: {
    isDevelopment: true,
    isProduction: false,
    isTest: true,
    featureFlags: { sandboxAi: true, orchestrator: { adapterEnabled: false } },
    auth: { jwtSecret: 'test-secret-at-least-32-characters-long' },
    ai: { serviceUrl: 'http://localhost:5000' },
  },
}));

jest.mock('../../src/server/services/AIServiceClient', () => ({
  getAIServiceClient: jest.fn(() => null),
}));

jest.mock('../../src/server/services/RatingService', () => ({
  RatingService: { getRatingHistory: jest.fn().mockResolvedValue({ history: [], total: 0 }) },
  RatingUpdateResult: {},
}));

import gameRoutes, { setWebSocketServer } from '../../src/server/routes/game';
import userRoutes from '../../src/server/routes/user';
import { authenticate } from '../../src/server/middleware/auth';

const createApp = useLoopbackApp(() => {
  setWebSocketServer(null);
  const app = express();
  app.use(express.json());
  app.use('/api/games', authenticate, gameRoutes);
  app.use('/api/users', authenticate, userRoutes);
  app.use(errorHandler);
  return app;
});

describe('Finished-status listing parity & invite snapshot hardening (EXT24-RR-08)', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockGameFindMany.mockResolvedValue([]);
    mockGameCount.mockResolvedValue(0);
    mockUserFindUnique.mockResolvedValue({ rating: 1500, gamesPlayed: 4, gamesWon: 2 });
  });

  describe.each(['/api/games', '/api/users/games'])('%s personal game pages', (path) => {
    const seats = [1, 2, 3, 4].map((n) => ({ [`player${n}Id`]: 'user-123' }));

    it.each([
      ['boardType=hex8', { boardType: 'hex8' }],
      ['maxPlayers=4', { maxPlayers: 4 }],
      [
        'boardType=square19&maxPlayers=3&status=completed',
        {
          boardType: 'square19',
          maxPlayers: 3,
          status: { in: ['completed', 'finished'] },
        },
      ],
      ['boardType=hexagonal&status=active', { boardType: 'hexagonal', status: 'active' }],
    ] as const)('uses the same filters for entries and total with %s', async (filters, extra) => {
      mockGameCount.mockResolvedValueOnce(1);
      const response = await request(createApp())
        .get(`${path}?${filters}&limit=2&offset=2`)
        .expect(200);
      const where = { OR: seats, ...extra };
      expect(mockGameFindMany).toHaveBeenCalledWith(
        expect.objectContaining({ where, take: 2, skip: 2 })
      );
      expect(mockGameCount).toHaveBeenCalledWith({ where });
      expect(mockListPlayers).not.toHaveBeenCalled();
      expect(response.body.data).toEqual({
        games: [],
        pagination: { limit: 2, offset: 2, total: 1, hasMore: false },
      });
    });

    it('orders tied creation times consistently and counts on the same snapshot', async () => {
      await request(createApp()).get(path).expect(200);
      expect(mockGameFindMany).toHaveBeenCalledWith(
        expect.objectContaining({
          where: { OR: seats },
          orderBy: [{ createdAt: 'desc' }, { id: 'desc' }],
          take: 20,
          skip: 0,
        })
      );
      expect(mockTransaction).toHaveBeenCalledWith(expect.any(Function), {
        isolationLevel: 'RepeatableRead',
      });
    });

    it('reads each occupied seat once and matches by id across games', async () => {
      const alice = { id: 'user-123', username: 'Alice', rating: 1500 };
      const bob = { id: 'b', username: 'Bob', rating: 1300 };
      mockGameFindMany.mockResolvedValueOnce([
        { id: 'new', player1Id: alice.id, player2Id: null, player3Id: bob.id, player4Id: null },
        { id: 'old', player1Id: bob.id, player2Id: null, player3Id: null, player4Id: alice.id },
      ]);
      mockGameCount.mockResolvedValueOnce(3);
      mockListPlayers.mockResolvedValueOnce([bob, alice]);

      const response = await request(createApp()).get(`${path}?limit=2`).expect(200);
      expect(mockListPlayers).toHaveBeenCalledTimes(1);
      expect(mockListPlayers).toHaveBeenCalledWith({
        where: { id: { in: [alice.id, bob.id] } },
        select: { id: true, username: true, rating: true },
      });
      expect(response.body.data.games).toMatchObject([
        { id: 'new', player1: alice, player2: null, player3: bob, player4: null },
        { id: 'old', player1: bob, player2: null, player3: null, player4: alice },
      ]);
      expect(response.body.data.pagination).toEqual({
        total: 3,
        limit: 2,
        offset: 0,
        hasMore: true,
      });
    });

    it('does not return a partial page when the count fails', async () => {
      mockGameCount.mockRejectedValueOnce(new Error('count unavailable'));
      const response = await request(createApp()).get(path).expect(500);
      expect(response.body.success).toBe(false);
      expect(response.body.data).toBeUndefined();
    });

    it.each(['boardType=bad', 'maxPlayers=5'])('rejects %s before querying', async (invalid) => {
      await request(createApp()).get(`${path}?${invalid}`).expect(400);
      expect(mockGameFindMany).not.toHaveBeenCalled();
      expect(mockGameCount).not.toHaveBeenCalled();
    });
  });

  it('keeps the user history timeout response for the whole page', async () => {
    jest
      .mocked(withQueryTimeoutStrict)
      .mockResolvedValueOnce({ success: false, reason: 'timeout' });
    const response = await request(createApp()).get('/api/users/games').expect(504);
    expect(response.body.error.code).toBe('SERVER_GATEWAY_TIMEOUT');
    expect(response.body.data).toBeUndefined();
  });

  it('includes both completed and finished games on GET /api/games?status=completed', async () => {
    await request(createApp()).get('/api/games?status=completed').expect(200);
    expect(mockGameFindMany).toHaveBeenCalledWith(
      expect.objectContaining({
        where: expect.objectContaining({ status: { in: ['completed', 'finished'] } }),
      })
    );
    expect(mockGameCount).toHaveBeenCalledWith(
      expect.objectContaining({
        where: expect.objectContaining({ status: { in: ['completed', 'finished'] } }),
      })
    );
  });

  it('includes both completed and finished games on GET /api/users/games?status=completed', async () => {
    await request(createApp()).get('/api/users/games?status=completed').expect(200);
    expect(mockGameFindMany).toHaveBeenCalledWith(
      expect.objectContaining({
        where: expect.objectContaining({ status: { in: ['completed', 'finished'] } }),
      })
    );
  });

  it('includes both completed and finished games in GET /api/users/stats recentGames', async () => {
    await request(createApp()).get('/api/users/stats').expect(200);
    expect(mockGameFindMany).toHaveBeenCalledWith(
      expect.objectContaining({
        where: expect.objectContaining({ status: { in: ['completed', 'finished'] } }),
      })
    );
  });

  it('does not 500 GET /api/games/invite/:inviteCode on a corrupt snapshot and clamps playerCount', async () => {
    mockGameFindUnique.mockResolvedValueOnce({
      id: 'game-corrupt-snap',
      inviteCode: 'ABCD1234',
      allowSpectators: false,
      boardType: 'square8',
      maxPlayers: 2,
      status: 'waiting',
      isRated: false,
      player1Id: 'user-123',
      player2Id: null,
      player3Id: null,
      player4Id: null,
      player1: { id: 'user-123', username: 'alice', rating: 1500 },
      player2: null,
      player3: null,
      player4: null,
      gameState: '{malformed-json',
      createdAt: new Date('2026-03-01T00:00:00Z'),
    });

    const res = await request(createApp()).get('/api/games/invite/ABCD1234').expect(200);
    expect(res.body.data.game.playerCount).toBe(1);

    mockGameFindUnique.mockResolvedValueOnce({
      id: 'game-overcount-ai',
      inviteCode: 'WXYZ5678',
      allowSpectators: true,
      boardType: 'square8',
      maxPlayers: 2,
      status: 'waiting',
      isRated: false,
      player1Id: 'user-123',
      player2Id: null,
      player3Id: null,
      player4Id: null,
      player1: { id: 'user-123', username: 'alice', rating: 1500 },
      player2: null,
      player3: null,
      player4: null,
      gameState: { aiOpponents: { count: 99 } },
      createdAt: new Date('2026-03-01T00:00:00Z'),
    });

    const res2 = await request(createApp()).get('/api/games/invite/WXYZ5678').expect(200);
    expect(res2.body.data.game.playerCount).toBe(2);
  });
});
