import express from 'express';
import request from 'supertest';
import { useLoopbackApp } from '../helpers/loopbackApp';

function testErrorHandler(err: any, _req: any, res: any, _next: any) {
  const statusCode = err.statusCode || 500;
  const code = err.code || 'SERVER_ERROR';
  res.status(statusCode).json({
    success: false,
    error: { code, message: err.message || 'Internal server error' },
  });
}

const mockGameFindMany = jest.fn();
const mockGameCount = jest.fn();
const mockGameFindUnique = jest.fn();
const mockUserFindUnique = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => ({
    game: {
      findMany: mockGameFindMany,
      count: mockGameCount,
      findUnique: mockGameFindUnique,
    },
    user: {
      findUnique: mockUserFindUnique,
    },
  })),
  withQueryTimeoutStrict: jest.fn(async (promise: Promise<any>) => ({
    success: true,
    data: await promise,
  })),
}));

jest.mock('../../src/server/middleware/auth', () => ({
  authenticate: (req: any, _res: any, next: any) => {
    req.user = { id: 'user-123' };
    next();
  },
  getAuthUserId: (req: any) => req.user?.id,
  AuthenticatedRequest: {},
}));

jest.mock('../../src/server/middleware/rateLimiter', () => ({
  consumeRateLimit: jest.fn().mockResolvedValue({ allowed: true }),
  adaptiveRateLimiter: () => (_req: any, _res: any, next: any) => next(),
  sandboxAiRateLimiter: (_req: any, _res: any, next: any) => next(),
  dataExportRateLimiter: (_req: any, _res: any, next: any) => next(),
  userRatingRateLimiter: (_req: any, _res: any, next: any) => next(),
  userSearchRateLimiter: (_req: any, _res: any, next: any) => next(),
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), error: jest.fn(), warn: jest.fn(), debug: jest.fn() },
  httpLogger: { info: jest.fn(), error: jest.fn(), warn: jest.fn(), debug: jest.fn() },
  getRequestContext: jest.fn(() => ({})),
  withRequestContext: jest.fn((_req: any, meta: any) => meta),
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
  app.use(testErrorHandler);
  return app;
});

describe('Finished-status listing parity & invite snapshot hardening (EXT24-RR-08)', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockGameFindMany.mockResolvedValue([]);
    mockGameCount.mockResolvedValue(0);
    mockUserFindUnique.mockResolvedValue({ rating: 1500, gamesPlayed: 4, gamesWon: 2 });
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
