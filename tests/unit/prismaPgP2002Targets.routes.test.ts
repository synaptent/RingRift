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

const mockGameCreate = jest.fn();
const mockGameFindUnique = jest.fn();
const mockUserFindFirst = jest.fn();
const mockUserCreate = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => ({
    game: {
      create: mockGameCreate,
      findUnique: mockGameFindUnique,
    },
    user: {
      findFirst: mockUserFindFirst,
      create: mockUserCreate,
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
  generateToken: jest.fn(() => 'access-token'),
  generateRefreshToken: jest.fn(() => 'refresh-token'),
  verifyRefreshToken: jest.fn(),
  getTokenExpiryDates: jest.fn(() => ({
    accessTokenExpiresAt: new Date(Date.now() + 900_000),
    refreshTokenExpiresAt: new Date(Date.now() + 86_400_000),
  })),
  AuthenticatedRequest: {},
}));

jest.mock('../../src/server/middleware/rateLimiter', () => ({
  consumeRateLimit: jest.fn().mockResolvedValue({ allowed: true }),
  adaptiveRateLimiter: () => (_req: any, _res: any, next: any) => next(),
  sandboxAiRateLimiter: (_req: any, _res: any, next: any) => next(),
  dataExportRateLimiter: (_req: any, _res: any, next: any) => next(),
  userRatingRateLimiter: (_req: any, _res: any, next: any) => next(),
  userSearchRateLimiter: (_req: any, _res: any, next: any) => next(),
  authLoginRateLimiter: (_req: any, _res: any, next: any) => next(),
  authRegisterRateLimiter: (_req: any, _res: any, next: any) => next(),
  authPasswordResetRateLimiter: (_req: any, _res: any, next: any) => next(),
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), error: jest.fn(), warn: jest.fn(), debug: jest.fn() },
  httpLogger: { info: jest.fn(), error: jest.fn(), warn: jest.fn(), debug: jest.fn() },
  getRequestContext: jest.fn(() => ({})),
  withRequestContext: jest.fn((_req: any, meta: any) => meta),
}));

jest.mock('../../src/server/utils/email', () => ({
  sendVerificationEmail: jest.fn().mockResolvedValue(true),
  sendPasswordResetEmail: jest.fn().mockResolvedValue(true),
  isEmailServiceConfigured: jest.fn(() => false),
}));

jest.mock('../../src/server/config', () => ({
  config: {
    isDevelopment: true,
    isProduction: false,
    isTest: true,
    featureFlags: { sandboxAi: true, orchestrator: { adapterEnabled: false } },
    auth: {
      jwtSecret: 'test-secret-at-least-32-characters-long',
      jwtRefreshSecret: 'test-refresh-secret-at-least-32-chars',
      jwtExpiresIn: '15m',
      jwtRefreshExpiresIn: '7d',
      bcryptRounds: 4,
    },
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
import authRoutes from '../../src/server/routes/auth';
import { authenticate } from '../../src/server/middleware/auth';

const createApp = useLoopbackApp(() => {
  setWebSocketServer(null);
  const app = express();
  app.use(express.json());
  app.use('/api/games', authenticate, gameRoutes);
  app.use('/api/auth', authRoutes);
  app.use(testErrorHandler);
  return app;
});

function prismaPgP2002(constraint: { fields?: string[]; index?: string }) {
  return {
    code: 'P2002',
    meta: {
      driverAdapterError: {
        cause: { constraint },
      },
    },
  };
}

describe('Prisma 7 PrismaPg P2002 target extraction (EXT24-RR-07)', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockGameFindUnique.mockResolvedValue(null);
    mockUserFindFirst.mockResolvedValue(null);
  });

  it('retries POST /api/games on PrismaPg inviteCode P2002 (fields & index shapes) and succeeds', async () => {
    const createdGame = {
      id: 'game-retry-ok',
      boardType: 'square8',
      maxPlayers: 2,
      status: 'waiting',
      allowSpectators: true,
      inviteCode: 'RETRY123',
      player1: { id: 'user-123', username: 'alice', rating: 1200 },
    };
    mockGameCreate
      .mockRejectedValueOnce(prismaPgP2002({ fields: ['inviteCode'] }))
      .mockRejectedValueOnce(prismaPgP2002({ index: 'games_inviteCode_key' }))
      .mockResolvedValueOnce(createdGame);

    const res = await request(createApp())
      .post('/api/games')
      .send({
        boardType: 'square8',
        maxPlayers: 2,
        isRated: true,
        isPrivate: false,
        timeControl: { type: 'rapid', initialTime: 600, increment: 5 },
      });

    expect(res.status).toBe(201);
    expect(res.body.success).toBe(true);
    expect(res.body.data.game.id).toBe('game-retry-ok');
    expect(mockGameCreate).toHaveBeenCalledTimes(3);
  });

  it('does not falsely retry POST /api/games on unrelated PrismaPg P2002 constraint', async () => {
    mockGameCreate.mockRejectedValueOnce(prismaPgP2002({ fields: ['id'] }));

    const res = await request(createApp())
      .post('/api/games')
      .send({
        boardType: 'square8',
        maxPlayers: 2,
        isRated: true,
        isPrivate: false,
        timeControl: { type: 'rapid', initialTime: 600, increment: 5 },
      });

    expect(res.status).toBe(500);
    expect(mockGameCreate).toHaveBeenCalledTimes(1);
  });

  it('returns 409 USERNAME_EXISTS on POST /api/auth/register for PrismaPg username P2002 (fields & index shapes)', async () => {
    for (const constraint of [{ fields: ['username'] }, { index: 'users_username_key' }]) {
      mockUserCreate.mockRejectedValueOnce(prismaPgP2002(constraint));

      const res = await request(createApp()).post('/api/auth/register').send({
        email: 'fresh@example.com',
        username: 'taken_user',
        password: 'Password123!',
        confirmPassword: 'Password123!',
      });

      expect(res.status).toBe(409);
      expect(res.body.error.code).toBe('RESOURCE_USERNAME_EXISTS');
    }
  });

  it('keeps 409 EMAIL_EXISTS on POST /api/auth/register for PrismaPg email P2002', async () => {
    mockUserCreate.mockRejectedValueOnce(prismaPgP2002({ index: 'users_email_key' }));

    const res = await request(createApp()).post('/api/auth/register').send({
      email: 'taken@example.com',
      username: 'fresh_user',
      password: 'Password123!',
      confirmPassword: 'Password123!',
    });

    expect(res.status).toBe(409);
    expect(res.body.error.code).toBe('RESOURCE_EMAIL_EXISTS');
  });
});
