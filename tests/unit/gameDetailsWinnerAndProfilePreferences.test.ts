/**
 * R87 regression tests.
 *
 * A: GET /api/games/:gameId carries the winner (id, username, rating) next to
 *    the seated players, and `null` when the game has no winner.
 * B: PUT /api/users/profile never passes `preferences` to Prisma: the `User`
 *    model has no such column, so passing it made Prisma throw and the client
 *    got 500. The schema (zod object, default unknown-key rule) strips it.
 */
import express, { type NextFunction, type Request, type Response } from 'express';
import request from 'supertest';
import { useLoopbackApp } from '../helpers/loopbackApp';

function testErrorHandler(
  err: Error & { statusCode?: number; code?: string },
  _req: Request,
  res: Response,
  _next: NextFunction
) {
  const statusCode = err.statusCode || 500;
  const code = err.code || 'SERVER_ERROR';
  res.status(statusCode).json({
    success: false,
    error: { code, message: err.message || 'Internal server error' },
  });
}

let mockAuthUser: { id: string } | null = null;

const mockGameFindUnique = jest.fn();
const mockUserFindFirst = jest.fn();
const mockUserUpdate = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => ({
    game: { findUnique: mockGameFindUnique },
    user: {
      findFirst: mockUserFindFirst,
      findUnique: jest.fn(async () => ({ email: 'new@example.com' })),
      update: mockUserUpdate,
    },
  })),
  withQueryTimeoutStrict: jest.fn(async (promise: Promise<unknown>) => ({
    success: true,
    data: await promise,
  })),
}));

jest.mock('../../src/server/middleware/auth', () => ({
  authenticate: (req: Request & { user?: unknown }, _res: Response, next: NextFunction) => {
    req.user = mockAuthUser;
    next();
  },
  getAuthUserId: (req: { user?: { id?: string } }) => req.user?.id,
  AuthenticatedRequest: {},
}));

jest.mock('../../src/server/middleware/rateLimiter', () => ({
  consumeRateLimit: jest.fn().mockResolvedValue(undefined),
  adaptiveRateLimiter: () => (_req: Request, _res: Response, next: NextFunction) => next(),
  sandboxAiRateLimiter: (_req: Request, _res: Response, next: NextFunction) => next(),
  dataExportRateLimiter: (_req: Request, _res: Response, next: NextFunction) => next(),
  userRatingRateLimiter: (_req: Request, _res: Response, next: NextFunction) => next(),
  userSearchRateLimiter: (_req: Request, _res: Response, next: NextFunction) => next(),
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), error: jest.fn(), warn: jest.fn(), debug: jest.fn() },
  httpLogger: { info: jest.fn(), error: jest.fn(), warn: jest.fn() },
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
  RatingService: {
    getRatingHistory: jest.fn().mockResolvedValue({ history: [], total: 0 }),
    getPlayerRating: jest.fn(),
  },
  RatingUpdateResult: {},
}));

import gameRoutes, { setWebSocketServer } from '../../src/server/routes/game';
import userRoutes from '../../src/server/routes/user';
import { setWebSocketServer as setUserWebSocketServer } from '../../src/server/routes/user';
import { authenticate } from '../../src/server/middleware/auth';

const createTestApp = useLoopbackApp(() => {
  setWebSocketServer(null);
  setUserWebSocketServer(null);
  const app = express();
  app.use(express.json());
  app.use('/api/games', authenticate as express.RequestHandler, gameRoutes);
  app.use('/api/users', authenticate as express.RequestHandler, userRoutes);
  app.use(testErrorHandler);
  return app;
});

describe('GET /api/games/:gameId winner', () => {
  const publicProfile = (id: string, username: string, rating: number) => ({
    id,
    username,
    rating,
  });

  const PROFILE_SELECT = { select: { id: true, username: true, rating: true } };

  const baseGame = {
    id: 'game-abc',
    status: 'completed',
    allowSpectators: false,
    player1Id: 'user-1',
    player2Id: 'user-2',
    player3Id: null,
    player4Id: null,
    winnerId: 'user-2',
    player1: publicProfile('user-1', 'alice', 1500),
    player2: publicProfile('user-2', 'bob', 1600),
    player3: null,
    player4: null,
    moves: [],
  };

  beforeEach(() => {
    mockAuthUser = { id: 'user-1' };
  });

  it('asks Prisma for the winner with the same id/username/rating selection as the players', async () => {
    mockGameFindUnique.mockResolvedValue({
      ...baseGame,
      winner: publicProfile('user-2', 'bob', 1600),
    });

    await request(createTestApp()).get('/api/games/game-abc').expect(200);

    expect(mockGameFindUnique).toHaveBeenCalledTimes(1);
    expect(mockGameFindUnique).toHaveBeenCalledWith({
      where: { id: 'game-abc' },
      include: {
        player1: PROFILE_SELECT,
        player2: PROFILE_SELECT,
        player3: PROFILE_SELECT,
        player4: PROFILE_SELECT,
        winner: PROFILE_SELECT,
        moves: {
          orderBy: { moveNumber: 'asc' },
          include: { player: { select: { id: true, username: true } } },
        },
      },
    });
  });

  it('returns the winner object for a finished game', async () => {
    mockGameFindUnique.mockResolvedValue({
      ...baseGame,
      winner: publicProfile('user-2', 'bob', 1600),
    });

    const res = await request(createTestApp()).get('/api/games/game-abc').expect(200);

    expect(res.body.success).toBe(true);
    expect(res.body.data.game.winner).toEqual({ id: 'user-2', username: 'bob', rating: 1600 });
  });

  it('returns winner null for a game without a winner', async () => {
    mockGameFindUnique.mockResolvedValue({
      ...baseGame,
      status: 'active',
      winnerId: null,
      winner: null,
    });

    const res = await request(createTestApp()).get('/api/games/game-abc').expect(200);

    expect(res.body.data.game.winner).toBeNull();
  });

  it('does not leak winner fields outside id, username and rating', async () => {
    mockGameFindUnique.mockResolvedValue({
      ...baseGame,
      winner: {
        ...publicProfile('user-2', 'bob', 1600),
        email: 'bob@example.com',
        passwordHash: 'secret-hash',
      },
    });

    const res = await request(createTestApp()).get('/api/games/game-abc').expect(200);

    expect(res.body.data.game.winner).toEqual({ id: 'user-2', username: 'bob', rating: 1600 });
  });

  it('control: a non-participant on a game without spectators is still refused with 403', async () => {
    mockAuthUser = { id: 'stranger' };
    mockGameFindUnique.mockResolvedValue({
      ...baseGame,
      winner: publicProfile('user-2', 'bob', 1600),
    });

    const res = await request(createTestApp()).get('/api/games/game-abc').expect(403);

    expect(res.body).toEqual({
      success: false,
      error: { code: 'RESOURCE_ACCESS_DENIED', message: 'Access denied' },
    });
  });

  it('control: the same non-participant may read details when spectators are allowed', async () => {
    mockAuthUser = { id: 'stranger' };
    mockGameFindUnique.mockResolvedValue({
      ...baseGame,
      allowSpectators: true,
      winner: publicProfile('user-2', 'bob', 1600),
    });

    const res = await request(createTestApp()).get('/api/games/game-abc').expect(200);

    expect(res.body.data.game.winner).toEqual({ id: 'user-2', username: 'bob', rating: 1600 });
  });
});

describe('PUT /api/users/profile preferences', () => {
  const updatedRow = {
    id: 'user-123',
    email: 'test@example.com',
    username: 'newname',
    role: 'USER',
    rating: 1500,
  };

  const UPDATE_SELECT = {
    id: true,
    email: true,
    username: true,
    role: true,
    rating: true,
    gamesPlayed: true,
    gamesWon: true,
    createdAt: true,
    lastLoginAt: true,
    emailVerified: true,
    isActive: true,
  };

  beforeEach(() => {
    mockAuthUser = { id: 'user-123' };
    mockUserFindFirst.mockResolvedValue(null);
    mockUserUpdate.mockResolvedValue(updatedRow);
  });

  it('strips preferences: Prisma update gets only username and updatedAt, and the answer is 200', async () => {
    const res = await request(createTestApp())
      .put('/api/users/profile')
      .send({ username: 'newname', preferences: { boardTheme: 'dark', soundEnabled: false } })
      .expect(200);

    expect(mockUserUpdate).toHaveBeenCalledTimes(1);
    expect(mockUserUpdate).toHaveBeenCalledWith({
      where: { id: 'user-123' },
      data: { username: 'newname', updatedAt: expect.any(Date) },
      select: UPDATE_SELECT,
    });
    expect(Object.keys(mockUserUpdate.mock.calls[0][0].data)).not.toContain('preferences');
    expect(res.body.success).toBe(true);
    expect(res.body.data.user.username).toBe('newname');
  });

  it('control: without preferences the Prisma update gets the same data', async () => {
    await request(createTestApp())
      .put('/api/users/profile')
      .send({ username: 'newname' })
      .expect(200);

    expect(mockUserUpdate).toHaveBeenCalledTimes(1);
    expect(mockUserUpdate).toHaveBeenCalledWith({
      where: { id: 'user-123' },
      data: { username: 'newname', updatedAt: expect.any(Date) },
      select: UPDATE_SELECT,
    });
  });

  it('strips preferences and keeps username and email together', async () => {
    await request(createTestApp())
      .put('/api/users/profile')
      .send({ username: 'newname', email: 'new@example.com', preferences: { language: 'fr' } })
      .expect(200);

    expect(mockUserUpdate).toHaveBeenCalledTimes(1);
    expect(mockUserUpdate.mock.calls[0][0].data).toEqual({
      username: 'newname',
      email: 'new@example.com',
      updatedAt: expect.any(Date),
    });
  });
});

it('documents only the supported profile update fields', async () => {
  const { swaggerSpec } = await import('../../src/server/openapi/config');
  expect(swaggerSpec).toHaveProperty('components.schemas.UpdateProfileRequest.properties.username');
  expect(swaggerSpec).toHaveProperty('components.schemas.UpdateProfileRequest.properties.email');
  expect(swaggerSpec).not.toHaveProperty(
    'components.schemas.UpdateProfileRequest.properties.preferences'
  );
});
