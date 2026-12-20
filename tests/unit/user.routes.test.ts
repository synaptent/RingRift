import express from 'express';
import request from 'supertest';
import { useLoopbackApp } from '../helpers/loopbackApp';

// Simple error handler
function testErrorHandler(err: any, _req: any, res: any, _next: any) {
  const statusCode = err.statusCode || 500;
  const code = err.code || 'SERVER_ERROR';
  res.status(statusCode).json({
    success: false,
    error: { code, message: err.message || 'Internal server error' },
  });
}

// --- Mock state ---
let mockAuthUser: any = null;
let mockAuthError: any = null;

// Mock database responses
const mockFindUnique = jest.fn();
const mockFindFirst = jest.fn();
const mockFindMany = jest.fn();
const mockUpdate = jest.fn();
const mockCount = jest.fn();
const mockGetPlayerRating = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => ({
    user: {
      findUnique: mockFindUnique,
      findFirst: mockFindFirst,
      findMany: mockFindMany,
      update: mockUpdate,
      count: mockCount,
    },
    game: { findMany: mockFindMany },
    ratingHistory: { findMany: mockFindMany, count: mockCount },
  })),
  withQueryTimeoutStrict: jest.fn(async (promise: Promise<any>) => ({
    success: true,
    data: await promise,
  })),
  TransactionClient: class {},
}));

jest.mock('../../src/server/middleware/auth', () => ({
  authenticate: (req: any, _res: any, next: any) => {
    if (mockAuthError) return next(mockAuthError);
    req.user = mockAuthUser;
    next();
  },
  getAuthUserId: (req: any) => req.user?.id,
  AuthenticatedRequest: {},
}));

jest.mock('../../src/server/middleware/rateLimiter', () => ({
  dataExportRateLimiter: (_req: any, _res: any, next: any) => next(),
  userRatingRateLimiter: (_req: any, _res: any, next: any) => next(),
  userSearchRateLimiter: (_req: any, _res: any, next: any) => next(),
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), error: jest.fn(), warn: jest.fn(), debug: jest.fn() },
  httpLogger: { info: jest.fn(), error: jest.fn(), warn: jest.fn() },
  getRequestContext: jest.fn(() => ({})),
  withRequestContext: jest.fn((_req: any, meta: any) => meta),
}));

jest.mock('../../src/server/config', () => ({
  config: {
    isDevelopment: true,
    isProduction: false,
    isTest: true,
    auth: { jwtSecret: 'test-secret-at-least-32-characters-long' },
  },
}));

jest.mock('../../src/server/services/RatingService', () => ({
  RatingService: {
    getRatingHistory: jest.fn().mockResolvedValue({ history: [], total: 0 }),
    getPlayerRating: (...args: any[]) => mockGetPlayerRating(...args),
  },
}));

// Import after mocks
import userRoutes from '../../src/server/routes/user';
import { authenticate } from '../../src/server/middleware/auth';
import { withQueryTimeoutStrict } from '../../src/server/database/connection';

const createTestApp = useLoopbackApp(() => {
  const app = express();
  app.use(express.json());
  const { setWebSocketServer } = require('../../src/server/routes/user');
  setWebSocketServer(null);
  // Add authenticate middleware like index.ts does at the mount level
  app.use('/api/users', authenticate as any, userRoutes);
  app.use(testErrorHandler);
  return app;
});

const mockUser = {
  id: 'user-123',
  email: 'test@example.com',
  username: 'testuser',
  role: 'USER',
  rating: 1500,
  gamesPlayed: 10,
  gamesWon: 6,
  createdAt: new Date('2025-01-01'),
  lastLoginAt: new Date('2025-06-01'),
  emailVerified: true,
  isActive: true,
};

describe('User HTTP routes', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockAuthUser = {
      id: 'user-123',
      email: 'test@example.com',
      username: 'testuser',
      role: 'USER',
    };
    mockAuthError = null;
  });

  describe('GET /api/users/profile', () => {
    it('returns user profile for authenticated user', async () => {
      mockFindUnique.mockResolvedValue(mockUser);
      const app = createTestApp();
      const res = await request(app).get('/api/users/profile').expect(200);

      expect(res.body.success).toBe(true);
      expect(res.body.data.user.username).toBe('testuser');
      expect(res.body.data.user.rating).toBe(1500);
    });

    it('returns 401 when not authenticated', async () => {
      mockAuthError = Object.assign(new Error('Auth required'), {
        statusCode: 401,
        code: 'AUTH_REQUIRED',
      });
      const app = createTestApp();
      await request(app).get('/api/users/profile').expect(401);
    });

    it('returns 404 when user not found in database', async () => {
      mockFindUnique.mockResolvedValue(null);
      const app = createTestApp();
      const res = await request(app).get('/api/users/profile').expect(404);

      expect(res.body.success).toBe(false);
    });
  });

  describe('PUT /api/users/profile', () => {
    it('updates username successfully', async () => {
      mockFindFirst.mockResolvedValue(null); // username not taken
      mockUpdate.mockResolvedValue({ ...mockUser, username: 'newname' });
      const app = createTestApp();
      const res = await request(app)
        .put('/api/users/profile')
        .send({ username: 'newname' })
        .expect(200);

      expect(res.body.success).toBe(true);
      expect(res.body.data.user.username).toBe('newname');
    });

    it('returns 409 when username is taken', async () => {
      mockFindFirst.mockResolvedValue({ id: 'other-user' }); // username taken
      const app = createTestApp();
      const res = await request(app)
        .put('/api/users/profile')
        .send({ username: 'takenname' })
        .expect(409);

      expect(res.body.success).toBe(false);
    });

    it('returns 401 when not authenticated', async () => {
      mockAuthError = Object.assign(new Error('Auth required'), {
        statusCode: 401,
        code: 'AUTH_REQUIRED',
      });
      const app = createTestApp();
      await request(app).put('/api/users/profile').send({ username: 'test' }).expect(401);
    });
  });

  describe('GET /api/users/stats', () => {
    it('returns user stats', async () => {
      mockFindUnique.mockResolvedValue({ rating: 1500, gamesPlayed: 10, gamesWon: 6 });
      mockFindMany.mockResolvedValue([]); // recent games
      const app = createTestApp();
      const res = await request(app).get('/api/users/stats').expect(200);

      expect(res.body.success).toBe(true);
    });

    it('returns 404 when user not found', async () => {
      mockFindUnique.mockResolvedValue(null);
      const app = createTestApp();
      await request(app).get('/api/users/stats').expect(404);
    });
  });

  describe('GET /api/users/:userId/rating', () => {
    it('returns 404 with the user-not-found code for an unknown user', async () => {
      mockGetPlayerRating.mockResolvedValue(null);
      const app = createTestApp();
      const res = await request(app)
        .get('/api/users/11111111-1111-4111-8111-111111111111/rating')
        .expect(404);

      expect(res.body.error.code).toBe('RESOURCE_USER_NOT_FOUND');
    });

    it('returns 504 (gateway timeout) when the query times out', async () => {
      mockGetPlayerRating.mockResolvedValue(null);
      (withQueryTimeoutStrict as jest.Mock).mockResolvedValueOnce({ success: false });
      const app = createTestApp();
      await request(app).get('/api/users/11111111-1111-4111-8111-111111111111/rating').expect(504);
    });

    it('returns 503 when the lookup rejects with a plain Error', async () => {
      mockGetPlayerRating.mockRejectedValue(new Error('connection reset'));
      const app = createTestApp();
      const res = await request(app)
        .get('/api/users/11111111-1111-4111-8111-111111111111/rating')
        .expect(503);

      expect(res.body.error.code).toBe('SERVER_DATABASE_UNAVAILABLE');
    });
  });

  describe('PUT /api/users/profile email normalisation', () => {
    it('looks up and stores the lowercased email and reports a clash with the existing error', async () => {
      mockFindFirst.mockResolvedValue({ id: 'other-user' });
      const app = createTestApp();
      const res = await request(app)
        .put('/api/users/profile')
        .send({ email: ' Other@Example.com ' })
        .expect(409);

      expect(res.body.error.code).toBe('RESOURCE_EMAIL_EXISTS');
      expect(mockFindFirst).toHaveBeenCalledWith(
        expect.objectContaining({
          where: expect.objectContaining({ email: 'other@example.com' }),
        })
      );
    });
  });

  describe('PUT /api/users/profile concurrent collisions', () => {
    it('returns 409 USERNAME_EXISTS when update hits P2002 on username', async () => {
      mockFindFirst.mockResolvedValue(null);
      mockUpdate.mockRejectedValue({ code: 'P2002', meta: { target: ['username'] } });
      const app = createTestApp();
      const res = await request(app)
        .put('/api/users/profile')
        .send({ username: 'racedname' })
        .expect(409);

      expect(res.body.error.code).toBe('RESOURCE_USERNAME_EXISTS');
    });

    it('returns 409 EMAIL_EXISTS when update hits P2002 on email', async () => {
      mockFindFirst.mockResolvedValue(null);
      mockUpdate.mockRejectedValue({ code: 'P2002', meta: { target: ['email'] } });
      const app = createTestApp();
      const res = await request(app)
        .put('/api/users/profile')
        .send({ email: 'race@example.com' })
        .expect(409);

      expect(res.body.error.code).toBe('RESOURCE_EMAIL_EXISTS');
    });

    it('returns 409 for P2002 without meta, chosen from the field being changed', async () => {
      mockFindFirst.mockResolvedValue(null);
      mockUpdate.mockRejectedValue({ code: 'P2002' });
      const app = createTestApp();
      const res = await request(app)
        .put('/api/users/profile')
        .send({ email: 'race@example.com' })
        .expect(409);

      expect(res.body.error.code).toBe('RESOURCE_EMAIL_EXISTS');
    });

    it('names email from adapter meta constraint fields when both fields change', async () => {
      mockFindFirst.mockResolvedValue(null);
      mockUpdate.mockRejectedValue({
        code: 'P2002',
        meta: {
          modelName: 'User',
          driverAdapterError: { cause: { constraint: { fields: ['email'] } } },
        },
      });
      const app = createTestApp();
      const res = await request(app)
        .put('/api/users/profile')
        .send({ username: 'racedname', email: 'race@example.com' })
        .expect(409);

      expect(res.body.error.code).toBe('RESOURCE_EMAIL_EXISTS');
    });

    it('names username from adapter meta constraint fields when both fields change', async () => {
      mockFindFirst.mockResolvedValue(null);
      mockUpdate.mockRejectedValue({
        code: 'P2002',
        meta: {
          modelName: 'User',
          driverAdapterError: { cause: { constraint: { fields: ['username'] } } },
        },
      });
      const app = createTestApp();
      const res = await request(app)
        .put('/api/users/profile')
        .send({ username: 'racedname', email: 'race@example.com' })
        .expect(409);

      expect(res.body.error.code).toBe('RESOURCE_USERNAME_EXISTS');
    });

    it('names email from adapter meta constraint index name', async () => {
      mockFindFirst.mockResolvedValue(null);
      mockUpdate.mockRejectedValue({
        code: 'P2002',
        meta: {
          modelName: 'User',
          driverAdapterError: { cause: { constraint: { index: 'User_email_key' } } },
        },
      });
      const app = createTestApp();
      const res = await request(app)
        .put('/api/users/profile')
        .send({ username: 'racedname', email: 'race@example.com' })
        .expect(409);

      expect(res.body.error.code).toBe('RESOURCE_EMAIL_EXISTS');
    });

    it('names username from adapter meta constraint index name', async () => {
      mockFindFirst.mockResolvedValue(null);
      mockUpdate.mockRejectedValue({
        code: 'P2002',
        meta: {
          modelName: 'User',
          driverAdapterError: { cause: { constraint: { index: 'User_username_key' } } },
        },
      });
      const app = createTestApp();
      const res = await request(app)
        .put('/api/users/profile')
        .send({ username: 'racedname', email: 'race@example.com' })
        .expect(409);

      expect(res.body.error.code).toBe('RESOURCE_USERNAME_EXISTS');
    });

    it('falls back to 409 when adapter meta driverAdapterError is null', async () => {
      mockFindFirst.mockResolvedValue(null);
      mockUpdate.mockRejectedValue({
        code: 'P2002',
        meta: { modelName: 'User', driverAdapterError: null },
      });
      const app = createTestApp();
      const res = await request(app)
        .put('/api/users/profile')
        .send({ username: 'racedname', email: 'race@example.com' })
        .expect(409);

      expect(res.body.error.code).toBe('RESOURCE_USERNAME_EXISTS');
    });

    it('falls back to 409 when adapter meta has no constraint', async () => {
      mockFindFirst.mockResolvedValue(null);
      mockUpdate.mockRejectedValue({ code: 'P2002', meta: { driverAdapterError: { cause: {} } } });
      const app = createTestApp();
      const res = await request(app)
        .put('/api/users/profile')
        .send({ username: 'racedname', email: 'race@example.com' })
        .expect(409);

      expect(res.body.error.code).toBe('RESOURCE_USERNAME_EXISTS');
    });

    it('leaves other update errors unchanged (500)', async () => {
      mockFindFirst.mockResolvedValue(null);
      mockUpdate.mockRejectedValue(new Error('boom'));
      const app = createTestApp();
      await request(app).put('/api/users/profile').send({ username: 'newname' }).expect(500);
    });
  });

  describe('GET /api/users/leaderboard filters', () => {
    const STATUSES = ['completed', 'finished'];
    const NOW = new Date('2026-03-15T12:00:00.000Z');
    const game = (
      id: string,
      winnerId: string | null,
      p1: string,
      p2: string,
      p3: string | null = null
    ) => ({
      id,
      winnerId,
      player1Id: p1,
      player2Id: p2,
      player3Id: p3,
      player4Id: null,
    });

    beforeEach(() => {
      mockFindMany.mockReset();
    });

    afterEach(() => {
      jest.useRealTimers();
    });

    const gameWhere = () => mockFindMany.mock.calls[0][0].where;

    // NOTE(owner): the filtered leaderboard ranks by overall stored rating (the user query's
    // orderBy), not by the filtered wins; it loads every matching game and user with no limit;
    // and games with a null endedAt (old rows) drop out of time filters.
    const freeze = () =>
      jest.useFakeTimers({
        now: NOW,
        doNotFake: [
          'setTimeout',
          'clearTimeout',
          'setInterval',
          'clearInterval',
          'setImmediate',
          'clearImmediate',
          'nextTick',
          'queueMicrotask',
          'performance',
        ],
      });

    it('boardType filter selects completed and finished rated games on that board', async () => {
      mockFindMany.mockResolvedValueOnce([]);
      const app = createTestApp();
      await request(app).get('/api/users/leaderboard?boardType=square8').expect(200);

      expect(gameWhere()).toEqual({
        status: { in: STATUSES },
        isRated: true,
        boardType: 'square8',
      });
    });

    it('timePeriod=week filters by endedAt seven days before the frozen clock', async () => {
      jest.useFakeTimers({
        now: NOW,
        doNotFake: [
          'setTimeout',
          'clearTimeout',
          'setInterval',
          'clearInterval',
          'setImmediate',
          'clearImmediate',
          'nextTick',
          'queueMicrotask',
          'performance',
        ],
      });
      mockFindMany.mockResolvedValueOnce([]);
      const app = createTestApp();
      await request(app).get('/api/users/leaderboard?timePeriod=week').expect(200);

      const where = gameWhere();
      expect(where.status).toEqual({ in: STATUSES });
      expect(where.isRated).toBe(true);
      expect(where).not.toHaveProperty('boardType');
      const expected = NOW.getTime() - 7 * 24 * 60 * 60 * 1000;
      expect(Math.abs(where.endedAt.gte.getTime() - expected)).toBeLessThan(1000);
    });

    it('applies both filters together', async () => {
      jest.useFakeTimers({
        now: NOW,
        doNotFake: [
          'setTimeout',
          'clearTimeout',
          'setInterval',
          'clearInterval',
          'setImmediate',
          'clearImmediate',
          'nextTick',
          'queueMicrotask',
          'performance',
        ],
      });
      mockFindMany.mockResolvedValueOnce([]);
      const app = createTestApp();
      await request(app).get('/api/users/leaderboard?boardType=hex8&timePeriod=month').expect(200);

      const where = gameWhere();
      expect(where.status).toEqual({ in: STATUSES });
      expect(where.isRated).toBe(true);
      expect(where.boardType).toBe('hex8');
      const expected = NOW.getTime() - 30 * 24 * 60 * 60 * 1000;
      expect(Math.abs(where.endedAt.gte.getTime() - expected)).toBeLessThan(1000);
    });

    it.each(['/api/users/leaderboard', '/api/users/leaderboard?boardType=all&timePeriod=all'])(
      'does not query games without a real filter (%s)',
      async (url) => {
        mockFindMany.mockResolvedValueOnce([]);
        const app = createTestApp();
        await request(app).get(url).expect(200);

        expect(mockFindMany).toHaveBeenCalledTimes(1);
        const arg = mockFindMany.mock.calls[0][0];
        expect(arg.where).toEqual({ isActive: true, gamesPlayed: { gt: 0 } });
      }
    );

    it('returns players, wins, games played and order from the filtered games', async () => {
      const games = [
        game('g1', 'p1', 'p1', 'p2'),
        game('g2', 'p3', 'p1', 'p3'),
        game('g3', 'p1', 'p1', 'p2'),
        game('g4', 'p2', 'p2', 'p3'),
        game('g5', null, 'p1', 'p3'),
      ];
      mockFindMany.mockResolvedValueOnce(games).mockResolvedValueOnce([
        { id: 'p2', username: 'bob', rating: 1700 },
        { id: 'p1', username: 'alice', rating: 1600 },
        { id: 'p3', username: 'cara', rating: 1500 },
      ]);
      const app = createTestApp();
      const res = await request(app).get('/api/users/leaderboard?boardType=square8').expect(200);

      expect(res.body.data.filters).toEqual({ boardType: 'square8', timePeriod: 'all' });
      expect(res.body.data.pagination).toEqual({ total: 3, limit: 50, offset: 0, hasMore: false });
      expect(res.body.data.users).toEqual([
        {
          id: 'p2',
          username: 'bob',
          rating: 1700,
          gamesPlayed: 3,
          gamesWon: 1,
          winRate: 33.33,
          rank: 1,
        },
        {
          id: 'p1',
          username: 'alice',
          rating: 1600,
          gamesPlayed: 4,
          gamesWon: 2,
          winRate: 50,
          rank: 2,
        },
        {
          id: 'p3',
          username: 'cara',
          rating: 1500,
          gamesPlayed: 3,
          gamesWon: 1,
          winRate: 33.33,
          rank: 3,
        },
      ]);
      const userQuery = mockFindMany.mock.calls[1][0];
      expect([...userQuery.where.id.in].sort()).toEqual(['p1', 'p2', 'p3']);
      expect(userQuery.where.isActive).toBe(true);
    });

    it.each([
      ['month', 30],
      ['year', 365],
    ])('timePeriod=%s filters by endedAt %i days before the frozen clock', async (period, days) => {
      freeze();
      mockFindMany.mockResolvedValueOnce([]);
      const app = createTestApp();
      await request(app).get(`/api/users/leaderboard?timePeriod=${period}`).expect(200);

      const where = gameWhere();
      expect(where.status).toEqual({ in: STATUSES });
      const expected = NOW.getTime() - days * 24 * 60 * 60 * 1000;
      expect(Math.abs(where.endedAt.gte.getTime() - expected)).toBeLessThan(1000);
    });

    it('orders the filtered user query by rating in the database (no in-memory sort)', async () => {
      mockFindMany
        .mockResolvedValueOnce([game('g1', 'p1', 'p1', 'p2')])
        .mockResolvedValueOnce([]);
      const app = createTestApp();
      await request(app).get('/api/users/leaderboard?boardType=square8').expect(200);

      expect(mockFindMany.mock.calls[1][0].orderBy).toEqual({ rating: 'desc' });
    });

    it('orders the unfiltered leaderboard query by rating', async () => {
      mockFindMany.mockResolvedValueOnce([]);
      const app = createTestApp();
      await request(app).get('/api/users/leaderboard').expect(200);

      expect(mockFindMany.mock.calls[0][0].orderBy).toEqual({ rating: 'desc' });
    });

    it('returns 504 when the game query times out', async () => {
      (withQueryTimeoutStrict as jest.Mock).mockResolvedValueOnce({ success: false });
      mockFindMany.mockResolvedValueOnce([]);
      const app = createTestApp();
      const res = await request(app).get('/api/users/leaderboard?boardType=square8').expect(504);

      expect(res.body.error.code).toBe('SERVER_GATEWAY_TIMEOUT');
    });
  });
});
