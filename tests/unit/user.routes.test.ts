/** @jest-environment-options {"customExportConditions":["node","node-addons"]} */
import express, { type Request, type Response, type NextFunction } from 'express';
import request from 'supertest';
import { useLoopbackApp } from '../helpers/loopbackApp';

// --- Mock state ---
let mockAuthUser: NonNullable<AuthenticatedRequest['user']>;
let mockAuthError: Error | null = null;

// Mock database responses
const mockFindUnique = jest.fn();
const mockFindFirst = jest.fn();
const mockBoardQuery = jest.fn();
const mockFindMany = jest.fn();
const mockUpdate = jest.fn();
const mockCount = jest.fn();
const mockTransaction = jest.fn((queries: Promise<unknown>[]) => Promise.all(queries));
const mockGetPlayerRating = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => ({
    $queryRaw: mockBoardQuery,
    $transaction: mockTransaction,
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
  withQueryTimeoutStrict: jest.fn(async (promise: Promise<unknown>) => ({
    success: true,
    data: await promise,
  })),
  TransactionClient: class {},
}));

jest.mock('../../src/server/middleware/auth', () => ({
  authenticate: (req: AuthenticatedRequest, _res: Response, next: NextFunction) => {
    if (mockAuthError) return next(mockAuthError);
    req.user = mockAuthUser;
    next();
  },
  getAuthUserId: (req: AuthenticatedRequest) => req.user?.id,
  AuthenticatedRequest: {},
}));

jest.mock('../../src/server/middleware/rateLimiter', () => {
  const pass = (_req: Request, _res: Response, next: NextFunction) => next();
  return { dataExportRateLimiter: pass, userRatingRateLimiter: pass, userSearchRateLimiter: pass };
});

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
    auth: { jwtSecret: 'test-secret-at-least-32-characters-long' },
  },
}));

jest.mock('../../src/server/services/RatingService', () => ({
  RatingService: {
    getRatingHistory: jest.fn().mockResolvedValue({ history: [], total: 0 }),
    getPlayerRating: (...args: unknown[]) => mockGetPlayerRating(...args),
  },
}));

// Import after mocks
import userRoutes from '../../src/server/routes/user';
import { httpLogger } from '../../src/server/utils/logger';
import { authenticate, type AuthenticatedRequest } from '../../src/server/middleware/auth';
import { errorHandler } from '../../src/server/middleware/errorHandler';
import { withQueryTimeoutStrict } from '../../src/server/database/connection';

const createTestApp = useLoopbackApp(() => {
  const app = express();
  app.use(express.json());
  const { setWebSocketServer } = require('../../src/server/routes/user');
  setWebSocketServer(null);
  // Add authenticate middleware like index.ts does at the mount level
  app.use('/api/users', authenticate, userRoutes);
  app.use(errorHandler);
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

  describe('public recent games', () => {
    const id = '11111111-1111-4111-8111-111111111111';
    const url = '/api/users/' + id + '/public-profile';

    it('keeps public stats when the optional game lookup rejects', async () => {
      mockFindUnique.mockResolvedValueOnce({ ...mockUser, id });
      mockFindMany.mockRejectedValueOnce(new Error('private database failure'));
      const res = await request(createTestApp()).get(url).expect(200);
      expect(res.body.data).toMatchObject({
        user: { id, gamesPlayed: mockUser.gamesPlayed, gamesWon: mockUser.gamesWon },
        recentGamesAvailable: false,
        recentGames: [],
      });
      expect(res.body.data.ratingHistory).toHaveLength(1);
      expect(res.text).not.toContain('private database failure');
      expect(httpLogger.warn).toHaveBeenCalledTimes(1);
      expect(httpLogger.warn).toHaveBeenCalledWith(
        expect.anything(),
        'Public recent games unavailable'
      );
    });

    it('keeps the timeout response for the required account', async () => {
      (withQueryTimeoutStrict as jest.Mock).mockResolvedValueOnce({
        success: false,
        reason: 'timeout',
      });
      await request(createTestApp()).get(url).expect(504);
      expect(mockFindMany).not.toHaveBeenCalled();
    });

    it('keeps the missing account response', async () => {
      mockFindUnique.mockResolvedValueOnce(null);
      await request(createTestApp()).get(url).expect(404);
      expect(mockFindMany).not.toHaveBeenCalled();
    });

    it('still fails the request when the required account lookup rejects', async () => {
      mockFindUnique.mockRejectedValueOnce(new Error('account unavailable'));
      const res = await request(createTestApp()).get(url).expect(500);
      expect(res.body.success).toBe(false);
      expect(mockFindMany).not.toHaveBeenCalled();
    });

    it('keeps stats available when the recent games lookup times out', async () => {
      (withQueryTimeoutStrict as jest.Mock)
        .mockResolvedValueOnce({ success: true, data: { ...mockUser, id } })
        .mockResolvedValueOnce({ success: false });
      const res = await request(createTestApp()).get(url).expect(200);
      expect(res.body.data).toMatchObject({
        user: { id, gamesPlayed: mockUser.gamesPlayed },
        recentGamesAvailable: false,
        recentGames: [],
      });
    });

    const row = { id: 'unreadable', boardType: 'square8', maxPlayers: 2, winnerId: null };

    it.each([
      ['malformed JSON', '{private-snapshot'],
      ['a non-object', '[]'],
      ['an out-of-range winner', { result: { reason: 'territory', winner: 3 } }],
      ['a missing result', {}],
      ['a missing territory winner', { result: { reason: 'territory' } }],
    ] as const)('isolates %s from other public results and stats', async (_, gameState) => {
      mockFindUnique.mockResolvedValueOnce({ ...mockUser, id });
      mockFindMany.mockResolvedValueOnce([
        { ...row, id: 'bot', gameState: { result: { reason: 'territory', winner: 1 } } },
        { ...row, gameState },
        { ...row, id: 'draw', gameState: { result: { reason: 'draw' } } },
        { ...row, id: 'human', winnerId: id, gameState },
      ]);
      const res = await request(createTestApp()).get(url).expect(200);
      expect(res.body.data.user).toMatchObject({ id, gamesPlayed: mockUser.gamesPlayed });
      expect(res.body.data.recentGamesAvailable).toBe(true);
      expect(res.body.data.recentGames).toEqual([
        { ...row, id: 'bot', winnerSeat: 1 },
        { ...row, outcomeAvailable: false },
        { ...row, id: 'draw' },
        { ...row, id: 'human', winnerId: id },
      ]);
      expect(res.text).not.toMatch(/gameState|private-snapshot|Invalid saved/);
    });

    it('reads results stored outside the saved game and reveals nothing else', async () => {
      const abandoned = { result: { reason: 'abandonment' } };
      const saved = { finalState: { secret: 'private-board' }, gameState: { secret: 'private' } };
      mockFindUnique.mockResolvedValueOnce({ ...mockUser, id });
      mockFindMany.mockResolvedValueOnce([
        { ...row, ...saved, id: 'left', gameState: abandoned },
        { ...row, ...saved, id: 'old-left', outcome: 'abandonment' },
        { ...row, ...saved, id: 'old-draw', outcome: 'draw' },
        { ...row, id: 'old-bot', outcome: 'timeout', finalState: { winner: 2 } },
        { ...row, ...saved, id: 'awarded', winnerId: id, outcome: 'abandonment' },
        { ...row, ...saved, id: 'lost', outcome: 'resignation' },
      ]);
      const res = await request(createTestApp()).get(url).expect(200);
      expect(res.body.data.recentGames).toEqual([
        { ...row, id: 'left', resultReason: 'abandonment' },
        { ...row, id: 'old-left', resultReason: 'abandonment' },
        { ...row, id: 'old-draw' },
        { ...row, id: 'old-bot', winnerSeat: 2 },
        { ...row, id: 'awarded', winnerId: id },
        { ...row, id: 'lost', outcomeAvailable: false },
      ]);
      expect(res.text).not.toMatch(/private|gameState|finalState|resignation/);
      const { select } = mockFindMany.mock.calls[0][0];
      expect(select).toMatchObject({ gameState: true, finalState: true, outcome: true });
    });

    it('distinguishes a successful lookup with no public results', async () => {
      mockFindUnique.mockResolvedValueOnce({ ...mockUser, id });
      mockFindMany.mockResolvedValueOnce([]);
      const res = await request(createTestApp()).get(url).expect(200);
      expect(mockFindMany).toHaveBeenCalledWith(
        expect.objectContaining({
          where: expect.objectContaining({
            allowSpectators: true,
            status: { in: ['completed', 'finished'] },
          }),
        })
      );
      expect(res.body.data).toMatchObject({ recentGamesAvailable: true, recentGames: [] });
    });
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

  describe('PUT /api/users/profile username rules', () => {
    const put = (username: string) =>
      request(createTestApp()).put('/api/users/profile').send({ username });

    beforeEach(() => {
      mockFindFirst.mockResolvedValue(null);
      mockUpdate.mockResolvedValue({ id: 'user-1' });
    });

    it('looks for the name without regard to capital letters, and takes _ literally', async () => {
      mockFindUnique.mockResolvedValue({ email: 'mine@example.com', username: 'mine' });
      await put('New_Name').expect(200);
      expect(mockFindFirst.mock.calls[0][0].where.username).toEqual({
        equals: 'New\\_Name',
        mode: 'insensitive',
      });
      expect(mockUpdate.mock.calls[0][0].data.username).toBe('New_Name');
    });

    it('refuses a reserved name', async () => {
      mockFindUnique.mockResolvedValue({ email: 'mine@example.com', username: 'mine' });
      const res = await put('Admin').expect(400);
      expect(res.body.error.message).toBe('This username is not available');
      expect(mockUpdate).not.toHaveBeenCalled();
    });

    it('still saves a name the account already has', async () => {
      mockFindUnique.mockResolvedValue({ email: 'mine@example.com', username: 'Admin' });
      mockFindFirst.mockResolvedValue({ id: 'someone-else' });
      await put('Admin').expect(200);
      expect(mockUpdate.mock.calls[0][0].data).not.toHaveProperty('username');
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

  describe('PUT /api/users/profile address confirmation', () => {
    const CLEARED = {
      emailVerified: false,
      verificationToken: null,
      verificationTokenExpires: null,
      verificationEmailSentAt: null,
      passwordResetToken: null,
      passwordResetExpires: null,
    };
    const put = async (email: string) => {
      mockUpdate.mockClear();
      mockFindFirst.mockResolvedValue(null);
      mockFindUnique.mockResolvedValue({ email: 'mine@example.com' });
      mockUpdate.mockResolvedValue({ id: 'user-1' });
      await request(createTestApp()).put('/api/users/profile').send({ email }).expect(200);
      return mockUpdate.mock.calls[0][0].data;
    };

    it('drops the confirmation and all emailed links when the address changes', async () => {
      expect(await put('new@example.com')).toMatchObject({ email: 'new@example.com', ...CLEARED });
    });

    it('keeps them when the same address is saved again', async () => {
      const data = await put('Mine@example.com');
      for (const field of Object.keys(CLEARED)) expect(data).not.toHaveProperty(field);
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

  describe('win rate across account and leaderboard views', () => {
    it.each([
      { gamesWon: 57, gamesPlayed: 800, expected: 7.13 },
      { gamesWon: 1, gamesPlayed: 3, expected: 33.33 },
      { gamesWon: 5, gamesPlayed: 3, expected: 100 },
      { gamesWon: -1, gamesPlayed: 3, expected: 0 },
    ])(
      'reports $gamesWon of $gamesPlayed consistently',
      async ({ gamesWon, gamesPlayed, expected }) => {
        const id = '11111111-1111-4111-8111-111111111111';
        const player = { id, username: 'Alice', rating: 1500, gamesWon, gamesPlayed };
        const app = createTestApp();
        mockFindUnique.mockResolvedValue({ ...mockUser, ...player });
        mockFindMany.mockResolvedValue([]);
        mockGetPlayerRating.mockResolvedValueOnce({ ...player, userId: id, rank: 1 });

        const rating = await request(app).get(`/api/users/${id}/rating`).expect(200);
        const profile = await request(app).get(`/api/users/${id}/public-profile`).expect(200);
        const stats = await request(app).get('/api/users/stats').expect(200);
        const exported = await request(app).get('/api/users/me/export').expect(200);

        mockFindMany.mockResolvedValueOnce([player]);
        mockCount.mockResolvedValueOnce(1);
        mockBoardQuery.mockResolvedValueOnce([{ ...player, total: 1 }]);
        const all = await request(app).get('/api/users/leaderboard').expect(200);
        const board = await request(app).get('/api/users/leaderboard?boardType=hex8').expect(200);
        const row = { ...player, rank: 1, winRate: expected };
        expect({
          rating: rating.body.data.winRate,
          profile: profile.body.data.user.winRate,
          stats: stats.body.data.stats.winRate,
          export: exported.body.statistics.winRate,
          global: all.body.data.users,
          filtered: board.body.data.users,
        }).toEqual({
          rating: expected,
          profile: expected,
          stats: expected,
          export: expected,
          global: [row],
          filtered: [row],
        });
      }
    );
  });

  describe('GET /api/users/leaderboard filters', () => {
    const NOW = new Date('2026-03-15T12:00:00.000Z');
    const query = () => mockBoardQuery.mock.calls[0][0];

    beforeEach(() => {
      mockFindMany.mockReset();
      mockBoardQuery.mockReset().mockResolvedValue([{ id: null, total: 0 }]);
    });
    afterEach(() => {
      jest.useRealTimers();
    });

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

    it('binds the board and page, counts all four seats and filters rated completed games', async () => {
      const res = await request(createTestApp())
        .get('/api/users/leaderboard?boardType=square8&offset=5&limit=20')
        .expect(200);
      expect(res.body.data.users).toEqual([]);
      expect(res.body.data.pagination.total).toBe(0);
      expect(mockBoardQuery).toHaveBeenCalledTimes(1);
      expect(mockFindMany).not.toHaveBeenCalled();
      const { sql, values } = query();
      expect(sql).toContain(`g."isRated" AND g.status IN ('completed', 'finished')`);
      expect(sql).toContain('u."isActive"');
      for (const n of [1, 2, 3, 4]) expect(sql).toContain(`g."player${n}Id"`);
      expect(sql).toContain('g."boardType" = ?::"BoardType"');
      expect(sql).not.toContain('square8');
      expect(sql).not.toContain('g."endedAt"');
      expect(sql).toContain('ORDER BY rating DESC, id ASC LIMIT ? OFFSET ?');
      expect(values).toEqual(['square8', 20, 5]);
    });

    it.each([
      ['week', 7],
      ['month', 30],
      ['year', 365],
    ] as const)('uses the rolling %s cutoff on endedAt', async (period, days) => {
      freeze();
      await request(createTestApp()).get(`/api/users/leaderboard?timePeriod=${period}`).expect(200);
      expect(query().sql).not.toContain('g."boardType"');
      expect(query().sql).toContain('g."endedAt" >= ?');
      expect(query().values).toEqual([new Date(NOW.getTime() - days * 86400000), 50, 0]);
    });

    it('combines both filters and keeps the count past the last page', async () => {
      freeze();
      mockBoardQuery.mockResolvedValueOnce([{ id: null, total: 3 }]);
      const res = await request(createTestApp())
        .get('/api/users/leaderboard?boardType=hex8&timePeriod=month&limit=2&offset=4')
        .expect(200);
      expect(query().values).toEqual(['hex8', new Date(NOW.getTime() - 30 * 86400000), 2, 4]);
      expect(res.body.data.pagination).toEqual({ limit: 2, offset: 4, total: 3, hasMore: false });
      expect(res.body.data.users).toEqual([]);
    });

    it.each(['/api/users/leaderboard', '/api/users/leaderboard?boardType=all&timePeriod=all'])(
      'does not query games without a real filter (%s)',
      async (url) => {
        mockFindMany.mockResolvedValueOnce([]);
        const app = createTestApp();
        await request(app).get(url).expect(200);

        expect(mockFindMany).toHaveBeenCalledTimes(1);
        expect(mockBoardQuery).not.toHaveBeenCalled();
        const arg = mockFindMany.mock.calls[0][0];
        expect(arg.where).toEqual({ isActive: true, gamesPlayed: { gt: 0 } });
      }
    );

    it('returns players, wins, games played and order from the filtered games', async () => {
      mockBoardQuery.mockResolvedValueOnce([
        { id: 'p2', username: 'bob', rating: 1700, gamesPlayed: 3, gamesWon: 1, total: 3 },
        { id: 'p1', username: 'alice', rating: 1600, gamesPlayed: 4, gamesWon: 2, total: 3 },
        { id: 'p3', username: 'cara', rating: 1500, gamesPlayed: 3, gamesWon: 1, total: 3 },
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
    });

    it('preserves absolute ranks on partial pages', async () => {
      mockBoardQuery.mockResolvedValueOnce([
        { id: 'p1', username: 'alice', rating: 1600, gamesPlayed: 2, gamesWon: 0, total: 3 },
      ]);
      const res = await request(createTestApp())
        .get('/api/users/leaderboard?boardType=hex8&limit=1&offset=1')
        .expect(200);
      expect(res.body.data.users[0]).toMatchObject({ rank: 2, winRate: 0 });
      expect(res.body.data.pagination.hasMore).toBe(true);
    });

    it('keeps the same order across pages of tied ratings as the filtered leaderboard', async () => {
      const app = createTestApp();
      const tied = { rating: 1500, gamesPlayed: 2, gamesWon: 1 };
      mockCount.mockResolvedValueOnce(2).mockResolvedValueOnce(2);
      for (const [offset, id] of ['a', 'b'].entries()) {
        mockFindMany.mockResolvedValueOnce([{ ...tied, id, username: id }]);
        const res = await request(app)
          .get(`/api/users/leaderboard?limit=1&offset=${offset}`)
          .expect(200);
        expect(mockFindMany.mock.calls[offset][0]).toMatchObject({
          orderBy: [{ rating: 'desc' }, { id: 'asc' }],
          take: 1,
          skip: offset,
        });
        expect(res.body.data.users).toEqual([
          { ...tied, id, username: id, rank: offset + 1, winRate: 50 },
        ]);
      }
    });

    it('counts and selects the unfiltered page on one snapshot, even beyond the last row', async () => {
      mockFindMany.mockResolvedValueOnce([]);
      mockCount.mockResolvedValueOnce(3);
      const res = await request(createTestApp())
        .get('/api/users/leaderboard?limit=2&offset=4')
        .expect(200);
      expect(mockTransaction).toHaveBeenCalledWith(expect.any(Array), {
        isolationLevel: 'RepeatableRead',
      });
      const [page, count] = mockTransaction.mock.calls[0][0];
      expect(page).toBe(mockFindMany.mock.results[0].value);
      expect(count).toBe(mockCount.mock.results[0].value);
      expect(mockCount).toHaveBeenCalledWith({ where: mockFindMany.mock.calls[0][0].where });
      expect(res.body.data).toEqual({
        users: [],
        filters: { boardType: 'all', timePeriod: 'all' },
        pagination: { total: 3, limit: 2, offset: 4, hasMore: false },
      });
    });

    it('does not return partial results if the count fails', async () => {
      mockFindMany.mockResolvedValueOnce([]);
      mockCount.mockRejectedValueOnce(new Error('count unavailable'));
      const res = await request(createTestApp()).get('/api/users/leaderboard').expect(500);
      expect(res.body.success).toBe(false);
      expect(res.body.data).toBeUndefined();
    });

    it('returns 504 for a timeout on the whole unfiltered page', async () => {
      mockFindMany.mockResolvedValueOnce([]);
      mockCount.mockResolvedValueOnce(0);
      jest
        .mocked(withQueryTimeoutStrict)
        .mockResolvedValueOnce({ success: false, reason: 'timeout' });
      const res = await request(createTestApp()).get('/api/users/leaderboard').expect(504);
      expect(res.body.error.code).toBe('SERVER_GATEWAY_TIMEOUT');
      expect(res.body.data).toBeUndefined();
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
