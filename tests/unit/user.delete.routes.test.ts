import express from 'express';
import request from 'supertest';
import userRoutes, {
  DELETED_USER_PREFIX,
  DELETED_USER_DISPLAY_NAME,
  isDeletedUserUsername,
  getDisplayUsername,
  setWebSocketServer,
} from '../../src/server/routes/user';
import { withDisplayName } from '../../src/server/utils/deletedUsers';
import authRoutes, { __testResetLoginLockoutState } from '../../src/server/routes/auth';
import { errorHandler, createError } from '../../src/server/middleware/errorHandler';
import * as authModule from '../../src/server/middleware/auth';
import { mockDb, prismaStub, resetPrismaMockDb } from '../utils/prismaTestUtils';

// Stub out rate limiting so tests don't depend on Redis or global state.
jest.mock('../../src/server/middleware/rateLimiter', () => ({
  authRegisterRateLimiter: (_req: any, _res: any, next: any) => next(),
  authPasswordResetRateLimiter: (_req: any, _res: any, next: any) => next(),
  rateLimiter: (_req: any, _res: any, next: any) => next(),
  userSearchRateLimiter: (_req: any, _res: any, next: any) => next(),
  userRatingRateLimiter: (_req: any, _res: any, next: any) => next(),
  dataExportRateLimiter: (_req: any, _res: any, next: any) => next(),
}));

// Mocked database client, defaulting to the shared prismaStub.
let mockDatabaseClient: any = prismaStub;

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => mockDatabaseClient,
}));

// Mock auth helpers so we don't depend on real JWT configuration.
jest.mock('../../src/server/middleware/auth', () => {
  const actual = jest.requireActual('../../src/server/middleware/auth');
  const generateToken = jest.fn(() => 'ACCESS_TOKEN');
  const generateRefreshToken = jest.fn(() => 'REFRESH_TOKEN');
  const verifyRefreshToken = jest.fn(() => ({
    userId: 'auth-user-1',
    email: 'user1@example.com',
    tokenVersion: 0,
  }));
  const authenticate = jest.fn((req: any, _res: any, next: any) => {
    // Default authenticated user for tests that hit /api/users.
    req.user = {
      id: 'auth-user-1',
      email: 'user1@example.com',
      username: 'user1',
      role: 'USER',
    };
    next();
  });

  return {
    ...actual,
    generateToken,
    generateRefreshToken,
    verifyRefreshToken,
    authenticate,
  };
});

// Mock bcrypt to keep hashing/compare deterministic.
jest.mock('bcryptjs', () => ({
  hash: jest.fn(async (password: string) => `hashed:${password}`),
  compare: jest.fn(async (password: string, hashed: string) => hashed === `hashed:${password}`),
}));

// --- Test app factory ---------------------------------------------------

function createTestApp() {
  const app = express();
  app.use(express.json());
  app.use('/api/auth', authRoutes);
  // Mirror main routing: /api/users is protected by authenticate middleware.
  app.use('/api/users', (authModule as any).authenticate, userRoutes);
  app.use(errorHandler);
  return app;
}

// Convenience alias for the mocked auth module so tests can override behaviour.
const mockedAuth = authModule as jest.Mocked<typeof authModule>;

describe('User account deletion HTTP route', () => {
  beforeEach(() => {
    resetPrismaMockDb();
    __testResetLoginLockoutState();
    mockDatabaseClient = prismaStub;

    // Reset authenticate to its default stubbed implementation for each test.
    mockedAuth.authenticate.mockClear();
  });

  it('DELETE /api/users/me requires authentication', async () => {
    const app = createTestApp();
    const initialUserCount = mockDb.users.length;

    // Force the mocked authenticate middleware to fail for this request.
    mockedAuth.authenticate.mockImplementationOnce(async (_req: any, _res: any, next: any) => {
      next(createError('Authentication token required', 401, 'TOKEN_REQUIRED'));
    });

    const res = await request(app).delete('/api/users/me').send({}).expect(401);

    expect(res.body.success).toBe(false);
    expect(res.body.error.code).toBe('AUTH_TOKEN_REQUIRED');
    expect(mockDb.users.length).toBe(initialUserCount);
  });

  it('soft-deletes the current user, revokes tokens, and anonymises PII', async () => {
    const now = new Date();

    mockDb.users.push({
      id: 'auth-user-1',
      email: 'user1@example.com',
      username: 'user1',
      passwordHash: 'hashed:Secret123',
      role: 'USER',
      rating: 1200,
      gamesPlayed: 0,
      gamesWon: 0,
      emailVerified: true,
      isActive: true,
      createdAt: now,
      updatedAt: now,
      lastLoginAt: null,
      tokenVersion: 0,
      verificationToken: 'verify-token',
      verificationTokenExpires: new Date(now.getTime() + 60 * 60 * 1000),
      passwordResetToken: 'reset-token',
      passwordResetExpires: new Date(now.getTime() + 60 * 60 * 1000),
      deletedAt: null,
    });

    mockDb.refreshTokens.push(
      {
        id: 'rt-1',
        token: 'T1',
        userId: 'auth-user-1',
        expiresAt: new Date(now.getTime() + 60 * 60 * 1000),
      },
      {
        id: 'rt-2',
        token: 'T2',
        userId: 'other-user',
        expiresAt: new Date(now.getTime() + 60 * 60 * 1000),
      }
    );

    const app = createTestApp();

    const res = await request(app).delete('/api/users/me').send({}).expect(200);

    expect(res.body.success).toBe(true);
    expect(res.body.message).toBe('Account deleted successfully');

    const updated = mockDb.users.find((u) => u.id === 'auth-user-1') as any;
    expect(updated).toBeDefined();
    expect(updated.isActive).toBe(false);
    expect(updated.deletedAt).toBeInstanceOf(Date);
    expect(updated.tokenVersion).toBe(1);

    // PII anonymisation
    expect(updated.email).toBe(`deleted+${updated.id}@example.invalid`);
    expect(updated.username).toBe(`DeletedPlayer_${String(updated.id).slice(-8)}`);

    // Reset/verification tokens cleared
    expect(updated.verificationToken).toBeNull();
    expect(updated.verificationTokenExpires).toBeNull();
    expect(updated.passwordResetToken).toBeNull();
    expect(updated.passwordResetExpires).toBeNull();

    // All refresh tokens for this user are deleted; others are preserved.
    const remainingForUser = mockDb.refreshTokens.filter((rt) => rt.userId === 'auth-user-1');
    expect(remainingForUser).toHaveLength(0);
    const remainingForOthers = mockDb.refreshTokens.filter((rt) => rt.userId === 'other-user');
    expect(remainingForOthers).toHaveLength(1);
  });

  it('hides the name in loaded games before the sockets close, and only if it succeeds', async () => {
    // Not the account that the other tests delete: the server remembers that one.
    const player = { id: 'auth-user-2', username: 'user2' };
    let nameAtClose: string | undefined;
    const terminateUserSessions = jest.fn(() => {
      nameAtClose = withDisplayName(player).username;
      return 1;
    });
    setWebSocketServer({ terminateUserSessions } as never);
    mockedAuth.authenticate.mockImplementation(async (req: any, _res: any, next: any) => {
      req.user = { ...player, email: 'user2@example.com', role: 'USER' };
      next();
    });
    try {
      const app = createTestApp();
      await request(app).delete('/api/users/me').send({}).expect(404);
      expect(withDisplayName(player)).toEqual(player);

      mockDb.users.push({ ...player, email: 'user2@example.com', tokenVersion: 0 } as any);
      await request(app).delete('/api/users/me').send({}).expect(200);
      expect(nameAtClose).toBe(DELETED_USER_DISPLAY_NAME);
      expect(terminateUserSessions).toHaveBeenCalledTimes(1);
    } finally {
      setWebSocketServer(null);
      mockedAuth.authenticate.mockImplementation(async (req: any, _res: any, next: any) => {
        req.user = {
          id: 'auth-user-1',
          email: 'user1@example.com',
          username: 'user1',
          role: 'USER',
        };
        next();
      });
    }
  });

  describe('open games', () => {
    const server = {
      terminateUserSessions: jest.fn(() => 1),
      refreshSeatsAfterLeave: jest.fn(async (): Promise<void> => undefined),
      broadcastLobbyEvent: jest.fn(),
      notifyLobbyPlayers: jest.fn(),
    };
    const me = 'auth-user-1';
    const seats = (...ids: string[]) =>
      Object.fromEntries([0, 1, 2, 3].map((i) => [`player${i + 1}Id`, ids[i] ?? null]));
    const waiting = (id: string, ...ids: string[]) => ({
      id,
      allowSpectators: true,
      maxPlayers: 3,
      gameState: {},
      ...seats(...ids),
    });
    /** Answers the search for waiting games, one list per call, and the one for started games. */
    const openGames = (waitingGames: unknown[][], started: unknown[] = []) =>
      prismaStub.game.findMany.mockImplementation(async ({ where }) => {
        // The account is deleted first, whatever happens to its games.
        expect((mockDb.users[0] as any).deletedAt).toBeInstanceOf(Date);
        return where.status === 'waiting' ? (waitingGames.shift() ?? []) : started;
      });
    const deleteAccount = async () => {
      await request(createTestApp()).delete('/api/users/me').send({}).expect(200);
      await new Promise(setImmediate); // the messages do not hold up the answer
    };

    beforeEach(() => {
      jest.clearAllMocks();
      setWebSocketServer(server as never);
      mockDb.users.push({ id: me, username: 'user1', tokenVersion: 0 } as any);
    });
    afterEach(() => {
      setWebSocketServer(null);
      prismaStub.game.findMany.mockImplementation(async () => []);
    });

    it('gives up the seats in waiting games, like the Leave button', async () => {
      openGames([
        [
          waiting('alone', me),
          waiting('hosted', me, 'bob'),
          { ...waiting('private', 'bob', me), allowSpectators: false },
        ],
      ]);

      await deleteAccount();

      const updatedAt = expect.any(Date);
      expect(prismaStub.game.update.mock.calls.map(([call]) => call)).toEqual([
        {
          where: { id: 'alone', status: 'waiting', ...seats(me) },
          data: { ...seats(), status: 'abandoned', endedAt: expect.any(Date), updatedAt },
        },
        {
          where: { id: 'hosted', status: 'waiting', ...seats(me, 'bob') },
          data: { ...seats('bob'), updatedAt },
        },
        {
          where: { id: 'private', status: 'waiting', ...seats('bob', me) },
          data: { ...seats('bob'), updatedAt },
        },
      ]);
      expect(server.refreshSeatsAfterLeave.mock.calls).toEqual([
        ['alone', me, true],
        ['hosted', me, false],
        ['private', me, false],
      ]);
      expect(server.broadcastLobbyEvent.mock.calls).toEqual([
        ['lobby:game_cancelled', { gameId: 'alone' }],
        ['lobby:game_joined', { gameId: 'hosted', playerCount: 1 }],
      ]);
      expect(server.notifyLobbyPlayers.mock.calls).toEqual([[['bob', me]]]);
    });

    it('looks again if someone joins a waiting game at that moment', async () => {
      openGames([[waiting('g1', me)], [waiting('g1', me, 'bob')]]);
      prismaStub.game.update.mockRejectedValueOnce(
        Object.assign(new Error('changed'), { code: 'P2025' })
      );

      await deleteAccount();

      expect(prismaStub.game.update).toHaveBeenCalledTimes(2);
      expect(server.refreshSeatsAfterLeave.mock.calls).toEqual([['g1', me, false]]);
    });

    it('closes started games that nobody else plays in', async () => {
      const deletedAt = new Date();
      const started = (id: string, allowSpectators: boolean, player2: unknown = null) => ({
        id,
        allowSpectators,
        player1: { deletedAt },
        player2,
        player3: null,
        player4: null,
      });
      openGames(
        [],
        [
          started('public', true),
          started('private', false, { deletedAt }),
          started('just-ended', true),
          started('with-bob', true, { deletedAt: null }),
        ]
      );
      for (const count of [1, 1, 0]) prismaStub.game.updateMany.mockResolvedValueOnce({ count });
      // The answer does not wait for a computer player that is still thinking.
      server.refreshSeatsAfterLeave.mockReturnValueOnce(new Promise(() => {}));

      await deleteAccount();

      expect(prismaStub.game.updateMany.mock.calls.map(([call]) => call)).toEqual(
        ['public', 'private', 'just-ended'].map((id) => ({
          where: { id, status: { in: ['active', 'paused'] } },
          data: { status: 'abandoned', endedAt: expect.any(Date) },
        }))
      );
      expect(server.refreshSeatsAfterLeave.mock.calls).toEqual([
        ['public', me, true],
        ['private', me, true],
      ]);
      expect(server.broadcastLobbyEvent.mock.calls).toEqual([
        ['lobby:game_cancelled', { gameId: 'public' }],
      ]);
    });

    it('still reports the account as deleted if that fails', async () => {
      prismaStub.game.findMany.mockRejectedValueOnce(new Error('connection lost'));

      await deleteAccount();

      expect((mockDb.users[0] as any).deletedAt).toBeInstanceOf(Date);
      expect(server.broadcastLobbyEvent).not.toHaveBeenCalled();
    });
  });

  it('is idempotent when deleting an already-deleted account', async () => {
    const now = new Date();

    mockDb.users.push({
      id: 'auth-user-1',
      email: 'user1@example.com',
      username: 'user1',
      passwordHash: 'hashed:Secret123',
      role: 'USER',
      rating: 1200,
      gamesPlayed: 0,
      gamesWon: 0,
      emailVerified: true,
      isActive: true,
      createdAt: now,
      updatedAt: now,
      lastLoginAt: null,
      tokenVersion: 0,
      verificationToken: null,
      verificationTokenExpires: null,
      passwordResetToken: null,
      passwordResetExpires: null,
      deletedAt: null,
    });

    const app = createTestApp();

    const first = await request(app).delete('/api/users/me').send({}).expect(200);
    expect(first.body.success).toBe(true);

    const afterFirst = mockDb.users.find((u) => u.id === 'auth-user-1') as any;
    expect(afterFirst).toBeDefined();
    const { deletedAt: deletedAtFirst, tokenVersion: tokenVersionFirst } = afterFirst;

    const second = await request(app).delete('/api/users/me').send({}).expect(200);
    expect(second.body.success).toBe(true);

    const afterSecond = mockDb.users.find((u) => u.id === 'auth-user-1') as any;
    expect(afterSecond).toBeDefined();
    expect(afterSecond.isActive).toBe(false);
    expect(afterSecond.deletedAt).toEqual(deletedAtFirst);
    expect(afterSecond.tokenVersion).toBe(tokenVersionFirst);
  });

  it('blocks login attempts after account deletion', async () => {
    const now = new Date();

    mockDb.users.push({
      id: 'auth-user-1',
      email: 'user1@example.com',
      username: 'user1',
      passwordHash: 'hashed:Secret123',
      role: 'USER',
      rating: 1200,
      gamesPlayed: 0,
      gamesWon: 0,
      emailVerified: true,
      isActive: true,
      createdAt: now,
      updatedAt: now,
      lastLoginAt: null,
      tokenVersion: 0,
      verificationToken: null,
      verificationTokenExpires: null,
      passwordResetToken: null,
      passwordResetExpires: null,
      deletedAt: null,
    });

    const app = createTestApp();

    // First, delete the account via the new endpoint.
    await request(app).delete('/api/users/me').send({}).expect(200);

    const res = await request(app)
      .post('/api/auth/login')
      .send({ email: 'user1@example.com', password: 'Secret123' })
      .expect(401);

    expect(res.body.success).toBe(false);
    // Current implementation returns INVALID_CREDENTIALS for deleted users
    // because the email no longer exists; both this and ACCOUNT_DEACTIVATED
    // represent a blocked login, which satisfies S-05.E.1 for this slice.
    expect(
      res.body.error.code === 'AUTH_ACCOUNT_DEACTIVATED' ||
        res.body.error.code === 'AUTH_INVALID_CREDENTIALS'
    ).toBe(true);

    // No new tokens should be issued.
    expect(mockDb.refreshTokens.length).toBe(0);
  });
});

describe('DELETE /api/users/me anonymised username', () => {
  beforeEach(() => {
    resetPrismaMockDb();
    __testResetLoginLockoutState();
    mockDatabaseClient = prismaStub;
    mockedAuth.authenticate.mockClear();
  });

  function addUser(id: string) {
    const now = new Date();
    mockDb.users.push({
      id,
      email: `${id}@example.com`,
      username: `name-${id}`,
      passwordHash: 'hashed:Secret123',
      role: 'USER',
      rating: 1200,
      gamesPlayed: 0,
      gamesWon: 0,
      emailVerified: true,
      isActive: true,
      createdAt: now,
      updatedAt: now,
      lastLoginAt: null,
      tokenVersion: 0,
      verificationToken: null,
      verificationTokenExpires: null,
      passwordResetToken: null,
      passwordResetExpires: null,
      deletedAt: null,
    });
  }

  async function deleteAs(id: string): Promise<string> {
    mockedAuth.authenticate.mockImplementationOnce((req, _res, next) => {
      req.user = { id, email: `${id}@example.com`, username: `name-${id}`, role: 'USER' };
      next();
    });
    await request(createTestApp()).delete('/api/users/me').send({}).expect(200);
    return mockDb.users.find((u) => u.id === id)!.username;
  }

  // Two cuid-shaped ids created within the same few milliseconds: same first
  // eight characters (the timestamp), different random tail.
  const ID_A = 'cm4x7k2qa0000abcd1234wxyz';
  const ID_B = 'cm4x7k2qa0001efgh5678mnop';

  it('gives different usernames to ids that share their first eight characters', async () => {
    expect(ID_A.slice(0, 8)).toBe(ID_B.slice(0, 8));
    addUser(ID_A);
    addUser(ID_B);

    const nameA = await deleteAs(ID_A);
    const nameB = await deleteAs(ID_B);

    expect(nameA).not.toBe(nameB);
  });

  it('writes DeletedPlayer_ plus the last eight characters of the id', async () => {
    addUser(ID_A);

    const name = await deleteAs(ID_A);

    expect(name).toBe(`DeletedPlayer_${ID_A.slice(-8)}`);
    expect(name).toBe('DeletedPlayer_1234wxyz');
  });

  it('keeps the name recognised by the deleted-user helpers', async () => {
    addUser(ID_A);

    const name = await deleteAs(ID_A);

    expect(name.startsWith(DELETED_USER_PREFIX)).toBe(true);
    expect(isDeletedUserUsername(name)).toBe(true);
    expect(getDisplayUsername(name)).toBe(DELETED_USER_DISPLAY_NAME);
  });

  it('still yields a non-empty suffix for an id shorter than eight characters', async () => {
    // Not a real cuid; pins that the whole id is used rather than an empty suffix.
    addUser('abc');

    const name = await deleteAs('abc');

    expect(name).toBe('DeletedPlayer_abc');
  });

  // NOTE(owner): eight random base-36 characters can still collide by chance
  // across a very large number of deleted accounts, and DELETE /api/users/me has
  // no retry on a unique-constraint error (P2002): it would surface as a 500.
  // Widening the suffix to the full id would remove the risk; it is kept at
  // eight characters so the name shape is unchanged.
});
