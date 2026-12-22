import { Request, Response, NextFunction } from 'express';
import jwt from 'jsonwebtoken';

// --- Mocks ---------------------------------------------------------------

const mockCreateClient = jest.fn();
const mockMetrics = {
  recordCacheHit: jest.fn(),
  recordCacheMiss: jest.fn(),
};
const mockUserFindUnique = jest.fn();

jest.mock('redis', () => ({
  createClient: (...args: unknown[]) => mockCreateClient(...args),
}));

jest.mock('../../src/server/services/MetricsService', () => ({
  getMetricsService: () => mockMetrics,
}));

jest.mock('../../src/server/middleware/rateLimiter', () => ({
  initializeRateLimiters: jest.fn(),
}));

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => ({
    user: {
      findUnique: mockUserFindUnique,
    },
  })),
}));

jest.mock('../../src/server/config', () => ({
  config: {
    redis: {
      url: 'redis://localhost:6379',
      password: 'test-password',
    },
    auth: {
      jwtSecret: 'shared-secret-key-at-least-32-characters',
      jwtRefreshSecret: 'shared-secret-key-at-least-32-characters',
      accessTokenExpiresIn: '15m',
      refreshTokenExpiresIn: '7d',
    },
    isDevelopment: false,
    isProduction: false,
    isTest: true,
  },
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    error: jest.fn(),
    warn: jest.fn(),
    debug: jest.fn(),
  },
  getRequestContext: jest.fn(() => ({})),
}));

import {
  CacheService,
  connectRedis,
  disconnectRedis,
  getCacheService,
  getRedisClient,
} from '../../src/server/cache/redis';
import {
  authenticate,
  generateRefreshToken,
  generateToken,
  getAccessTokenSecret,
  verifyRefreshToken,
  verifyToken,
  AuthenticatedRequest,
} from '../../src/server/middleware/auth';

type CacheClientArg = ConstructorParameters<typeof CacheService>[0];

describe('Redis cache & connection lifecycle safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  afterEach(async () => {
    try {
      await disconnectRedis();
    } catch {
      // Ignore test stub cleanup errors
    }
  });

  it('clears cached CacheService on disconnectRedis (even if quit rejects) and binds fresh client on reconnect', async () => {
    const firstClient = {
      on: jest.fn(),
      connect: jest.fn(async () => {}),
      quit: jest.fn(async () => {
        throw new Error('socket already closed');
      }),
      get: jest.fn(async () => JSON.stringify({ v: 1 })),
    };
    const secondClient = {
      on: jest.fn(),
      connect: jest.fn(async () => {}),
      quit: jest.fn(async () => {}),
      get: jest.fn(async () => JSON.stringify({ v: 2 })),
    };

    mockCreateClient.mockReturnValueOnce(firstClient).mockReturnValueOnce(secondClient);

    await connectRedis();
    const svc1 = getCacheService();
    expect(svc1).not.toBeNull();
    if (!svc1) {
      throw new Error('Expected svc1 to be defined');
    }
    expect(await svc1.get('k')).toEqual({ v: 1 });

    await expect(disconnectRedis()).rejects.toThrow('socket already closed');
    expect(getRedisClient()).toBeNull();
    expect(getCacheService()).toBeNull();

    await connectRedis();
    const svc2 = getCacheService();
    expect(svc2).not.toBeNull();
    expect(svc2).not.toBe(svc1);
    if (!svc2) {
      throw new Error('Expected svc2 to be defined');
    }
    expect(await svc2.get('k')).toEqual({ v: 2 });
    expect(secondClient.get).toHaveBeenCalledWith('k');
  });

  it('treats empty string "" in hGet as a cache hit rather than a cache miss', async () => {
    const client = { hGet: jest.fn(async () => '') } as unknown as CacheClientArg;
    const cache = new CacheService(client);

    const val = await cache.hGet('hash:key', 'emptyField');
    expect(val).toBe('');
    expect(mockMetrics.recordCacheHit).toHaveBeenCalledTimes(1);
    expect(mockMetrics.recordCacheMiss).not.toHaveBeenCalled();
  });

  it('recognizes boolean true from redis@5+ sIsMember as a cache hit', async () => {
    const client = { sIsMember: jest.fn(async () => true) } as unknown as CacheClientArg;
    const cache = new CacheService(client);

    const isMember = await cache.sIsMember('set:key', 'alice');
    expect(isMember).toBe(true);
    expect(mockMetrics.recordCacheHit).toHaveBeenCalledTimes(1);
    expect(mockMetrics.recordCacheMiss).not.toHaveBeenCalled();
  });

  it('rejects undefined values and non-positive/non-integer TTLs in set, expire, acquireLock, and extendLock', async () => {
    const client = {
      set: jest.fn(async () => 'OK'),
      setEx: jest.fn(async () => 'OK'),
      expire: jest.fn(async () => 1),
      eval: jest.fn(async () => 1),
    };
    const cache = new CacheService(client as unknown as CacheClientArg);

    expect(await cache.set('k', undefined)).toBe(false);
    expect(await cache.set('k', { ok: true }, 0)).toBe(false);
    expect(await cache.set('k', { ok: true }, -10)).toBe(false);
    expect(await cache.set('k', { ok: true }, 1.5)).toBe(false);
    expect(await cache.set('k', { ok: true }, Number.NaN)).toBe(false);
    expect(await cache.expire('k', 0)).toBe(false);
    expect(await cache.expire('k', -5)).toBe(false);
    expect(await cache.acquireLock('lock:k', 0, 'tok')).toBe(false);
    expect(await cache.acquireLock('lock:k', 2.5, 'tok')).toBe(false);
    expect(await cache.extendLock('lock:k', 'tok', 0)).toBe(false);
    expect(await cache.extendLock('lock:k', 'tok', -1)).toBe(false);

    expect(client.set).not.toHaveBeenCalled();
    expect(client.setEx).not.toHaveBeenCalled();
    expect(client.expire).not.toHaveBeenCalled();
    expect(client.eval).not.toHaveBeenCalled();
  });

  it('short-circuits empty variadic calls in lPush, rPush, sAdd, and sRem without calling Redis', async () => {
    const client = {
      lPush: jest.fn(),
      rPush: jest.fn(),
      sAdd: jest.fn(),
      sRem: jest.fn(),
    };
    const cache = new CacheService(client as unknown as CacheClientArg);

    expect(await cache.lPush('list')).toBe(0);
    expect(await cache.rPush('list')).toBe(0);
    expect(await cache.sAdd('set')).toBe(0);
    expect(await cache.sRem('set')).toBe(0);

    expect(client.lPush).not.toHaveBeenCalled();
    expect(client.rPush).not.toHaveBeenCalled();
    expect(client.sAdd).not.toHaveBeenCalled();
    expect(client.sRem).not.toHaveBeenCalled();
  });
});

describe('Auth middleware safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('rejects refresh tokens submitted to verifyToken even if access and refresh secrets match', () => {
    const refreshToken = generateRefreshToken({
      id: 'user-1',
      email: 'u@example.com',
      tokenVersion: 1,
    });

    expect(() => verifyToken(refreshToken)).toThrow(
      expect.objectContaining({
        statusCode: 401,
      })
    );
  });

  it('rejects non-string userId/email and non-integer/negative tv claims in verifyToken and verifyRefreshToken', () => {
    const secret = getAccessTokenSecret();

    const nonStringUserId = jwt.sign({ userId: { $ne: '' }, email: 'a@b.com' }, secret, {
      expiresIn: '5m',
    });
    const blankEmail = jwt.sign({ userId: 'u1', email: '   ' }, secret, { expiresIn: '5m' });
    const negativeTv = jwt.sign({ userId: 'u1', email: 'a@b.com', tv: -1 }, secret, {
      expiresIn: '5m',
    });
    const floatTv = jwt.sign({ userId: 'u1', email: 'a@b.com', tv: 1.5 }, secret, {
      expiresIn: '5m',
    });
    const badRefreshTv = jwt.sign(
      { userId: 'u1', email: 'a@b.com', type: 'refresh', tv: -2 },
      secret,
      { expiresIn: '5m' }
    );

    expect(() => verifyToken(nonStringUserId)).toThrow(
      expect.objectContaining({ statusCode: 401 })
    );
    expect(() => verifyToken(blankEmail)).toThrow(expect.objectContaining({ statusCode: 401 }));
    expect(() => verifyToken(negativeTv)).toThrow(expect.objectContaining({ statusCode: 401 }));
    expect(() => verifyToken(floatTv)).toThrow(expect.objectContaining({ statusCode: 401 }));
    expect(() => verifyRefreshToken(badRefreshTv)).toThrow(
      expect.objectContaining({ statusCode: 401 })
    );
  });

  it('handles case-insensitive Bearer header and ignores whitespace-only header or query-param array', async () => {
    const accessToken = generateToken({
      id: 'user-1',
      email: 'u@example.com',
      tokenVersion: 0,
    });
    mockUserFindUnique.mockResolvedValue({
      id: 'user-1',
      email: 'u@example.com',
      username: 'alice',
      role: 'user',
      isActive: true,
      tokenVersion: 0,
    });

    // Lowercase "bearer" per RFC 6750 should authenticate
    const reqLower = {
      headers: { authorization: `bearer ${accessToken}` },
      cookies: {},
      query: {},
    } as unknown as AuthenticatedRequest;
    const nextLower: NextFunction & jest.Mock = jest.fn();
    await authenticate(reqLower, {} as Response, nextLower);
    expect(nextLower).toHaveBeenCalledWith();
    expect(reqLower.user?.id).toBe('user-1');

    // Duplicate query param array (?token=a&token=b) should return TOKEN_REQUIRED (401)
    const reqArray = {
      headers: { authorization: 'Bearer    ' },
      cookies: {},
      query: { token: [accessToken, accessToken] },
    } as unknown as Request;
    const nextArray: NextFunction & jest.Mock = jest.fn();
    await authenticate(reqArray as AuthenticatedRequest, {} as Response, nextArray);
    expect(nextArray).toHaveBeenCalledWith(
      expect.objectContaining({
        statusCode: 401,
        message: 'Authentication token required',
      })
    );
  });
});
