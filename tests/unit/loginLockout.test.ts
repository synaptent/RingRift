/**
 * Login lockout on its own, with Redis (as in production) and in this process.
 * The routes that use it are tested in auth.routes.test.ts.
 */

type Stored = { value: unknown; ttl?: number };
const store = new Map<string, Stored>();
let mockRedisAvailable = true;

const mockCache = {
  exists: jest.fn(async (key: string) => store.has(key)),
  get: jest.fn(async (key: string) => store.get(key)?.value ?? null),
  set: jest.fn(async (key: string, value: unknown, ttl?: number) => {
    store.set(key, { value, ttl });
    return true;
  }),
  del: jest.fn(async (key: string) => store.delete(key)),
};

jest.mock('../../src/server/cache/redis', () => ({
  ...jest.requireActual('../../src/server/cache/redis'),
  getCacheService: () => (mockRedisAvailable ? mockCache : null),
}));

const mockAuditLockout = jest.fn();
jest.mock('../../src/server/utils/auditLogger', () => ({
  ...jest.requireActual('../../src/server/utils/auditLogger'),
  auditLockout: (...args: unknown[]) => mockAuditLockout(...args),
}));

const mockAuthConfig = {
  loginLockoutEnabled: true,
  maxFailedLoginAttempts: 3,
  failedLoginWindowSeconds: 900,
  lockoutDurationSeconds: 600,
};
jest.mock('../../src/server/config', () => {
  const actual = jest.requireActual('../../src/server/config');
  return { ...actual, config: { ...actual.config, auth: mockAuthConfig } };
});

import { CacheKeys } from '../../src/server/cache/redis';
import {
  __testGetLoginStateSizes,
  __testResetLoginLockoutState,
  isEmailLockedOut,
  recordFailedLoginAttempt,
  resetLoginFailures,
} from '../../src/server/services/loginLockout';

const EMAIL = 'player@example.com';
const START = new Date('2027-01-01T12:00:00Z').getTime();

const fail = async (times: number, email = EMAIL, ip?: string): Promise<void> => {
  for (let i = 0; i < times; i++) {
    await recordFailedLoginAttempt(email, ip);
  }
};

describe('login lockout', () => {
  beforeEach(() => {
    jest.useFakeTimers({ now: START });
    store.clear();
    jest.clearAllMocks();
    mockRedisAvailable = true;
    mockAuthConfig.loginLockoutEnabled = true;
    __testResetLoginLockoutState();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  describe.each([
    ['with Redis', true],
    ['in this process', false],
  ])('%s', (_name, useRedis) => {
    beforeEach(() => {
      mockRedisAvailable = useRedis;
    });

    it('locks an address at the configured number of failures, not before', async () => {
      await fail(2);
      expect(await isEmailLockedOut(EMAIL)).toBe(false);
      await fail(1);
      expect(await isEmailLockedOut(EMAIL)).toBe(true);
      expect(await isEmailLockedOut('someone.else@example.com')).toBe(false);
    });

    it('treats spellings of one address as the same address', async () => {
      await fail(2, 'Player@Example.com');
      await fail(1, EMAIL);
      expect(await isEmailLockedOut('PLAYER@example.com')).toBe(true);
    });

    it('starts to count again once the window is over', async () => {
      await fail(2);
      jest.setSystemTime(START + 900_001);
      await fail(2);
      expect(await isEmailLockedOut(EMAIL)).toBe(false);
      await fail(1);
      expect(await isEmailLockedOut(EMAIL)).toBe(true);
    });

    it('still counts a failure at the very end of the window', async () => {
      await fail(2);
      jest.setSystemTime(START + 900_000);
      await fail(1);
      expect(await isEmailLockedOut(EMAIL)).toBe(true);
    });

    it('forgets failures and the lockout after a successful login', async () => {
      await fail(2);
      await resetLoginFailures(EMAIL);
      await fail(2);
      expect(await isEmailLockedOut(EMAIL)).toBe(false);
      await fail(1);
      await resetLoginFailures(EMAIL);
      expect(await isEmailLockedOut(EMAIL)).toBe(false);
    });

    it('writes one audit entry per lockout', async () => {
      await fail(3, EMAIL, '203.0.113.7');
      expect(mockAuditLockout).toHaveBeenCalledTimes(1);
      expect(mockAuditLockout).toHaveBeenCalledWith(
        EMAIL,
        { ip: '203.0.113.7', headers: {} },
        { attempts: 3, lockoutDuration: 600 }
      );
    });

    it('does nothing when the lockout is switched off', async () => {
      await fail(3);
      mockAuthConfig.loginLockoutEnabled = false;
      expect(await isEmailLockedOut(EMAIL)).toBe(false);
      await resetLoginFailures(EMAIL);
      await fail(3, 'other@example.com');
      mockAuthConfig.loginLockoutEnabled = true;
      expect(await isEmailLockedOut(EMAIL)).toBe(true);
      expect(await isEmailLockedOut('other@example.com')).toBe(false);
    });
  });

  it('gives the Redis entries the configured lifetimes', async () => {
    await fail(1);
    expect(store.get(CacheKeys.authLoginFailures(EMAIL))).toEqual({
      value: { count: 1, firstFailureAt: START },
      ttl: 900,
    });
    await fail(2);
    expect(store.get(CacheKeys.authLoginLockout(EMAIL))).toEqual({
      value: { lockedAt: START, attempts: 3 },
      ttl: 600,
    });
    expect(store.has(CacheKeys.authLoginFailures(EMAIL))).toBe(false);
    expect(__testGetLoginStateSizes()).toEqual({ failures: 0, lockouts: 0 });
  });

  it('ends the lockout in this process after its duration', async () => {
    mockRedisAvailable = false;
    await fail(3);
    jest.setSystemTime(START + 599_999);
    expect(await isEmailLockedOut(EMAIL)).toBe(true);
    jest.setSystemTime(START + 600_000);
    expect(await isEmailLockedOut(EMAIL)).toBe(false);
    expect(__testGetLoginStateSizes().lockouts).toBe(0);
  });

  it('keeps at most 10,000 addresses in this process and drops the oldest', async () => {
    mockRedisAvailable = false;
    await fail(2, 'first@example.com');
    for (let i = 1; i < 10_000; i++) {
      await recordFailedLoginAttempt(`n${i}@example.com`);
    }
    expect(__testGetLoginStateSizes().failures).toBe(10_000);
    await recordFailedLoginAttempt('last@example.com');
    expect(__testGetLoginStateSizes().failures).toBe(10_000);
    // The first address was dropped, so its third failure counts as its first.
    await fail(1, 'first@example.com');
    expect(await isEmailLockedOut('first@example.com')).toBe(false);
  });
});
