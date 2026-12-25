import { Request, Response, NextFunction } from 'express';

jest.mock('../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
    debug: jest.fn(),
  },
}));

jest.mock('../../src/server/utils/auditLogger', () => ({
  auditRateLimitExceeded: jest.fn(),
}));

jest.mock('../../src/server/services/MetricsService', () => ({
  getMetricsService: () => ({
    recordRateLimitHit: jest.fn(),
  }),
}));

import { RateLimiterMemory } from 'rate-limiter-flexible';
import {
  __testClearConfigCache,
  adaptiveRateLimiter,
  consumeRateLimit,
  getRateLimitConfigs,
  initializeMemoryRateLimiters,
  initializeRateLimiters,
  rateLimiter,
  shouldBypassRateLimit,
} from '../../src/server/middleware/rateLimiter';
import { maskSensitiveValue, parseDurationToSeconds } from '../../src/server/config/env';

describe('RateLimiter middleware safety regressions', () => {
  const savedEnv: Record<string, string | undefined> = {};

  beforeEach(() => {
    jest.clearAllMocks();
    for (const key of [
      'RATE_LIMIT_BYPASS_ENABLED',
      'RATE_LIMIT_BYPASS_IPS',
      'RATE_LIMIT_API_POINTS',
      'RATE_LIMIT_API_DURATION',
      'RATE_LIMIT_API_BLOCK_DURATION',
    ]) {
      savedEnv[key] = process.env[key];
      delete process.env[key];
    }
    __testClearConfigCache();
    initializeMemoryRateLimiters();
  });

  afterEach(() => {
    for (const [key, val] of Object.entries(savedEnv)) {
      if (val === undefined) {
        delete process.env[key];
      } else {
        process.env[key] = val;
      }
    }
    __testClearConfigCache();
    initializeMemoryRateLimiters();
  });

  const makeRes = () => {
    const headers: Record<string, string> = {};
    const res = {
      set: jest.fn((k: string, v: string) => {
        headers[k] = v;
        return res;
      }),
      status: jest.fn().mockReturnThis(),
      json: jest.fn().mockReturnThis(),
    } as unknown as Response;
    return { res, headers };
  };

  const makeOfflineRedis = () => ({
    multi: jest.fn(() => ({})), // 9.1.1 calls multi() before eval()
    eval: jest.fn().mockRejectedValue(new Error('The client is offline')),
  });

  const useOfflineRedis = () => {
    process.env.RATE_LIMIT_API_POINTS = '2';
    __testClearConfigCache();
    initializeRateLimiters(
      makeOfflineRedis() as unknown as Parameters<typeof initializeRateLimiters>[0]
    );
  };

  it.each([
    ['rateLimiter', () => rateLimiter],
    ['adaptiveRateLimiter', () => adaptiveRateLimiter()],
  ])('%s keeps limiting from memory while Redis is down', async (_name, getMiddleware) => {
    useOfflineRedis();
    const middleware = getMiddleware();
    const call = async (ip: string) => {
      const { res, headers } = makeRes();
      const next: NextFunction & jest.Mock = jest.fn();
      await middleware({ ip, path: '/api/test', headers: {} } as Request, res, next);
      return { res, headers, next };
    };

    for (let i = 0; i < 2; i++) {
      const allowed = await call('198.51.100.1');
      expect(allowed.next).toHaveBeenCalledWith();
      expect(allowed.res.status).not.toHaveBeenCalled();
    }
    const refused = await call('198.51.100.1');
    expect(refused.next).not.toHaveBeenCalled();
    expect(refused.res.status).toHaveBeenCalledWith(429);
    expect(Number(refused.headers['Retry-After'])).toBeGreaterThan(0);

    const other = await call('198.51.100.2');
    expect(other.next).toHaveBeenCalledWith();
  });

  it('consumeRateLimit keeps limiting from memory while Redis is down', async () => {
    useOfflineRedis();
    expect((await consumeRateLimit('api', 'k')).allowed).toBe(true);
    expect((await consumeRateLimit('api', 'k')).allowed).toBe(true);
    expect((await consumeRateLimit('api', 'k')).allowed).toBe(false);
  });

  it('normalizes IPv6 and IPv4-mapped entries in RATE_LIMIT_BYPASS_IPS', () => {
    process.env.RATE_LIMIT_BYPASS_ENABLED = 'true';
    process.env.RATE_LIMIT_BYPASS_IPS = '::1, ::ffff:10.0.0.5';

    expect(
      shouldBypassRateLimit({ ip: '127.0.0.1', path: '/api/test', headers: {} } as Request, false)
    ).toBe(true);

    expect(
      shouldBypassRateLimit({ ip: '10.0.0.5', path: '/api/test', headers: {} } as Request, false)
    ).toBe(true);
  });

  it('keeps 0 and falls back on negative env overrides in getRateLimitConfigs', () => {
    process.env.RATE_LIMIT_API_POINTS = '0';
    process.env.RATE_LIMIT_API_DURATION = '-60';
    process.env.RATE_LIMIT_API_BLOCK_DURATION = '15abc';

    const configs = getRateLimitConfigs();
    expect(configs.api.points).toBe(0);
    expect(configs.api.duration).toBe(60);
    expect(configs.api.blockDuration).toBe(15);
  });

  it('clamps negative msBeforeNext to at least 1s in consumeRateLimit', async () => {
    const consumeSpy = jest.spyOn(RateLimiterMemory.prototype, 'consume').mockRejectedValueOnce({
      msBeforeNext: -5000,
      remainingPoints: 0,
      consumedPoints: 51,
      isFirstInDuration: false,
    });

    try {
      const result = await consumeRateLimit('api', 'neg-ms-key');
      expect(result.allowed).toBe(false);
      expect(result.retryAfter).toBe(1);
    } finally {
      consumeSpy.mockRestore();
    }
  });
});

describe('Env config safety regressions', () => {
  it('masks password-only Redis URLs and token-only URLs without leaking secrets', () => {
    const maskedRedis = maskSensitiveValue(
      'REDIS_URL',
      'redis://:super-secret-pwd@redis.prod:6379/0'
    );
    expect(maskedRedis).not.toContain('super-secret-pwd');
    expect(maskedRedis).toContain('redis.prod:6379/0');

    const maskedTokenUrl = maskSensitiveValue(
      'DATABASE_URL',
      'postgresql://tok12345@db.internal:5432/app'
    );
    expect(maskedTokenUrl).not.toContain('tok12345');
    expect(maskedTokenUrl).toContain('db.internal:5432/app');
  });

  it('rejects zero and overflow durations in parseDurationToSeconds', () => {
    expect(() => parseDurationToSeconds('0s')).toThrow();
    expect(() => parseDurationToSeconds('0m')).toThrow();
    expect(() => parseDurationToSeconds('999999999999999999999d')).toThrow();
  });
});
