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
import { maskSensitiveValue, parseDurationToSeconds, parseEnv } from '../../src/server/config/env';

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

  it('fails open (calls next, not 429) in createRateLimiter when Redis store throws an infrastructure error', async () => {
    // Pass a broken Redis client so RateLimiterRedis.consume() rejects with an Error (not a RateLimiterRejection)
    const brokenRedis = {
      eval: jest.fn().mockRejectedValue(new Error('ECONNREFUSED')),
      sendCommand: jest.fn().mockRejectedValue(new Error('ECONNREFUSED')),
    };
    initializeRateLimiters(brokenRedis as unknown as Parameters<typeof initializeRateLimiters>[0]);

    const { res } = makeRes();
    const next: NextFunction & jest.Mock = jest.fn();
    await rateLimiter({ ip: '198.51.100.1', path: '/api/test', headers: {} } as Request, res, next);

    expect(next).toHaveBeenCalledTimes(1);
    expect(res.status).not.toHaveBeenCalledWith(429);
  });

  it('fails open (calls next, not 429) in adaptiveRateLimiter when Redis store throws an infrastructure error', async () => {
    const brokenRedis = {
      eval: jest.fn().mockRejectedValue(new Error('ClientClosedError')),
      sendCommand: jest.fn().mockRejectedValue(new Error('ClientClosedError')),
    };
    initializeRateLimiters(brokenRedis as unknown as Parameters<typeof initializeRateLimiters>[0]);

    const { res } = makeRes();
    const next: NextFunction & jest.Mock = jest.fn();
    const middleware = adaptiveRateLimiter();
    await middleware({ ip: '198.51.100.2', path: '/api/test', headers: {} } as Request, res, next);

    expect(next).toHaveBeenCalledTimes(1);
    expect(res.status).not.toHaveBeenCalledWith(429);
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

  it('rejects non-positive and malformed env overrides in getRateLimitConfigs', () => {
    process.env.RATE_LIMIT_API_POINTS = '0';
    process.env.RATE_LIMIT_API_DURATION = '-60';
    process.env.RATE_LIMIT_API_BLOCK_DURATION = '15abc';

    const configs = getRateLimitConfigs();
    expect(configs.api.points).toBe(50);
    expect(configs.api.duration).toBe(60);
    expect(configs.api.blockDuration).toBe(300);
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

  it('rejects DATABASE_POOL_MIN greater than DATABASE_POOL_MAX in parseEnv', () => {
    const result = parseEnv({
      NODE_ENV: 'development',
      DATABASE_POOL_MIN: '20',
      DATABASE_POOL_MAX: '5',
    });

    expect(result.success).toBe(false);
    expect(result.errors?.some((e) => e.path === 'DATABASE_POOL_MIN')).toBe(true);
  });

  it('rejects zero and overflow durations in parseDurationToSeconds', () => {
    expect(() => parseDurationToSeconds('0s')).toThrow();
    expect(() => parseDurationToSeconds('0m')).toThrow();
    expect(() => parseDurationToSeconds('999999999999999999999d')).toThrow();
  });
});
