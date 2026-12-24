import type { Request } from 'express';
import { logger } from '../../../src/server/utils/logger';
import {
  initializeMemoryRateLimiters,
  shouldBypassRateLimit,
} from '../../../src/server/middleware/rateLimiter';

describe('rateLimiter staging NODE_ENV=production bypass preservation and startup warning', () => {
  const originalEnv = { ...process.env };

  afterEach(() => {
    process.env = { ...originalEnv };
    jest.restoreAllMocks();
  });

  it('preserves staging bypass under NODE_ENV=production while logging security error on memory limiter startup', () => {
    process.env.NODE_ENV = 'production';
    process.env.RATE_LIMIT_BYPASS_ENABLED = 'true';
    process.env.RATE_LIMIT_BYPASS_TOKEN = 'staging-loadtest-bypass-token-123456';

    const errorSpy = jest.spyOn(logger, 'error').mockImplementation(() => logger);
    const infoSpy = jest.spyOn(logger, 'info').mockImplementation(() => logger);
    jest.spyOn(logger, 'warn').mockImplementation(() => logger);

    initializeMemoryRateLimiters();

    expect(infoSpy).toHaveBeenCalled();
    expect(errorSpy).toHaveBeenCalledWith(
      expect.stringContaining('SECURITY: Rate limit bypass is ENABLED'),
      expect.objectContaining({
        event: 'rate_limit_bypass_enabled',
        bypassTokenConfigured: true,
        isProduction: true,
      })
    );

    const req = {
      headers: {
        'x-ratelimit-bypass-token': 'staging-loadtest-bypass-token-123456',
      },
      ip: '127.0.0.1',
      path: '/api/games',
      method: 'GET',
    } as unknown as Request;

    // Staging load tests run with NODE_ENV=production and RATE_LIMIT_BYPASS_ENABLED=true.
    expect(shouldBypassRateLimit(req, false)).toBe(true);
  });

  it('logs a warning (not error) on memory limiter startup when bypass is enabled outside production', () => {
    process.env.NODE_ENV = 'test';
    process.env.RATE_LIMIT_BYPASS_ENABLED = 'true';
    delete process.env.RATE_LIMIT_BYPASS_TOKEN;

    const warnSpy = jest.spyOn(logger, 'warn').mockImplementation(() => logger);
    const errorSpy = jest.spyOn(logger, 'error').mockImplementation(() => logger);
    jest.spyOn(logger, 'info').mockImplementation(() => logger);

    initializeMemoryRateLimiters();

    expect(errorSpy).not.toHaveBeenCalled();
    expect(warnSpy).toHaveBeenCalledWith(
      expect.stringContaining('SECURITY: Rate limit bypass is ENABLED'),
      expect.objectContaining({
        event: 'rate_limit_bypass_enabled',
        bypassTokenConfigured: false,
        isProduction: false,
      })
    );
  });
});
