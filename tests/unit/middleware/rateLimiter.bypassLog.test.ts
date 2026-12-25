import type { Request } from 'express';
import { shouldBypassRateLimit } from '../../../src/server/middleware/rateLimiter';
import { logger } from '../../../src/server/utils/logger';

describe('Rate limit bypass log', () => {
  const saved = { ...process.env };

  afterEach(() => {
    process.env = { ...saved };
    jest.restoreAllMocks();
  });

  it('writes a load test account with a shortened address', () => {
    process.env.RATE_LIMIT_BYPASS_ENABLED = 'true';
    process.env.RATE_LIMIT_BYPASS_USER_PATTERN = '^loadtest\\..+@example\\.com$';
    const info = jest.spyOn(logger, 'info').mockImplementation((() => logger) as never);

    const req = {
      path: '/api/games',
      method: 'GET',
      ip: '127.0.0.1',
      headers: {},
      user: { id: 'u1', email: 'loadtest.one@example.com' },
    } as unknown as Request;
    expect(shouldBypassRateLimit(req)).toBe(true);

    // Run the entry through the format that really writes it.
    const [message, meta] = info.mock.calls[0] as unknown as [string, Record<string, unknown>];
    const format = logger.transports[0].format;
    const written = JSON.stringify(format?.transform({ level: 'info', message, ...meta }));
    expect(written).not.toContain('loadtest.one@example.com');
    expect(written).toContain('loa***@example.com');
    expect(written).toContain('user_pattern');
    expect(written).toContain('u1');
  });
});
