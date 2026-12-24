import express from 'express';
import request from 'supertest';

const mockRedisPing = jest.fn();
const mockWarn = jest.fn();
const mockConfig = {
  isProduction: true,
  healthChecks: { enabled: true },
  aiService: { url: 'http://ai.internal.test:8001' },
  app: { version: '1.0.0-test' },
};

jest.mock('../../../src/server/config', () => ({ config: mockConfig }));
jest.mock('../../../src/server/database/connection', () => ({
  checkDatabaseHealth: async () => true,
  getDatabaseClient: () => ({}),
}));
jest.mock('../../../src/server/cache/redis', () => ({
  getRedisClient: () => ({ ping: mockRedisPing }),
}));
jest.mock('../../../src/server/middleware/rateLimiter', () => ({
  internalHealthRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  alertWebhookRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
}));
jest.mock('../../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    warn: (...args: unknown[]) => mockWarn(...args),
    error: jest.fn(),
    debug: jest.fn(),
  },
  httpLogger: { info: jest.fn(), warn: jest.fn(), error: jest.fn(), debug: jest.fn() },
}));

import internalRoutes from '../../../src/server/routes/internal';

const REDIS_REASON = 'connect ECONNREFUSED redis.internal.test:6379';
const AI_REASON = 'request to http://ai.internal.test:8001/health failed';

describe('GET /health/ready with a failing dependency', () => {
  const originalFetch = global.fetch;
  const app = express().use('/internal', internalRoutes);
  const probe = () => request(app).get('/internal/health/ready');
  const loggedReasons = () =>
    mockWarn.mock.calls
      .filter(([message]) => message === 'Dependency check failed')
      .map(([, meta]) => [meta.service, meta.status, meta.error]);

  beforeEach(() => {
    mockWarn.mockClear();
    mockConfig.isProduction = true;
    mockRedisPing.mockRejectedValue(new Error(REDIS_REASON));
    global.fetch = jest.fn().mockRejectedValue(new Error(AI_REASON));
  });

  afterAll(() => {
    global.fetch = originalFetch;
  });

  it('answers with the status in production and logs each full reason once', async () => {
    const first = await probe().expect(200);
    await probe().expect(200);

    expect(first.body.status).toBe('degraded');
    expect(first.body.checks).toEqual({
      database: { status: 'healthy', latency: expect.any(Number) },
      redis: {
        status: 'degraded',
        latency: expect.any(Number),
        error: 'Redis health check failed',
      },
      aiService: {
        status: 'degraded',
        latency: expect.any(Number),
        error: 'AI service health check failed',
      },
    });
    expect(JSON.stringify(first.body)).not.toContain('internal.test');
    expect(loggedReasons()).toEqual([
      ['redis', 'degraded', REDIS_REASON],
      ['aiService', 'degraded', AI_REASON],
    ]);
  });

  it('logs a new reason, and the same one again after a recovery', async () => {
    mockRedisPing.mockResolvedValue('PONG');
    global.fetch = jest.fn().mockResolvedValue({ ok: true, status: 200 });
    const healthy = await probe().expect(200);
    expect(healthy.body.status).toBe('healthy');
    expect(loggedReasons()).toEqual([]);

    mockRedisPing.mockRejectedValue(new Error(REDIS_REASON));
    await probe().expect(200);
    mockRedisPing.mockRejectedValue(new Error('The client is closed'));
    await probe().expect(200);

    expect(loggedReasons()).toEqual([
      ['redis', 'degraded', REDIS_REASON],
      ['redis', 'degraded', 'The client is closed'],
    ]);
  });

  it('keeps the reason in the answer outside production', async () => {
    mockConfig.isProduction = false;
    const res = await probe().expect(200);
    expect(res.body.checks.redis.error).toBe(REDIS_REASON);
    expect(res.body.checks.aiService.error).toBe(AI_REASON);
    expect(loggedReasons()).toEqual([]);
  });
});
