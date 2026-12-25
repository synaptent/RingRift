import express from 'express';
import request from 'supertest';
import type { Request, Response, NextFunction } from 'express';
import { requestLogger } from '../../src/server/middleware/requestLogger';
import { metricsMiddleware } from '../../src/server/middleware/metricsMiddleware';
import {
  offlineModeMiddleware,
  wrapResponseWithDegradationInfo,
  degradationLoggingMiddleware,
} from '../../src/server/middleware/degradationHeaders';
import {
  getServiceStatusManager,
  DegradationLevel,
} from '../../src/server/services/ServiceStatusManager';
import { logger } from '../../src/server/utils/logger';
import { getMetricsService } from '../../src/server/services/MetricsService';

describe('HTTP middleware safety regressions (PR #303)', () => {
  afterEach(() => {
    jest.restoreAllMocks();
    const mgr = getServiceStatusManager();
    mgr.updateServiceStatus('database', 'healthy');
    mgr.updateServiceStatus('redis', 'healthy');
    mgr.updateServiceStatus('aiService', 'healthy');
  });

  describe('degradationHeaders', () => {
    it('sets Retry-After header BEFORE sending 503 JSON in offlineModeMiddleware (no ERR_HTTP_HEADERS_SENT)', async () => {
      const mgr = getServiceStatusManager();
      mgr.updateServiceStatus('database', 'unhealthy');
      expect(mgr.getDegradationLevel()).toBe(DegradationLevel.OFFLINE);

      const app = express();
      app.use(offlineModeMiddleware(['/health', '/ready', '/api/health']));
      app.get('/api/games', (_req, res) => res.json({ ok: true }));
      app.use((err: Error, _req: Request, res: Response, _next: NextFunction) => {
        if (!res.headersSent) {
          res.status(500).json({ error: err.message });
        }
      });

      const res = await request(app).get('/api/games');
      expect(res.status).toBe(503);
      expect(res.headers['retry-after']).toBe('60');
    });

    it('matches allowedPaths on segment boundaries rather than blocking /health or allowing /health-bypass', async () => {
      const mgr = getServiceStatusManager();
      mgr.updateServiceStatus('database', 'unhealthy');

      const app = express();
      app.use(offlineModeMiddleware(['/health', '/api/health']));
      app.get('/health', (_req, res) => res.json({ ok: true }));
      app.get('/api/health/detailed', (_req, res) => res.json({ ok: true }));
      app.get('/healthy-bypass', (_req, res) => res.json({ ok: true }));

      expect((await request(app).get('/health')).status).toBe(200);
      expect((await request(app).get('/api/health/detailed')).status).toBe(200);
      expect((await request(app).get('/healthy-bypass')).status).toBe(503);
    });

    it('preserves JSON array responses in wrapResponseWithDegradationInfo instead of turning them into objects', async () => {
      const mgr = getServiceStatusManager();
      mgr.updateServiceStatus('redis', 'unhealthy');

      const app = express();
      app.use(wrapResponseWithDegradationInfo);
      app.get('/items', (_req, res) => res.json([1, 2, 3]));

      const res = await request(app).get('/items');
      expect(res.status).toBe(200);
      expect(Array.isArray(res.body)).toBe(true);
      expect(res.body).toEqual([1, 2, 3]);
    });

    it('guards non-positive logEveryNRequests in degradationLoggingMiddleware', () => {
      const mgr = getServiceStatusManager();
      mgr.updateServiceStatus('redis', 'unhealthy');
      const infoSpy = jest.spyOn(logger, 'info').mockImplementation(() => logger);

      const mw = degradationLoggingMiddleware(0);
      const next = jest.fn();
      mw({} as Request, {} as Response, next);
      expect(next).toHaveBeenCalledTimes(1);
      expect(infoSpy).toHaveBeenCalledTimes(1);
    });
  });

  describe('requestLogger', () => {
    it('redacts invite codes in logged request/response paths and survives circular request bodies', () => {
      const infoSpy = jest.spyOn(logger, 'info').mockImplementation(() => logger);

      const circular: Record<string, unknown> = { ok: true };
      circular.self = circular;

      const finishListeners: Array<() => void> = [];
      const req = {
        method: 'POST',
        path: '/api/games/invite/SECRET42/join',
        query: {},
        body: circular,
        ip: '127.0.0.1',
        headers: {},
        get: jest.fn(() => 'jest'),
      } as unknown as Request;
      const res = {
        statusCode: 200,
        end: jest.fn(),
        get: jest.fn(() => undefined),
        on: jest.fn((ev: string, cb: () => void) => {
          if (ev === 'finish') finishListeners.push(cb);
        }),
      } as unknown as Response;
      const next = jest.fn();

      const mw = requestLogger({ logRequestBody: true });
      expect(() => mw(req, res, next)).not.toThrow();
      expect(next).toHaveBeenCalledTimes(1);
      finishListeners.forEach((cb) => cb());

      const loggedPaths = infoSpy.mock.calls.map((c) => (c[1] as { path?: string })?.path);
      expect(loggedPaths.every((p) => p && !p.includes('SECRET42'))).toBe(true);
    });

    it('does not treat res.end(callback) function argument as a response body string', () => {
      const infoSpy = jest.spyOn(logger, 'info').mockImplementation(() => logger);
      const finishListeners: Array<() => void> = [];
      const req = {
        method: 'GET',
        path: '/api/ping',
        query: {},
        ip: '127.0.0.1',
        headers: {},
        get: jest.fn(() => 'jest'),
      } as unknown as Request;
      const res = {
        statusCode: 204,
        end: jest.fn(function (this: unknown) {
          return this;
        }),
        get: jest.fn(() => undefined),
        on: jest.fn((ev: string, cb: () => void) => {
          if (ev === 'finish') finishListeners.push(cb);
        }),
      } as unknown as Response;

      const mw = requestLogger({ logResponseBody: true });
      mw(req, res, jest.fn());
      (res.end as unknown as (cb: () => void) => void)(() => undefined);
      finishListeners.forEach((cb) => cb());

      const responseCall = infoSpy.mock.calls.find((c) => c[0] === 'Request completed');
      expect((responseCall?.[1] as { body?: unknown })?.body).toBeUndefined();
    });
  });

  describe('metricsMiddleware', () => {
    it('completes response cleanly and records at most once even if recordHttpRequest throws or res.end is called twice', () => {
      const metrics = getMetricsService();
      const recSpy = jest.spyOn(metrics, 'recordHttpRequest').mockImplementation(() => {
        throw new Error('prometheus registry error');
      });

      const originalEnd = jest.fn(function (this: unknown) {
        return this;
      });
      const req = {
        method: 'GET',
        path: '/api/test',
        headers: {},
      } as unknown as Request;
      const res = {
        statusCode: 200,
        on: jest.fn(),
        write: jest.fn(() => true),
        end: originalEnd,
      } as unknown as Response;

      metricsMiddleware(req, res, jest.fn());
      expect(() => res.end('hello', 'not-a-real-encoding' as BufferEncoding)).not.toThrow();
      expect(() => res.end()).not.toThrow();

      expect(originalEnd).toHaveBeenCalledTimes(2);
      expect(recSpy).toHaveBeenCalledTimes(1);
    });
  });
});
