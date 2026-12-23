import express, { Request, Response } from 'express';
import request from 'supertest';
import { z } from 'zod';
import { validateQuery, getValidatedQuery } from '../../src/server/middleware/validateRequest';
import { HealthCheckService } from '../../src/server/services/HealthCheckService';
import { httpLogger } from '../../src/server/utils/logger';
import internalRouter from '../../src/server/routes/internal';
import { setupRoutes } from '../../src/server/routes/index';
import type { WebSocketServer } from '../../src/server/websocket/server';

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => null),
}));

jest.mock('../../src/server/middleware/rateLimiter', () => {
  const passthrough = (_req: Request, _res: Response, next: express.NextFunction) => next();
  const actual = jest.requireActual('../../src/server/middleware/rateLimiter');
  return {
    ...actual,
    internalHealthRateLimiter: passthrough,
    alertWebhookRateLimiter: passthrough,
    clientErrorsRateLimiter: passthrough,
  };
});

describe('validateRequest, internal routes, and routes/index safety regressions (PR #309)', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  describe('validateRequest.ts', () => {
    it('clears any stale previously validated query when a subsequent validateQuery fails on the same req', () => {
      const req = { query: { page: '2' } } as unknown as Request;
      const res = {} as Response;
      const next = jest.fn();

      validateQuery(z.object({ page: z.coerce.number().int().min(1) }))(req, res, next);
      expect(getValidatedQuery<{ page: number }>(req)).toEqual({ page: 2 });

      // Second validation fails on the same request object
      (req as unknown as { query: Record<string, unknown> }).query = { page: 'bad' };
      validateQuery(z.object({ page: z.coerce.number().int().min(1) }))(req, res, next);

      expect(() => getValidatedQuery(req)).toThrow('Validated query is unavailable');
    });
  });

  describe('routes/internal.ts', () => {
    it('returns HTTP 503 JSON if HealthCheckService.getReadinessStatus rejects', async () => {
      jest
        .spyOn(HealthCheckService, 'getReadinessStatus')
        .mockRejectedValueOnce(new Error('redis ping exploded'));

      const app = express();
      app.use('/internal', internalRouter);

      const res = await request(app).get('/internal/health/ready');
      expect(res.status).toBe(503);
      expect(res.body).toMatchObject({ status: 'unhealthy' });
    });

    it('bounds alert-webhook label keys, strips prototype keys & arrays, and truncates timestamps', async () => {
      const warnSpy = jest.spyOn(httpLogger, 'warn').mockImplementation(() => undefined as never);

      const bigLabels: Record<string, string> = {};
      for (let i = 0; i < 80; i++) {
        bigLabels[`k${i}`] = 'v';
      }
      bigLabels.constructor = 'polluted';

      const app = express();
      app.use(express.json());
      app.use('/internal', internalRouter);

      const res = await request(app)
        .post('/internal/alert-webhook')
        .send({
          receiver: 'local',
          status: 'firing',
          alerts: [
            {
              status: 'firing',
              labels: bigLabels,
              annotations: ['not-an-object-map'],
              startsAt: '2'.repeat(500),
              endsAt: '3'.repeat(500),
            },
          ],
        });

      expect(res.status).toBe(204);
      expect(warnSpy).toHaveBeenCalledTimes(1);
      const meta = warnSpy.mock.calls[0][2] as {
        alerts: Array<{
          labels: Record<string, string>;
          annotations: Record<string, string>;
          startsAt?: string;
          endsAt?: string;
        }>;
      };
      expect(Object.keys(meta.alerts[0].labels).length).toBeLessThanOrEqual(50);
      expect(Object.prototype.hasOwnProperty.call(meta.alerts[0].labels, 'constructor')).toBe(
        false
      );
      expect(meta.alerts[0].annotations).toEqual({});
      expect((meta.alerts[0].startsAt ?? '').length).toBeLessThanOrEqual(100);
      expect((meta.alerts[0].endsAt ?? '').length).toBeLessThanOrEqual(100);
    });
  });

  describe('routes/index.ts', () => {
    it('returns fallback stats when wsServer.getPublicStats throws instead of crashing GET /stats', async () => {
      const ws = {
        getPublicStats: jest.fn(() => {
          throw new Error('ws stats unavailable');
        }),
      } as unknown as WebSocketServer;

      const app = express();
      app.use('/api', setupRoutes(ws));

      const res = await request(app).get('/api/stats');
      expect(res.status).toBe(200);
      expect(res.body).toMatchObject({
        playersOnline: 0,
        activeGames: 0,
        gamesPlayed: null,
      });
    });
  });
});
