import express from 'express';
import request from 'supertest';
import {
  isPlaceholderSecret,
  validateAllSecrets,
} from '../../src/server/utils/secretsValidation';

const mockCountHumanVsAiGames = jest.fn();
const mockExportHumanVsAiGamesAsJsonl = jest.fn();
const mockGetHumanVsAiStats = jest.fn();

jest.mock('../../src/server/services/GameRecordRepository', () => ({
  GameRecordRepository: jest.fn().mockImplementation(() => ({
    countHumanVsAiGames: (...args: unknown[]) => mockCountHumanVsAiGames(...args),
    exportHumanVsAiGamesAsJsonl: (...args: unknown[]) => mockExportHumanVsAiGamesAsJsonl(...args),
    getHumanVsAiStats: (...args: unknown[]) => mockGetHumanVsAiStats(...args),
  })),
}));

jest.mock('../../src/server/middleware/auth', () => ({
  authenticate: (_req: express.Request, _res: express.Response, next: express.NextFunction) =>
    next(),
  authorize: () => (_req: express.Request, _res: express.Response, next: express.NextFunction) =>
    next(),
}));

import trainingExportRouter from '../../src/server/routes/training-export';

describe('secretsValidation safety regressions', () => {
  // These settings start today, so they may only warn. Refusing would stop a live server.
  const secret = 'xK9mP2vL8nQ4wR6tY0uI3oA5sD7fG1hJ9kL2';
  const baseEnv = {
    JWT_SECRET: secret,
    JWT_REFRESH_SECRET: `${secret}r`,
    DATABASE_URL: 'postgresql://user:pass@localhost:5432/db',
    REDIS_URL: 'redis://localhost:6379',
    AI_SERVICE_URL: 'http://localhost:8001',
  };

  it('accepts ordinary production settings without a warning', () => {
    const result = validateAllSecrets(baseEnv, true);
    expect(result.valid).toBe(true);
    expect(result.warnings).toEqual([]);
  });

  it.each([
    ['DATABASE_URL', 'postgresql://'],
    ['DATABASE_URL', 'postgres://bad host/db'],
    ['REDIS_URL', 'redis://'],
    ['REDIS_URL', 'rediss://bad host'],
    ['AI_SERVICE_URL', 'file:///etc/passwd'],
    ['AI_SERVICE_URL', 'ftp://ai.internal:8001'],
    ['JWT_REFRESH_SECRET', secret],
  ])('warns about %s=%s without refusing to start or printing it', (name, value) => {
    const result = validateAllSecrets({ ...baseEnv, [name]: value }, true);
    expect(result.valid).toBe(true);
    expect(result.warnings.some((w) => w.includes(name))).toBe(true);
    expect(result.warnings.join(' ')).not.toContain(value);
  });

  it('handles non-string runtime values in isPlaceholderSecret without throwing', () => {
    expect(isPlaceholderSecret(12345 as unknown as string)).toBe(false);
  });
});

describe('securityHeaders safety regressions', () => {
  afterEach(() => {
    jest.resetModules();
    jest.unmock('../../src/server/config');
  });

  it('exposes Retry-After in Access-Control-Expose-Headers for 429 rate-limit clients', async () => {
    let corsMiddleware!: express.RequestHandler;
    jest.isolateModules(() => {
      jest.doMock('../../src/server/config', () => ({
        config: {
          logging: { level: 'error' },
          isDevelopment: false,
          isProduction: true,
          server: { allowedOrigins: ['https://ringrift.example'] },
        },
      }));
      ({ corsMiddleware } = require('../../src/server/middleware/securityHeaders'));
    });

    const app = express();
    app.use(corsMiddleware);
    app.get('/ping', (_req, res) => res.json({ ok: true }));

    const res = await request(app).get('/ping').set('Origin', 'https://ringrift.example');
    expect(res.status).toBe(200);
    expect(res.headers['access-control-expose-headers']).toContain('Retry-After');
  });

  it('normalizes trailing slashes in configured allowedOrigins across CORS and originValidation', async () => {
    let corsMiddleware!: express.RequestHandler;
    let originValidationMiddleware!: express.RequestHandler;
    jest.isolateModules(() => {
      jest.doMock('../../src/server/config', () => ({
        config: {
          logging: { level: 'error' },
          isDevelopment: false,
          isProduction: true,
          server: { allowedOrigins: ['https://ringrift.example/'] },
        },
      }));
      ({
        corsMiddleware,
        originValidationMiddleware,
      } = require('../../src/server/middleware/securityHeaders'));
    });

    const app = express();
    app.use(corsMiddleware);
    app.use(originValidationMiddleware);
    app.post('/mutate', (_req, res) => res.json({ ok: true }));

    const res = await request(app).post('/mutate').set('Origin', 'https://ringrift.example');
    expect(res.status).toBe(200);
  });

  it('resets lastIndex on global RegExp allowedOrigins so repeated requests stay allowed', async () => {
    let originValidationMiddleware!: express.RequestHandler;
    jest.isolateModules(() => {
      jest.doMock('../../src/server/config', () => ({
        config: {
          logging: { level: 'error' },
          isDevelopment: false,
          isProduction: true,
          server: { allowedOrigins: [/^https:\/\/[a-z]+\.ringrift\.example$/g] },
        },
      }));
      ({ originValidationMiddleware } = require('../../src/server/middleware/securityHeaders'));
    });

    const app = express();
    app.use(originValidationMiddleware);
    app.post('/mutate', (_req, res) => res.json({ ok: true }));

    const r1 = await request(app).post('/mutate').set('Origin', 'https://app.ringrift.example');
    const r2 = await request(app).post('/mutate').set('Origin', 'https://app.ringrift.example');
    expect(r1.status).toBe(200);
    expect(r2.status).toBe(200);
  });

  it('handles lowercase safe HTTP methods in originValidationMiddleware', () => {
    let originValidationMiddleware!: express.RequestHandler;
    jest.isolateModules(() => {
      jest.doMock('../../src/server/config', () => ({
        config: {
          logging: { level: 'error' },
          isDevelopment: false,
          isProduction: true,
          server: { allowedOrigins: ['https://allowed.example'] },
        },
      }));
      ({ originValidationMiddleware } = require('../../src/server/middleware/securityHeaders'));
    });

    const next = jest.fn();
    const res = { status: jest.fn().mockReturnThis(), json: jest.fn() };
    const req = {
      method: 'get',
      get: jest.fn().mockReturnValue('https://evil.example'),
    };
    originValidationMiddleware(
      req as unknown as express.Request,
      res as unknown as express.Response,
      next
    );
    expect(next).toHaveBeenCalledTimes(1);
    expect(res.status).not.toHaveBeenCalled();
  });
});

describe('routes/training-export safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('returns HTTP 500 JSON without stale X-Total-Count when exporter fails before first row', async () => {
    mockCountHumanVsAiGames.mockResolvedValueOnce(5);
    mockExportHumanVsAiGamesAsJsonl.mockImplementationOnce(async function* () {
      throw new Error('DB cursor failure before first row');
    });

    const app = express();
    app.use('/api/training-export', trainingExportRouter);

    const res = await request(app).get('/api/training-export/human-games');

    expect(res.status).toBe(500);
    expect(res.body).toEqual({ error: 'Review failed' });
    expect(res.headers['x-total-count']).toBeUndefined();
  });

  it('streams valid NDJSON without doubling trailing newlines', async () => {
    mockCountHumanVsAiGames.mockResolvedValueOnce(2);
    mockExportHumanVsAiGamesAsJsonl.mockImplementationOnce(async function* () {
      yield '{"id":"g1"}\n';
      yield '{"id":"g2"}';
    });

    const app = express();
    app.use('/api/training-export', trainingExportRouter);

    const res = await request(app).get('/api/training-export/human-games');

    expect(res.status).toBe(200);
    expect(res.headers['x-total-count']).toBe('2');
    expect(res.text).toBe('{"id":"g1"}\n{"id":"g2"}\n');
  });
});
