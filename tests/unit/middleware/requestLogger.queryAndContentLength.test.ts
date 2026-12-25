import express, { type NextFunction, type Request, type Response } from 'express';
import fs from 'fs';
import os from 'os';
import path from 'path';
import request from 'supertest';
import { logger } from '../../../src/server/utils/logger';
import { apiRequestLogger, requestLogger } from '../../../src/server/middleware/requestLogger';

describe('requestLogger query masking and numeric/malformed Content-Length handling', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('handles numeric Content-Length from express.static without throwing on finish', async () => {
    const infoSpy = jest.spyOn(logger, 'info').mockImplementation(() => logger);
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'rr-reqlog-static-'));
    const uncaught: Error[] = [];
    const onUncaught = (err: Error) => {
      uncaught.push(err);
    };
    process.on('uncaughtException', onUncaught);

    try {
      const payload = 'hello ringrift static file';
      fs.writeFileSync(path.join(tmpDir, 'sample.txt'), payload, 'utf8');
      fs.writeFileSync(path.join(tmpDir, 'empty.txt'), '', 'utf8');

      const app = express();
      app.use(apiRequestLogger);
      app.use(express.static(tmpDir));

      const res = await request(app).get('/sample.txt').expect(200);
      expect(res.text).toBe(payload);

      const emptyRes = await request(app).get('/empty.txt').expect(200);
      expect(emptyRes.text).toBe('');

      // Allow finish handlers to settle.
      await new Promise((resolve) => setImmediate(resolve));
      expect(uncaught).toEqual([]);

      const loggedLengths = infoSpy.mock.calls
        .filter((call) => call[0] === 'Request completed')
        .map((call) => (call[1] as { contentLength?: number }).contentLength);
      expect(loggedLengths).toContain(Buffer.byteLength(payload, 'utf8'));
      expect(loggedLengths).toContain(0);
    } finally {
      process.off('uncaughtException', onUncaught);
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('masks sensitive req.query parameters at log-entry construction time', () => {
    const infoSpy = jest.spyOn(logger, 'info').mockImplementation(() => logger);
    const middleware = requestLogger({ logRequestBody: false, logResponseBody: false });

    const req = {
      method: 'GET',
      path: '/api/auth/verify',
      originalUrl: '/api/auth/verify?token=topsecret123&apiKey=key456&page=2',
      query: { token: 'topsecret123', apiKey: 'key456', page: '2' },
      ip: '127.0.0.1',
      get: jest.fn().mockReturnValue('jest'),
      socket: { remoteAddress: '127.0.0.1' },
    } as unknown as Request;

    const res = {
      on: jest.fn(),
      statusCode: 200,
      get: jest.fn(),
    } as unknown as Response;

    const next: NextFunction = jest.fn();
    middleware(req, res, next);

    expect(next).toHaveBeenCalledTimes(1);
    expect(infoSpy).toHaveBeenCalled();
    const requestEntry = infoSpy.mock.calls[0][1] as { query?: Record<string, unknown> };
    expect(requestEntry.query).toBeDefined();
    expect(JSON.stringify(requestEntry.query)).not.toContain('topsecret123');
    expect(JSON.stringify(requestEntry.query)).not.toContain('key456');
    expect(requestEntry.query?.page).toBe('2');
  });

  it('rejects negative and malformed response Content-Length values', () => {
    const infoSpy = jest.spyOn(logger, 'info').mockImplementation(() => logger);
    const middleware = requestLogger({ logRequestBody: false, logResponseBody: false });

    for (const badHeader of ['-42', '128bytes', 'NaN', -10]) {
      infoSpy.mockClear();
      let finishCb: (() => void) | undefined;
      const req = {
        method: 'GET',
        path: '/api/ping',
        originalUrl: '/api/ping',
        query: {},
        ip: '127.0.0.1',
        get: jest.fn().mockReturnValue('jest'),
        socket: { remoteAddress: '127.0.0.1' },
      } as unknown as Request;

      const res = {
        on: jest.fn((event: string, cb: () => void) => {
          if (event === 'finish') finishCb = cb;
        }),
        statusCode: 200,
        get: jest.fn().mockReturnValue(badHeader),
      } as unknown as Response;

      middleware(req, res, jest.fn());
      finishCb?.();

      const respCall = infoSpy.mock.calls.find((call) => call[0] === 'Request completed');
      expect(respCall).toBeDefined();
      expect((respCall?.[1] as { contentLength?: unknown }).contentLength).toBeUndefined();
    }
  });
});
