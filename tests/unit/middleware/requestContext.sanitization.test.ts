import http from 'http';
import express from 'express';
import request from 'supertest';
import { requestContext, type RequestWithId } from '../../../src/server/middleware/requestContext';

const UUID_REGEX = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

describe('requestContext X-Request-Id sanitization regression (RR91-1)', () => {
  it('replaces control/non-ASCII X-Request-Id values instead of throwing ERR_INVALID_CHAR in Node ServerResponse.setHeader', () => {
    for (const maliciousId of ['req-1\r\nX-Injected: yes', 'req-1\u0000null', 'req-🚀-unicode']) {
      const req = {
        method: 'GET',
        path: '/api/health',
        header: (name: string) => (name.toLowerCase() === 'x-request-id' ? maliciousId : undefined),
      } as unknown as RequestWithId;

      // Real Node ServerResponse enforces RFC 7230 header-char rules in setHeader().
      const res = new http.ServerResponse(new http.IncomingMessage(null as never));
      (res as unknown as { locals: Record<string, unknown> }).locals = {};
      const next = jest.fn();

      // Fails on unpatched origin/main (d375d1ffe) with TypeError [ERR_INVALID_CHAR].
      expect(() => requestContext(req, res as unknown as express.Response, next)).not.toThrow();
      expect(next).toHaveBeenCalledTimes(1);
      expect(req.requestId).toMatch(UUID_REGEX);
      expect(res.getHeader('X-Request-Id')).toBe(req.requestId);
    }
  });

  it('replaces overlong or whitespace/semicolon X-Request-Id headers while preserving valid correlation IDs', async () => {
    const app = express();
    app.use(requestContext);
    app.get('/ping', (req, res) => {
      res.json({ requestId: req.requestId });
    });

    const overlong = 'a'.repeat(512);
    const overlongRes = await request(app).get('/ping').set('X-Request-Id', overlong).expect(200);
    // Fails on unpatched origin/main (d375d1ffe), which echoes all 512 chars verbatim.
    expect(overlongRes.body.requestId).toMatch(UUID_REGEX);
    expect(overlongRes.headers['x-request-id']).toBe(overlongRes.body.requestId);

    const spacesRes = await request(app)
      .get('/ping')
      .set('X-Request-Id', 'req 123; injected=true')
      .expect(200);
    expect(spacesRes.body.requestId).toMatch(UUID_REGEX);
    expect(spacesRes.headers['x-request-id']).toBe(spacesRes.body.requestId);

    const validId = 'trace_01-abc.def:42/span@edge';
    const validRes = await request(app).get('/ping').set('X-Request-Id', validId).expect(200);
    expect(validRes.body.requestId).toBe(validId);
    expect(validRes.headers['x-request-id']).toBe(validId);
  });
});
