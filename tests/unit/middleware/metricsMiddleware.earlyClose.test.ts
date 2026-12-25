import express from 'express';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';

const mockRecord = jest.fn();
jest.mock('../../../src/server/services/MetricsService', () => ({
  getMetricsService: () => ({ recordHttpRequest: mockRecord }),
}));

import { metricsMiddleware } from '../../../src/server/middleware/metricsMiddleware';

/** What was counted: path and status, one entry per call. */
const counted = () => mockRecord.mock.calls.map((call) => [call[1], call[2]]);

describe('metricsMiddleware when the client leaves early', () => {
  let server: http.Server;
  let finished: Promise<void>;

  beforeEach(async () => {
    mockRecord.mockClear();
    const app = express();
    app.use(metricsMiddleware);
    let finish: () => void;
    finished = new Promise((resolve) => (finish = resolve));

    app.get('/stream', async (_req, res) => {
      const endless = new Readable({
        read() {
          setTimeout(() => this.push('x'.repeat(1024)), 1);
        },
      });
      await pipeline(endless, res).catch(() => undefined);
      finish();
    });
    app.get('/late-error', async (_req, res) => {
      await new Promise((resolve) => res.once('close', resolve));
      res.status(500).json({ error: 'failed' });
      finish();
    });
    app.get('/whole', (_req, res) => {
      res.once('close', () => finish());
      res.write('first');
      res.end('second');
    });

    server = app.listen(0, '127.0.0.1');
    await new Promise((resolve) => server.once('listening', resolve));
  });

  afterEach(async () => {
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
  });

  const get = (path: string, onResponse: (res: http.IncomingMessage) => void) => {
    const { port } = server.address() as AddressInfo;
    const req = http.get({ host: '127.0.0.1', port, path, agent: false }, onResponse);
    req.on('error', () => undefined);
    return req;
  };

  it('counts a streamed response that was broken off, once', async () => {
    const req = get('/stream', (res) => res.once('data', () => req.destroy()));
    await finished;

    expect(counted()).toEqual([['/stream', 200]]);
    expect(mockRecord.mock.calls[0][5]).toBeGreaterThanOrEqual(1024);
  });

  it('counts the real status when the handler fails after the client left', async () => {
    const reached = new Promise<void>((resolve) => server.once('request', () => resolve()));
    const req = get('/late-error', () => undefined);
    await reached;
    req.destroy();
    await finished;

    expect(counted()).toEqual([['/late-error', 500]]);
  });

  it('counts a complete response once', async () => {
    get('/whole', (res) => res.resume());
    await finished;

    expect(counted()).toEqual([['/whole', 200]]);
    expect(mockRecord.mock.calls[0][5]).toBe('firstsecond'.length);
  });
});
