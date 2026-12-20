/**
 * Runs the real `app` exported by src/server/index.ts (DB, Redis, WebSocket and
 * the HTTP listener mocked, as in server.bootstrapFailures.test.ts) and checks
 * that /api/telemetry/* refuses over-limit bodies at the body parser, before the
 * global 10 MB parser reads them.
 */
import http from 'http';
import type { AddressInfo } from 'net';

const mockRecordRulesUxEvent = jest.fn();

const mockConfig = {
  nodeEnv: 'development',
  isProduction: false,
  isDevelopment: true,
  isTest: false,
  app: { version: 'test', topology: 'single' },
  server: { port: 3000, host: '127.0.0.1' },
  metrics: { enabled: false, exposeOnMain: false, port: 9090, apiKey: undefined },
  healthChecks: { enabled: false },
  featureFlags: {
    orchestrator: {
      adapterEnabled: true,
      allowlistUsers: [],
      denylistUsers: [],
      circuitBreaker: { enabled: true, errorThresholdPercent: 5, errorWindowSeconds: 300 },
      latencyThresholdMs: 500,
    },
    analysisMode: { enabled: false },
    sandboxAi: { enabled: false },
    httpMoveHarness: { enabled: false, timeoutMs: 30_000 },
  },
  rules: { mode: 'ts' },
  logging: { level: 'error', file: undefined },
} as any;

jest.mock('../../src/server/config', () => ({
  config: mockConfig,
  enforceAppTopology: jest.fn(),
}));

jest.mock('http', () => {
  const actual = jest.requireActual('http');
  return {
    ...actual,
    createServer: jest.fn(() => ({ listen: jest.fn(), close: jest.fn(), on: jest.fn() })),
  };
});

jest.mock('../../src/server/database/connection', () => ({
  connectDatabase: jest.fn().mockResolvedValue(undefined),
  getDatabaseClient: jest.fn(() => null),
}));

jest.mock('../../src/server/cache/redis', () => ({
  connectRedis: jest.fn().mockResolvedValue(undefined),
}));

jest.mock('../../src/server/middleware/rateLimiter', () => ({
  ...jest.requireActual('../../src/server/middleware/rateLimiter'),
  rateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  telemetryRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
}));

jest.mock('../../src/server/services/MetricsService', () => ({
  getMetricsService: () => ({
    getContentType: jest.fn(() => 'text/plain'),
    getMetrics: jest.fn(async () => ''),
    updateServiceStatus: jest.fn(),
    updateDegradationLevel: jest.fn(),
    setOrchestratorRolloutPercentage: jest.fn(),
    recordRulesUxEvent: mockRecordRulesUxEvent,
    recordDifficultyCalibrationEvent: jest.fn(),
  }),
}));

jest.mock('../../src/server/services/ServiceStatusManager', () => ({
  getServiceStatusManager: () => ({ on: jest.fn() }),
}));

jest.mock('../../src/server/websocket/server', () => ({
  WebSocketServer: jest.fn().mockImplementation(() => ({})),
}));

function postChunked(
  port: number,
  path: string,
  chunks: string[]
): Promise<{ status: number; body: string }> {
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        port,
        host: '127.0.0.1',
        method: 'POST',
        path,
        headers: { 'Content-Type': 'application/json', 'Transfer-Encoding': 'chunked' },
      },
      (res) => {
        let body = '';
        res.on('data', (d) => (body += d));
        res.on('end', () => resolve({ status: res.statusCode ?? 0, body }));
      }
    );
    req.on('error', reject);
    for (const c of chunks) req.write(c);
    req.end();
  });
}

describe('telemetry body limit on the real server app', () => {
  let listener: http.Server;
  let port: number;

  beforeAll(async () => {
    const exitSpy = jest.spyOn(process, 'exit').mockImplementation((() => undefined) as any);
    let app: any;
    jest.isolateModules(() => {
      app = require('../../src/server/index').app;
    });
    await new Promise<void>((r) => setImmediate(r));
    exitSpy.mockRestore();
    listener = (jest.requireActual('http') as typeof http).createServer(app);
    await new Promise<void>((r) => listener.listen(0, '127.0.0.1', r));
    port = (listener.address() as AddressInfo).port;
  });

  afterAll(async () => {
    await new Promise((r) => listener.close(r));
  });

  beforeEach(() => mockRecordRulesUxEvent.mockClear());

  it.each(['/api/telemetry/rules-ux', '/api/telemetry/difficulty-calibration'])(
    'refuses a truncated 20 KB chunked body on %s with 413 before it is parsed',
    async (path) => {
      // Invalid JSON: the global parser would answer 400; only a cap that runs
      // first gives 413.
      const chunks = ['{"type":"rules_help_open","pad":"', ...Array(20).fill('x'.repeat(1024))];
      const res = await postChunked(port, path, chunks);
      expect(res.status).toBe(413);
      const json = JSON.parse(res.body);
      expect(json.success).toBe(false);
      expect(json.error.message).toBe('Request body too large');
      expect(mockRecordRulesUxEvent).not.toHaveBeenCalled();
    }
  );

  it('still accepts a small chunked body with 204', async () => {
    const res = await postChunked(port, '/api/telemetry/rules-ux', [
      '{"type":"rules_help_open","boardType":"square8",',
      '"numPlayers":2,"topic":"active_no_moves"}',
    ]);
    expect(res.status).toBe(204);
    expect(mockRecordRulesUxEvent).toHaveBeenCalledTimes(1);
  });
});
