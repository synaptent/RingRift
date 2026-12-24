import express from 'express';
import request from 'supertest';
import * as fs from 'fs';
import * as path from 'path';
import { useLoopbackApp } from '../helpers/loopbackApp';

// --- Mocks for selfplay routes -------------------------------------------

const mockListDatabases = jest.fn();
const mockListGames = jest.fn();
const mockGetGame = jest.fn();
const mockGetStateAtMove = jest.fn();
const mockGetStats = jest.fn();

const mockDamagedError = jest.requireActual<
  typeof import('../../src/server/services/SelfPlayGameService')
>('../../src/server/services/SelfPlayGameService').SelfPlayRecordDamagedError;

jest.mock('../../src/server/services/SelfPlayGameService', () => ({
  SelfPlayRecordDamagedError: mockDamagedError,
  getSelfPlayGameService: () => ({
    listDatabases: mockListDatabases,
    listGames: mockListGames,
    getGame: mockGetGame,
    getStateAtMove: mockGetStateAtMove,
    getStats: mockGetStats,
  }),
}));

jest.mock('../../src/server/utils/logger', () => ({
  httpLogger: {
    info: jest.fn(),
    error: jest.fn(),
    warn: jest.fn(),
    debug: jest.fn(),
  },
  logger: {
    info: jest.fn(),
    error: jest.fn(),
    warn: jest.fn(),
    debug: jest.fn(),
  },
}));

const mockOrchestratorConfig = {
  adapterEnabled: true,
  rolloutPercentage: 100,
  allowlistUsers: [] as string[],
  denylistUsers: [] as string[],
  circuitBreaker: {
    enabled: true,
    errorThresholdPercent: 5,
    errorWindowSeconds: 300,
  },
  latencyThresholdMs: 500,
};

jest.mock('../../src/server/config', () => ({
  config: {
    isDevelopment: false,
    featureFlags: {
      orchestrator: {
        get adapterEnabled() {
          return mockOrchestratorConfig.adapterEnabled;
        },
        get rolloutPercentage() {
          return mockOrchestratorConfig.rolloutPercentage;
        },
        get allowlistUsers() {
          return mockOrchestratorConfig.allowlistUsers;
        },
        get denylistUsers() {
          return mockOrchestratorConfig.denylistUsers;
        },
        get circuitBreaker() {
          return mockOrchestratorConfig.circuitBreaker;
        },
        get latencyThresholdMs() {
          return mockOrchestratorConfig.latencyThresholdMs;
        },
      },
    },
  },
}));

const mockMetricsService = {
  setOrchestratorCircuitBreakerState: jest.fn(),
  setOrchestratorErrorRate: jest.fn(),
};
const mockGetMetricsService = jest.fn(() => mockMetricsService);

jest.mock('../../src/server/services/MetricsService', () => ({
  getMetricsService: () => mockGetMetricsService(),
}));

import { OrchestratorRolloutService } from '../../src/server/services/OrchestratorRolloutService';

const createTestApp = useLoopbackApp(() => {
  let selfplayRoutes: typeof import('../../src/server/routes/selfplay').default;
  jest.isolateModules(() => {
    selfplayRoutes = jest.requireActual('../../src/server/routes/selfplay')
      .default as typeof import('../../src/server/routes/selfplay').default;
  });

  const app = express();
  app.use(express.json());
  app.use('/api/selfplay', selfplayRoutes);
  return app;
});

describe('Selfplay routes safety regressions', () => {
  const testDbRoot = path.join(process.cwd(), 'data', 'games');
  let tmpDir: string;
  let dbPath: string;
  let txtPath: string;
  let symlinkDbToTxtPath: string;

  beforeAll(() => {
    fs.mkdirSync(testDbRoot, { recursive: true });
    tmpDir = fs.mkdtempSync(path.join(testDbRoot, '__jest_selfplay_safety_'));
    dbPath = path.join(tmpDir, 'valid.db');
    txtPath = path.join(tmpDir, 'not_a_db.txt');
    symlinkDbToTxtPath = path.join(tmpDir, 'symlink_to_txt.db');
    fs.writeFileSync(dbPath, '');
    fs.writeFileSync(txtPath, 'secret');
    fs.symlinkSync(txtPath, symlinkDbToTxtPath);
  });

  afterAll(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  beforeEach(() => {
    jest.clearAllMocks();
    mockListGames.mockReturnValue([]);
    mockGetStats.mockReturnValue({ totalGames: 0 });
  });

  it('rejects a .db symlink whose resolved target is not a .db file', async () => {
    const res = await request(createTestApp())
      .get('/api/selfplay/games')
      .query({ db: symlinkDbToTxtPath })
      .expect(400);

    expect(res.body.success).toBe(false);
    expect(res.body.error).toMatch(/\.db/i);
    expect(mockListGames).not.toHaveBeenCalled();
  });

  it.each([
    { param: 'limit', value: '10abc' },
    { param: 'limit', value: '2.5' },
    { param: 'offset', value: '5xyz' },
    { param: 'numPlayers', value: '2abc' },
    { param: 'numPlayers', value: '3.9' },
  ])('rejects non-strict integer query param $param=$value with 400', async ({ param, value }) => {
    const res = await request(createTestApp())
      .get('/api/selfplay/games')
      .query({ db: dbPath, [param]: value })
      .expect(400);

    expect(res.body.success).toBe(false);
    expect(mockListGames).not.toHaveBeenCalled();
  });

  it('rejects invalid hasWinner values instead of coercing them to false', async () => {
    const res = await request(createTestApp())
      .get('/api/selfplay/games')
      .query({ db: dbPath, hasWinner: 'maybe' })
      .expect(400);

    expect(res.body.success).toBe(false);
    expect(mockListGames).not.toHaveBeenCalled();
  });

  it('rejects invalid boardType values and duplicate query-param arrays with 400', async () => {
    const invalidBoard = await request(createTestApp())
      .get('/api/selfplay/games')
      .query({ db: dbPath, boardType: 'triangle99' })
      .expect(400);
    expect(invalidBoard.body.success).toBe(false);

    const arraySource = await request(createTestApp())
      .get(`/api/selfplay/games?db=${encodeURIComponent(dbPath)}&source=a&source=b`)
      .expect(400);
    expect(arraySource.body.success).toBe(false);
    expect(mockListGames).not.toHaveBeenCalled();
  });

  it('serializes mixed Map and plain-object board fields in /games/:gameId/state without throwing or dropping data', async () => {
    // Case A: stacks is a Map, markers/collapsedSpaces/territories are already plain objects
    mockGetStateAtMove.mockReturnValueOnce({
      board: {
        stacks: new Map([['0,0', { rings: [1] }]]),
        markers: { '1,1': { player: 1 } },
        collapsedSpaces: {},
        territories: {},
      },
      currentPlayer: 1,
    });

    const resA = await request(createTestApp())
      .get('/api/selfplay/games/game-1/state')
      .query({ db: dbPath, move: '1' })
      .expect(200);
    expect(resA.body.state.board.stacks).toEqual({ '0,0': { rings: [1] } });
    expect(resA.body.state.board.markers).toEqual({ '1,1': { player: 1 } });

    // Case B: stacks is a plain object, markers is a Map
    mockGetStateAtMove.mockReturnValueOnce({
      board: {
        stacks: { '0,0': { rings: [1] } },
        markers: new Map([['2,2', { player: 2 }]]),
        collapsedSpaces: new Map([['3,3', 1]]),
        territories: {},
      },
      currentPlayer: 2,
    });

    const resB = await request(createTestApp())
      .get('/api/selfplay/games/game-1/state')
      .query({ db: dbPath, move: '2' })
      .expect(200);
    expect(resB.body.state.board.markers).toEqual({ '2,2': { player: 2 } });
    expect(resB.body.state.board.collapsedSpaces).toEqual({ '3,3': 1 });
  });

  it('returns 422 on SelfPlayRecordDamagedError from /stats', async () => {
    mockGetStats.mockImplementationOnce(() => {
      throw new mockDamagedError('game-1', 'stats');
    });

    const res = await request(createTestApp())
      .get('/api/selfplay/stats')
      .query({ db: dbPath })
      .expect(422);

    expect(res.body).toEqual({
      success: false,
      error: 'This recording is damaged and cannot be opened.',
    });
  });
});

describe('OrchestratorRolloutService safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockOrchestratorConfig.adapterEnabled = true;
    mockOrchestratorConfig.allowlistUsers = [];
    mockOrchestratorConfig.denylistUsers = [];
    mockOrchestratorConfig.circuitBreaker = {
      enabled: true,
      errorThresholdPercent: 5,
      errorWindowSeconds: 300,
    };
    mockGetMetricsService.mockImplementation(() => mockMetricsService);
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('resets stale error rate in getErrorRate() once the error window expires', () => {
    jest.useFakeTimers();
    mockOrchestratorConfig.circuitBreaker.errorWindowSeconds = 1;
    const service = new OrchestratorRolloutService();

    for (let i = 0; i < 10; i++) {
      service.recordError();
    }
    expect(service.getErrorRate()).toBe(100);

    jest.advanceTimersByTime(1500);
    expect(service.getErrorRate()).toBe(0);
  });

  it('does not reset on every call when errorWindowSeconds is non-positive or NaN', () => {
    jest.useFakeTimers();
    mockOrchestratorConfig.circuitBreaker.errorWindowSeconds = 0;
    const serviceZero = new OrchestratorRolloutService();

    for (let i = 0; i < 12; i++) {
      serviceZero.recordError();
    }
    expect(serviceZero.isCircuitBreakerOpen()).toBe(true);

    mockOrchestratorConfig.circuitBreaker.errorWindowSeconds = Number.NaN;
    const serviceNaN = new OrchestratorRolloutService();
    for (let i = 0; i < 12; i++) {
      serviceNaN.recordError();
    }
    expect(serviceNaN.isCircuitBreakerOpen()).toBe(true);
    // Fallback window (60s) should eventually expire even when configured as NaN
    jest.advanceTimersByTime(61_000);
    expect(serviceNaN.isCircuitBreakerOpen()).toBe(false);
  });

  it('falls back to a finite threshold when errorThresholdPercent is NaN', () => {
    mockOrchestratorConfig.circuitBreaker.errorThresholdPercent = Number.NaN;
    const service = new OrchestratorRolloutService();

    for (let i = 0; i < 12; i++) {
      service.recordError();
    }
    expect(service.isCircuitBreakerOpen()).toBe(true);
  });

  it('does not crash recordSuccess/recordError when MetricsService throws', () => {
    mockGetMetricsService.mockImplementation(() => {
      throw new Error('metrics unavailable');
    });
    const service = new OrchestratorRolloutService();

    expect(() => service.recordSuccess()).not.toThrow();
    expect(() => service.recordError()).not.toThrow();
    expect(service.getCircuitBreakerState().requestCount).toBe(2);
    expect(service.getCircuitBreakerState().errorCount).toBe(1);
  });
});
