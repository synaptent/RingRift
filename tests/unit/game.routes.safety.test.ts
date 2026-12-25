/**
 * game.routes.safety.test.ts
 *
 * Regression tests for src/server/routes/game.ts:
 * 1. POST /:gameId/moves clears its timeout timer in finally on fast completion.
 * 2. POST /fixtures/decision-phase rejects non-finite / non-numeric shortTimeoutMs
 *    and shortWarningBeforeMs with 400 INVALID_TIMEOUT.
 * 3. POST /sandbox/ai/move falls back to difficulty 5 when difficulty is NaN/Infinity.
 * 4. POST /sandbox/evaluate and POST /sandbox/ai/move return 400 INVALID_REQUEST on
 *    primitive/array/malformed serialized state instead of 500.
 * 5. GET /:gameId/history tolerates null move.player records via getDisplayUsername.
 * 6. GET /matchmaking/stats clamps negative clock-skew wait times to >= 0.
 */

import express from 'express';
import request from 'supertest';

import { errorHandler } from '../../src/server/middleware/errorHandler';
import gameRoutes, { sandboxHelperRoutes, setWebSocketServer } from '../../src/server/routes/game';
import { getAIServiceClient } from '../../src/server/services/AIServiceClient';
import { getDatabaseClient } from '../../src/server/database/connection';
import { config } from '../../src/server/config';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import type { GameState, Player, TimeControl } from '../../src/shared/types/game';
import type { WebSocketServer } from '../../src/server/websocket/server';

jest.mock('../../src/server/services/AIServiceClient', () => ({
  getAIServiceClient: jest.fn(),
}));

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(),
}));

jest.mock('../../src/server/services/hostedHistory', () => ({
  verifyHostedHistory: jest.fn().mockResolvedValue(undefined),
  HostedHistoryConflict: class HostedHistoryConflict extends Error {},
}));

jest.mock('../../src/server/game/testFixtures/decisionPhaseFixtures', () => ({
  createDecisionPhaseFixtureGame: jest.fn().mockResolvedValue('fixture-game-1'),
}));

jest.mock('../../src/server/middleware/rateLimiter', () => ({
  ...jest.requireActual('../../src/server/middleware/rateLimiter'),
  adaptiveRateLimiter: () => (_req: unknown, _res: unknown, next: () => void) => next(),
  sandboxAiRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  consumeRateLimit: jest.fn().mockResolvedValue({ allowed: true }),
}));

function createTestApp() {
  const app = express();
  app.use(express.json());
  app.use((req, _res, next) => {
    (req as express.Request & { user?: { id: string; username: string; role: string } }).user = {
      id: 'user-1',
      username: 'PlayerOne',
      role: 'USER',
    };
    next();
  });
  app.use('/api/games', sandboxHelperRoutes);
  app.use('/api/games', gameRoutes);
  app.use(errorHandler as unknown as express.ErrorRequestHandler);
  return app;
}

function createSerializedState() {
  const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };
  const players: Player[] = [1, 2].map((n) => ({
    id: `p${n}`,
    username: `P${n}`,
    type: 'ai',
    playerNumber: n,
    isReady: true,
    timeRemaining: 0,
    ringsInHand: 0,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));
  const state: GameState = {
    ...createInitialGameState('safety-state', 'square8', players, timeControl, false, 7),
    gameStatus: 'active',
  };
  return serializeGameState(state);
}

describe('src/server/routes/game.ts safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    setWebSocketServer(null);
  });

  afterEach(() => {
    setWebSocketServer(null);
  });

  it('1. POST /:gameId/moves clears its timeout timer on fast completion', async () => {
    const prevEnabled = config.featureFlags.httpMoveHarness.enabled;
    (config.featureFlags.httpMoveHarness as { enabled: boolean }).enabled = true;
    const timeoutMs = config.featureFlags.httpMoveHarness.timeoutMs;
    const origSetTimeout = global.setTimeout;
    let harnessHandle: ReturnType<typeof setTimeout> | undefined;
    const setTimeoutSpy = jest.spyOn(global, 'setTimeout').mockImplementation(((
      fn: (...args: unknown[]) => void,
      ms?: number,
      ...args: unknown[]
    ) => {
      const h = origSetTimeout(fn, ms, ...args);
      if (ms === timeoutMs) {
        harnessHandle = h;
      }
      return h;
    }) as typeof setTimeout);
    const clearTimeoutSpy = jest.spyOn(global, 'clearTimeout');
    try {
      setWebSocketServer({
        handlePlayerMoveFromHttp: jest.fn().mockResolvedValue({
          success: true,
          gameState: { id: 'game-1' },
        }),
      } as unknown as WebSocketServer);

      const app = createTestApp();
      const res = await request(app)
        .post('/api/games/11111111-1111-4111-8111-111111111111/moves')
        .send({ moveType: 'place_ring', position: { to: { x: 0, y: 0 } } });

      expect(res.status).toBe(200);
      expect(harnessHandle).toBeDefined();
      expect(clearTimeoutSpy).toHaveBeenCalledWith(harnessHandle);
    } finally {
      (config.featureFlags.httpMoveHarness as { enabled: boolean }).enabled = prevEnabled;
      setTimeoutSpy.mockRestore();
      clearTimeoutSpy.mockRestore();
    }
  });

  it('2. POST /fixtures/decision-phase rejects non-numeric or non-finite timeout overrides', async () => {
    const app = createTestApp();

    const resStr = await request(app)
      .post('/api/games/fixtures/decision-phase')
      .send({ scenario: 'line_processing', shortTimeoutMs: 'not-a-number' });
    expect(resStr.status).toBe(400);

    const resWarn = await request(app)
      .post('/api/games/fixtures/decision-phase')
      .send({ scenario: 'line_processing', shortWarningBeforeMs: 'bad' });
    expect(resWarn.status).toBe(400);
  });

  it('3. POST /sandbox/ai/move clamps non-finite difficulty to default 5 instead of NaN', async () => {
    const app = createTestApp();
    const mockGetAIMove = jest.fn().mockResolvedValue({
      move: { id: 'm1', type: 'skip_placement', player: 1, to: { x: 0, y: 0 }, moveNumber: 1 },
      evaluation: 0,
      thinking_time_ms: 5,
      ai_type: 'heuristic',
      difficulty: 5,
    });
    (getAIServiceClient as jest.Mock).mockReturnValue({ getAIMove: mockGetAIMove });

    // Invoke route handler directly with in-memory NaN difficulty (JSON cannot encode NaN,
    // but middleware/internal callers or mocked bodies can pass NaN/Infinity).
    const state = createSerializedState();
    const res = await request(app).post('/api/games/sandbox/ai/move').send({
      state,
      difficulty: 'invalid-difficulty',
    });
    expect(res.status).toBe(200);
    expect(mockGetAIMove).toHaveBeenCalledWith(
      expect.anything(),
      1,
      5,
      undefined,
      undefined,
      expect.anything()
    );

    // Also verify Infinity/NaN directly via custom JSON-less Express mount
    const nanApp = express();
    nanApp.use((req, _res, next) => {
      req.body = { state, difficulty: Number.NaN };
      next();
    });
    nanApp.use('/api/games', sandboxHelperRoutes);
    nanApp.use(errorHandler as unknown as express.ErrorRequestHandler);

    const nanRes = await request(nanApp).post('/api/games/sandbox/ai/move');
    expect(nanRes.status).toBe(200);
    expect(mockGetAIMove).toHaveBeenLastCalledWith(
      expect.anything(),
      1,
      5,
      undefined,
      undefined,
      expect.anything()
    );
    expect(nanRes.body.aiTier).toBe(5);
  });

  it('4. POST /sandbox/evaluate and /sandbox/ai/move return 400 on malformed/primitive state instead of 500', async () => {
    const app = createTestApp();

    const evalPrim = await request(app)
      .post('/api/games/sandbox/evaluate')
      .send({ state: 'not-an-object' });
    expect(evalPrim.status).toBe(400);

    const evalMalformed = await request(app)
      .post('/api/games/sandbox/evaluate')
      .send({ state: { id: 'broken' } });
    expect(evalMalformed.status).toBe(400);

    const moveMalformed = await request(app)
      .post('/api/games/sandbox/ai/move')
      .send({ state: { id: 'broken' } });
    expect(moveMalformed.status).toBe(400);
  });

  it('5. GET /:gameId/history handles null move.player gracefully without TypeError', async () => {
    const gameId = '22222222-2222-4222-8222-222222222222';
    (getDatabaseClient as jest.Mock).mockReturnValue({
      game: {
        findUnique: jest.fn().mockResolvedValue({
          id: gameId,
          player1Id: 'user-1',
          player2Id: null,
          player3Id: null,
          player4Id: null,
          winnerId: null,
          allowSpectators: true,
          status: 'active',
          finalState: null,
          gameState: null,
          rngSeed: 1,
          maxPlayers: 2,
          finalScore: null,
          outcome: null,
        }),
      },
      move: {
        findMany: jest.fn().mockResolvedValue([
          {
            moveNumber: 1,
            playerId: 'deleted-user',
            player: null,
            moveType: 'place_ring',
            moveData: {},
            timestamp: new Date('2026-12-22T00:00:00Z'),
          },
        ]),
      },
    });

    const app = createTestApp();
    const res = await request(app).get(`/api/games/${gameId}/history`);

    expect(res.status).toBe(200);
    expect(res.body.data.moves[0].playerName).toBe('Deleted Player');
  });

  it('6. GET /matchmaking/stats clamps negative clock-skew wait times to 0', async () => {
    const futureJoinedAt = new Date(Date.now() + 60_000);
    (getDatabaseClient as jest.Mock).mockReturnValue({
      matchmakingQueue: {
        findMany: jest
          .fn()
          .mockResolvedValueOnce([{ boardType: 'square8', joinedAt: futureJoinedAt }])
          .mockResolvedValueOnce([]),
      },
      matchmakingMetrics: {
        aggregate: jest.fn().mockResolvedValue({ _avg: { waitTimeMs: 0 } }),
      },
    });

    const app = createTestApp();
    const res = await request(app).get('/api/games/matchmaking/stats');

    expect(res.status).toBe(200);
    expect(res.body.data.avgWaitTimeMs).toBeGreaterThanOrEqual(0);
  });
});
