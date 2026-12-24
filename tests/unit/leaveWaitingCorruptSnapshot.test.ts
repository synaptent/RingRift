import express from 'express';
import request from 'supertest';

const mockGameFindUnique = jest.fn();
const mockGameUpdate = jest.fn();
const mockLoggerWarn = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => ({
    game: { findUnique: mockGameFindUnique, update: mockGameUpdate },
  })),
}));

jest.mock('../../src/server/middleware/auth', () => ({
  authenticate: (req: { user?: { id: string } }, _res: unknown, next: () => void) => {
    req.user = { id: 'user-1' };
    next();
  },
  getAuthUserId: (req: { user?: { id: string } }) => req.user?.id,
  AuthenticatedRequest: {},
}));

jest.mock('../../src/server/middleware/rateLimiter', () => ({
  consumeRateLimit: jest.fn().mockResolvedValue(undefined),
  adaptiveRateLimiter: () => (_req: unknown, _res: unknown, next: () => void) => next(),
  sandboxAiRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  dataExportRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  userRatingRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
  userSearchRateLimiter: (_req: unknown, _res: unknown, next: () => void) => next(),
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), error: jest.fn(), warn: mockLoggerWarn, debug: jest.fn() },
  httpLogger: { info: jest.fn(), error: jest.fn(), warn: jest.fn() },
  getRequestContext: jest.fn(() => ({})),
  withRequestContext: jest.fn((_req: unknown, meta: unknown) => meta),
}));

jest.mock('../../src/server/config', () => ({
  config: {
    isDevelopment: true,
    isProduction: false,
    isTest: true,
    featureFlags: { sandboxAi: true, orchestrator: { adapterEnabled: false } },
    auth: { jwtSecret: 'test-secret-at-least-32-characters-long' },
    ai: { serviceUrl: 'http://localhost:5000' },
  },
}));

jest.mock('../../src/server/services/AIServiceClient', () => ({
  getAIServiceClient: jest.fn(() => null),
}));

import gameRoutes, { setWebSocketServer } from '../../src/server/routes/game';
import { errorHandler } from '../../src/server/middleware/errorHandler';
import { authenticate } from '../../src/server/middleware/auth';
import type { WebSocketServer } from '../../src/server/websocket/server';

function makeApp() {
  const app = express();
  app.use(express.json());
  app.use('/api/games', authenticate as express.RequestHandler, gameRoutes);
  app.use(errorHandler);
  return app;
}

describe('POST /api/games/:gameId/leave with corrupt waiting gameState', () => {
  const GAME_ID = '11111111-1111-4111-8111-111111111111';

  beforeEach(() => {
    jest.clearAllMocks();
    setWebSocketServer(null);
  });

  afterEach(() => {
    setWebSocketServer(null);
  });

  it('allows the last seated player to leave and abandon a waiting game with corrupt JSON gameState', async () => {
    const broadcastLobbyEvent = jest.fn();
    setWebSocketServer({
      broadcastLobbyEvent,
      notifyLobbyPlayers: jest.fn(),
      refreshSeatsAfterLeave: jest.fn().mockResolvedValue(undefined),
    } as unknown as WebSocketServer);

    mockGameFindUnique.mockResolvedValueOnce({
      id: GAME_ID,
      status: 'waiting',
      allowSpectators: true,
      maxPlayers: 2,
      player1Id: 'user-1',
      player2Id: null,
      player3Id: null,
      player4Id: null,
      gameState: '{corrupt-json',
    });
    mockGameUpdate.mockResolvedValueOnce({ id: GAME_ID });

    const res = await request(makeApp())
      .post(`/api/games/${GAME_ID}/leave`)
      .send({ expectedStatus: 'waiting' })
      .expect(200);

    expect(res.body.success).toBe(true);
    expect(mockGameUpdate).toHaveBeenCalledWith(
      expect.objectContaining({
        data: expect.objectContaining({
          player1Id: null,
          status: 'abandoned',
        }),
      })
    );
    expect(broadcastLobbyEvent).toHaveBeenCalledWith('lobby:game_cancelled', { gameId: GAME_ID });
    expect(mockLoggerWarn).toHaveBeenCalledWith(
      'Waiting game snapshot unavailable while leaving',
      expect.objectContaining({ gameId: GAME_ID, userId: 'user-1' })
    );
  });

  it('allows a seated player to leave a multi-player waiting game with non-object gameState and compacts seats', async () => {
    const broadcastLobbyEvent = jest.fn();
    setWebSocketServer({
      broadcastLobbyEvent,
      notifyLobbyPlayers: jest.fn(),
      refreshSeatsAfterLeave: jest.fn().mockResolvedValue(undefined),
    } as unknown as WebSocketServer);

    mockGameFindUnique.mockResolvedValueOnce({
      id: GAME_ID,
      status: 'waiting',
      allowSpectators: true,
      maxPlayers: 2,
      player1Id: 'user-1',
      player2Id: 'user-2',
      player3Id: null,
      player4Id: null,
      gameState: '["invalid-array-snapshot"]',
    });
    mockGameUpdate.mockResolvedValueOnce({ id: GAME_ID });

    const res = await request(makeApp())
      .post(`/api/games/${GAME_ID}/leave`)
      .send({ expectedStatus: 'waiting' })
      .expect(200);

    expect(res.body.success).toBe(true);
    expect(mockGameUpdate).toHaveBeenCalledWith(
      expect.objectContaining({
        data: expect.objectContaining({
          player1Id: 'user-2',
          player2Id: null,
        }),
      })
    );
    expect(broadcastLobbyEvent).toHaveBeenCalledWith('lobby:game_joined', {
      gameId: GAME_ID,
      playerCount: 1,
    });
  });
});
