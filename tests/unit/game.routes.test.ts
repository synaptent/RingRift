import express from 'express';
import request from 'supertest';
import { useLoopbackApp } from '../helpers/loopbackApp';

// Simple error handler
function testErrorHandler(err: any, _req: any, res: any, _next: any) {
  const statusCode = err.statusCode || 500;
  const code = err.code || 'SERVER_ERROR';
  res.status(statusCode).json({
    success: false,
    error: { code, message: err.message || 'Internal server error' },
  });
}

// --- Mock state ---
let mockAuthUser: any = null;
let mockAuthError: any = null;

const mockGameFindUnique = jest.fn();
const mockGameFindMany = jest.fn();
const mockGameCreate = jest.fn();
const mockGameUpdate = jest.fn();
const mockGameCount = jest.fn();
const mockUserFindUnique = jest.fn();
const mockMoveFindMany = jest.fn();
const mockMoveCount = jest.fn();
const mockCreateDecisionPhaseFixtureGame = jest.fn().mockResolvedValue('fixture-game-123');
const mockQueueRows = jest.fn();
const mockQueueMetrics = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => ({
    matchmakingQueue: { findMany: mockQueueRows },
    matchmakingMetrics: { aggregate: mockQueueMetrics },
    game: {
      findUnique: mockGameFindUnique,
      findMany: mockGameFindMany,
      create: mockGameCreate,
      update: mockGameUpdate,
      count: mockGameCount,
    },
    user: { findUnique: mockUserFindUnique },
    move: { findMany: mockMoveFindMany, count: mockMoveCount },
    $transaction: jest.fn(async (fn: any) =>
      fn({
        game: {
          findUnique: mockGameFindUnique,
          create: mockGameCreate,
          update: mockGameUpdate,
        },
        user: { findUnique: mockUserFindUnique, update: jest.fn() },
      })
    ),
  })),
  withQueryTimeoutStrict: jest.fn(async (promise: Promise<any>) => ({
    success: true,
    data: await promise,
  })),
}));

jest.mock('../../src/server/middleware/auth', () => ({
  authenticate: (req: any, _res: any, next: any) => {
    if (mockAuthError) return next(mockAuthError);
    req.user = mockAuthUser;
    next();
  },
  getAuthUserId: (req: any) => req.user?.id,
  AuthenticatedRequest: {},
}));

jest.mock('../../src/server/middleware/rateLimiter', () => ({
  consumeRateLimit: jest.fn().mockResolvedValue(undefined),
  adaptiveRateLimiter: () => (_req: any, _res: any, next: any) => next(),
  sandboxAiRateLimiter: (_req: any, _res: any, next: any) => next(),
  dataExportRateLimiter: (_req: any, _res: any, next: any) => next(),
  userRatingRateLimiter: (_req: any, _res: any, next: any) => next(),
  userSearchRateLimiter: (_req: any, _res: any, next: any) => next(),
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), error: jest.fn(), warn: jest.fn(), debug: jest.fn() },
  httpLogger: { info: jest.fn(), error: jest.fn(), warn: jest.fn() },
  getRequestContext: jest.fn(() => ({})),
  withRequestContext: jest.fn((_req: any, meta: any) => meta),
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

jest.mock('../../src/server/game/testFixtures/decisionPhaseFixtures', () => ({
  createDecisionPhaseFixtureGame: mockCreateDecisionPhaseFixtureGame,
}));

jest.mock('../../src/server/services/RatingService', () => ({
  RatingService: { getRatingHistory: jest.fn().mockResolvedValue({ history: [], total: 0 }) },
  RatingUpdateResult: {},
}));

// Import after mocks
import { consumeRateLimit } from '../../src/server/middleware/rateLimiter';
import gameRoutes, { setWebSocketServer } from '../../src/server/routes/game';
import { authenticate } from '../../src/server/middleware/auth';

const createTestApp = useLoopbackApp(() => {
  setWebSocketServer(null);
  const app = express();
  app.use(express.json());
  app.use('/api/games', authenticate as any, gameRoutes);
  app.use(testErrorHandler);
  return app;
});

const mockGame = {
  id: 'game-abc',
  boardType: 'square8',
  maxPlayers: 2,
  status: 'waiting',
  isRated: true,
  allowSpectators: true,
  inviteCode: 'ABC123',
  timeControl: { initialTime: 600, increment: 5 },
  gameState: '{}',
  player1Id: 'user-123',
  player2Id: null,
  player3Id: null,
  player4Id: null,
  winnerId: null,
  createdAt: new Date('2025-01-01'),
  updatedAt: new Date('2025-01-01'),
  startedAt: null,
  endedAt: null,
};

describe('Game HTTP routes', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockAuthUser = {
      id: 'user-123',
      email: 'test@example.com',
      username: 'testuser',
      role: 'USER',
    };
    mockAuthError = null;
  });

  describe('user history', () => {
    const id = 'c' + 'a'.repeat(24);
    it('accepts a Prisma user ID, counts the AI seats and reports a bot win without inventing a user ID', async () => {
      mockAuthUser = { id };
      mockGameCount.mockResolvedValue(1);
      mockGameFindMany.mockResolvedValue([
        {
          ...mockGame,
          player1Id: id,
          status: 'completed',
          maxPlayers: 3,
          allowSpectators: false,
          _count: { moves: 32 },
          gameState: JSON.stringify({
            aiOpponents: { count: 2 },
            result: { reason: 'ring_elimination', winner: 3 },
          }),
        },
      ]);
      const result = await request(createTestApp())
        .get('/api/games/user/' + id)
        .expect(200);
      expect(result.body.data.games[0]).toMatchObject({
        winnerId: null,
        winnerSeat: 3,
        numPlayers: 3,
        playerCount: 3,
        resultReason: 'ring_elimination',
      });
      expect(result.body.data.games[0]).not.toHaveProperty('gameState');
    });
    it('does not list another user’s private games or include them in the count', async () => {
      mockGameCount.mockResolvedValue(0);
      mockGameFindMany.mockResolvedValue([]);
      await request(createTestApp())
        .get('/api/games/user/22b9e06f-23ed-4856-927b-507f6a51ba45')
        .expect(200);
      for (const query of [mockGameCount, mockGameFindMany])
        expect(query.mock.calls[0][0].where).toMatchObject({ allowSpectators: true });
      await request(createTestApp()).get('/api/games/user/not-an-id').expect(400);
      expect(mockGameCount).toHaveBeenCalledTimes(1);
    });
  });

  describe('lobby visibility', () => {
    const id = '550e8400-e29b-41d4-a716-446655440002';
    const game = {
      ...mockGame,
      id,
      player1Id: 'host',
      inviteCode: 'aBCd-123',
      allowSpectators: false,
    };
    function lobby() {
      const app = createTestApp();
      const ws = {
        broadcastLobbyEvent: jest.fn(),
        refreshSeatsAfterJoin: jest.fn().mockResolvedValue('active'),
        refreshSeatsAfterLeave: jest.fn(),
        notifyLobbyPlayers: jest.fn(),
      };
      setWebSocketServer(ws as unknown as Parameters<typeof setWebSocketServer>[0]);
      return { app, ws };
    }
    afterEach(() => setWebSocketServer(null));

    it('filters public waiting games in the database and keeps board and player filters', async () => {
      mockGameFindMany.mockResolvedValueOnce([]);
      await request(createTestApp())
        .get('/api/games/lobby/available?boardType=hex8&maxPlayers=3')
        .expect(200);
      expect(mockGameFindMany.mock.calls[0][0].where).toMatchObject({
        status: 'waiting',
        boardType: 'hex8',
        maxPlayers: 3,
        allowSpectators: true,
      });
    });

    it.each([true, false])(
      'only announces public games on creation (private %s)',
      async (isPrivate) => {
        const { app, ws } = lobby();
        (consumeRateLimit as jest.Mock).mockResolvedValue({ allowed: true });
        mockGameFindUnique.mockResolvedValueOnce(null);
        mockGameCreate.mockResolvedValueOnce({ ...game, allowSpectators: !isPrivate });
        await request(app)
          .post('/api/games')
          .send({
            boardType: 'square8',
            timeControl: { type: 'rapid', initialTime: 600, increment: 5 },
            isPrivate,
          })
          .expect(201);
        expect(mockGameCreate.mock.calls[0][0].data.allowSpectators).toBe(!isPrivate);
        expect(ws.broadcastLobbyEvent).toHaveBeenCalledTimes(isPrivate ? 0 : 1);
      }
    );

    it.each([id, 'invite/' + game.inviteCode])(
      'checks the same waiting seats at write time for %s',
      async (path) => {
        const { app, ws } = lobby();
        const waiting = { ...game, allowSpectators: true, maxPlayers: 3 };
        mockGameFindUnique.mockResolvedValueOnce(waiting);
        mockGameUpdate.mockResolvedValueOnce({ ...waiting, player2Id: mockAuthUser.id });
        await request(app)
          .post('/api/games/' + path + '/join')
          .expect(200);
        expect(mockGameUpdate.mock.calls[0][0]).toMatchObject({
          where: {
            id,
            status: 'waiting',
            player1Id: 'host',
            player2Id: null,
            player3Id: null,
            player4Id: null,
            allowSpectators: true,
          },
          data: { player2Id: mockAuthUser.id },
        });
        expect(ws.refreshSeatsAfterJoin).toHaveBeenCalledWith(id);
      }
    );
    it.each([id, 'invite/' + game.inviteCode])(
      'treats a concurrent seat change as a conflict for %s',
      async (path) => {
        const { app, ws } = lobby();
        mockGameFindUnique.mockResolvedValueOnce({ ...game, allowSpectators: true });
        mockGameUpdate.mockRejectedValueOnce(
          Object.assign(new Error('changed'), { code: 'P2025' })
        );
        await request(app)
          .post('/api/games/' + path + '/join')
          .expect(409);
        expect(ws.refreshSeatsAfterJoin).not.toHaveBeenCalled();
        expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
      }
    );
    it.each([true, false])(
      'does not give a human a configured AI seat (string snapshot %s)',
      async (serialized) => {
        const { app } = lobby();
        const snapshot = { aiOpponents: { count: 1, difficulty: [7] } };
        mockGameFindUnique.mockResolvedValueOnce({
          ...game,
          maxPlayers: 3,
          player2Id: 'guest',
          gameState: serialized ? JSON.stringify(snapshot) : snapshot,
        });
        await request(app)
          .post('/api/games/invite/' + game.inviteCode + '/join')
          .expect(400);
        expect(mockGameUpdate).not.toHaveBeenCalled();
      }
    );
    it.each([false, true])(
      'returns the actual spectator policy and includes AI seats for invitations (public %s)',
      async (allowSpectators) => {
        const { app } = lobby();
        mockGameFindUnique.mockResolvedValueOnce({
          ...game,
          allowSpectators,
          maxPlayers: 3,
          gameState: JSON.stringify({ aiOpponents: { count: 1 } }),
        });
        const result = await request(app)
          .get('/api/games/invite/' + game.inviteCode)
          .expect(200);
        expect(result.body.data.game).toMatchObject({ id, playerCount: 2, allowSpectators });
        expect(mockGameUpdate).not.toHaveBeenCalled();
      }
    );

    it('refreshes the private waiting list on seated accounts alone', async () => {
      const { app, ws } = lobby();
      ws.refreshSeatsAfterJoin.mockResolvedValueOnce('waiting');
      mockGameFindUnique.mockResolvedValueOnce({ ...game, maxPlayers: 3 });
      mockGameUpdate.mockResolvedValueOnce({ ...game, maxPlayers: 3, player2Id: mockAuthUser.id });
      await request(app)
        .post('/api/games/invite/' + game.inviteCode + '/join')
        .expect(200);
      expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
      expect(ws.notifyLobbyPlayers).toHaveBeenCalledWith(['host', mockAuthUser.id]);
    });
    it('keeps the invited participant retry idempotent', async () => {
      const { app } = lobby();
      mockGameFindUnique.mockResolvedValueOnce({ ...game, player2Id: mockAuthUser.id });
      await request(app)
        .post('/api/games/invite/' + game.inviteCode + '/join')
        .expect(200);
      expect(mockGameUpdate).not.toHaveBeenCalled();
    });

    it('requires the invite for a private seat', async () => {
      const { app, ws } = lobby();
      mockGameFindUnique.mockResolvedValueOnce(game);
      mockGameUpdate.mockResolvedValue({ ...game, player2Id: mockAuthUser.id });
      await request(app)
        .post('/api/games/' + id + '/join')
        .expect(403);
      expect(mockGameUpdate).not.toHaveBeenCalled();
      expect(ws.refreshSeatsAfterJoin).not.toHaveBeenCalled();
    });

    it.each([false, true])(
      'refreshes invited seats but only publishes public changes (public %s)',
      async (allowSpectators) => {
        const { app, ws } = lobby();
        mockGameFindUnique.mockResolvedValueOnce({ ...game, allowSpectators });
        mockGameUpdate.mockResolvedValueOnce({
          ...game,
          allowSpectators,
          player2Id: mockAuthUser.id,
        });
        await request(app)
          .post('/api/games/invite/' + game.inviteCode + '/join')
          .expect(200);
        expect(ws.refreshSeatsAfterJoin).toHaveBeenCalledWith(id);
        expect(ws.broadcastLobbyEvent.mock.calls.map(([name]) => name)).toEqual(
          allowSpectators ? ['lobby:game_joined', 'lobby:game_started'] : []
        );
      }
    );

    it.each([null, 'host'])('keeps waiting departures private with host %s', async (player1Id) => {
      const { app, ws } = lobby();
      mockGameFindUnique.mockResolvedValueOnce({ ...game, player1Id, player2Id: mockAuthUser.id });
      mockGameUpdate.mockResolvedValue({ ...game, player1Id });
      await request(app)
        .post('/api/games/' + id + '/leave')
        .expect(200);
      expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
      expect(ws.notifyLobbyPlayers).toHaveBeenCalledWith(
        player1Id ? [player1Id, mockAuthUser.id] : [mockAuthUser.id]
      );
    });
    it.each(['completed', 'finished', 'cancelled', 'abandoned', 'paused'])(
      'never removes player identities on a %s game',
      async (status) => {
        const { app, ws } = lobby();
        mockGameFindUnique.mockResolvedValueOnce({ ...game, status, player2Id: mockAuthUser.id });
        await request(app)
          .post('/api/games/' + id + '/leave')
          .expect(status === 'paused' ? 409 : 200);
        expect(mockGameUpdate).not.toHaveBeenCalled();
        expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
      }
    );

    it.each([
      ['waiting', 'active', 409],
      ['active', 'waiting', 409],
      ['waiting', 'completed', 409],
      ['typo', 'active', 400],
      [null, 'active', 400],
    ] as const)(
      'refuses to leave with expectation %s when status is %s',
      async (expectedStatus, status, code) => {
        const { app, ws } = lobby();
        const resign = jest.fn().mockResolvedValue({ winner: 2 });
        Object.assign(ws, { handlePlayerResignFromHttp: resign });
        mockGameFindUnique.mockResolvedValueOnce({ ...game, status, player1Id: mockAuthUser.id });
        await request(app)
          .post('/api/games/' + id + '/leave')
          .send({ expectedStatus })
          .expect(code);
        expect(resign).not.toHaveBeenCalled();
        expect(mockGameUpdate).not.toHaveBeenCalled();
        expect(ws.refreshSeatsAfterLeave).not.toHaveBeenCalled();
        expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
      }
    );

    it('does not invent a winner if the authoritative resignation failed', async () => {
      const { app, ws } = lobby();
      Object.assign(ws, {
        handlePlayerResignFromHttp: jest.fn().mockRejectedValue(new Error('failed save')),
      });
      mockGameFindUnique.mockResolvedValueOnce({
        ...game,
        status: 'active',
        player2Id: mockAuthUser.id,
        allowSpectators: true,
      });
      await request(app)
        .post('/api/games/' + id + '/leave')
        .expect(503);
      expect(mockGameUpdate).not.toHaveBeenCalled();
      expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
    });
    it('reports a stale active request when no resignation was accepted', async () => {
      const { app, ws } = lobby();
      Object.assign(ws, { handlePlayerResignFromHttp: jest.fn().mockResolvedValue(false) });
      mockGameFindUnique.mockResolvedValueOnce({
        ...game,
        status: 'active',
        player2Id: mockAuthUser.id,
      });
      await request(app)
        .post('/api/games/' + id + '/leave')
        .expect(409);
      expect(mockGameUpdate).not.toHaveBeenCalled();
    });
    it('passes a waiting host seat to the next human, retaining the same reserved bots', async () => {
      const { app, ws } = lobby();
      const row = {
        ...game,
        maxPlayers: 4,
        allowSpectators: true,
        player1Id: mockAuthUser.id,
        player2Id: 'guest',
        gameState: { aiOpponents: { count: 1, difficulty: [7] } },
      };
      mockGameFindUnique.mockResolvedValueOnce(row);
      mockGameUpdate.mockResolvedValueOnce({ ...row, player1Id: 'guest', player2Id: null });
      await request(app)
        .post('/api/games/' + id + '/leave')
        .expect(200);
      expect(mockGameUpdate).toHaveBeenCalledTimes(1);
      expect(mockGameUpdate).toHaveBeenCalledWith(
        expect.objectContaining({
          where: expect.objectContaining({
            id,
            status: 'waiting',
            player1Id: mockAuthUser.id,
            player2Id: 'guest',
            player3Id: null,
            player4Id: null,
          }),
          data: expect.objectContaining({ player1Id: 'guest', player2Id: null }),
        })
      );
      expect(ws.refreshSeatsAfterLeave).toHaveBeenCalledWith(id, mockAuthUser.id, false);
      expect(ws.broadcastLobbyEvent).toHaveBeenCalledWith('lobby:game_joined', {
        gameId: id,
        playerCount: 2,
      });
    });

    it('refuses a concurrent game start instead of dropping an active player', async () => {
      const { app, ws } = lobby();
      mockGameFindUnique.mockResolvedValueOnce({ ...game, player2Id: mockAuthUser.id });
      mockGameUpdate.mockRejectedValueOnce(Object.assign(new Error('changed'), { code: 'P2025' }));
      await request(app)
        .post('/api/games/' + id + '/leave')
        .expect(409);
      expect(ws.refreshSeatsAfterLeave).not.toHaveBeenCalled();
      expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
    });

    it.each([true, false])(
      'answers that the others play on (watchable: %s)',
      async (allowSpectators) => {
        const { app, ws } = lobby();
        Object.assign(ws, { handlePlayerResignFromHttp: jest.fn().mockResolvedValue(true) });
        mockGameFindUnique
          .mockResolvedValueOnce({
            ...game,
            status: 'active',
            maxPlayers: 3,
            player2Id: mockAuthUser.id,
            allowSpectators,
          })
          .mockResolvedValueOnce({ winnerId: null, status: 'active' });
        const res = await request(app)
          .post('/api/games/' + id + '/leave')
          .expect(200);
        expect(res.body.data).toEqual({ winnerId: null, playsOn: true });
        // The game stays in the list of games to watch.
        expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
      }
    );

    it('keeps a private resignation out of the lobby', async () => {
      const { app, ws } = lobby();
      Object.assign(ws, { handlePlayerResignFromHttp: jest.fn().mockResolvedValue(true) });
      mockGameFindUnique
        .mockResolvedValueOnce({ ...game, status: 'active', player2Id: mockAuthUser.id })
        .mockResolvedValueOnce({ winnerId: 'host' });
      await request(app)
        .post('/api/games/' + id + '/leave')
        .expect(200);
      expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
    });
  });

  describe('GET /api/games (list games)', () => {
    it('returns 401 when not authenticated', async () => {
      mockAuthError = Object.assign(new Error('Auth required'), {
        statusCode: 401,
        code: 'AUTH_REQUIRED',
      });
      const app = createTestApp();
      const res = await request(app).get('/api/games').expect(401);

      expect(res.body.success).toBe(false);
    });
  });

  describe('POST /api/games/fixtures/decision-phase', () => {
    it('persists a distinct registered second player for multiplayer fixtures', async () => {
      mockUserFindUnique.mockResolvedValue({ id: 'user-456' });
      const app = createTestApp();

      const res = await request(app)
        .post('/api/games/fixtures/decision-phase')
        .send({
          scenario: 'line_processing',
          isRated: false,
          secondPlayerUsername: 'opponent',
        })
        .expect(201);

      expect(res.body.data.gameId).toBe('fixture-game-123');
      expect(mockUserFindUnique).toHaveBeenCalledWith({
        where: { username: 'opponent' },
        select: { id: true },
      });
      expect(mockCreateDecisionPhaseFixtureGame).toHaveBeenCalledWith(
        expect.objectContaining({
          creatorUserId: 'user-123',
          secondPlayerUserId: 'user-456',
          scenario: 'line_processing',
          isRated: false,
        })
      );
    });

    it('rejects an unknown second player', async () => {
      mockUserFindUnique.mockResolvedValue(null);
      const app = createTestApp();

      const res = await request(app)
        .post('/api/games/fixtures/decision-phase')
        .send({ scenario: 'line_processing', secondPlayerUsername: 'missing-user' })
        .expect(400);

      expect(res.body.error.code).toBe('VALIDATION_INVALID_REQUEST');
      expect(mockCreateDecisionPhaseFixtureGame).not.toHaveBeenCalled();
    });

    it.each([42, null, true, {}, []])(
      'rejects a non-string second player username (%p)',
      async (secondPlayerUsername) => {
        const app = createTestApp();

        const res = await request(app)
          .post('/api/games/fixtures/decision-phase')
          .send({ scenario: 'line_processing', secondPlayerUsername })
          .expect(400);

        expect(res.body.error.code).toBe('VALIDATION_INVALID_REQUEST');
        expect(mockUserFindUnique).not.toHaveBeenCalled();
        expect(mockCreateDecisionPhaseFixtureGame).not.toHaveBeenCalled();
      }
    );
  });

  describe('GET /api/games/:gameId (game details)', () => {
    it('returns 404 for non-existent game', async () => {
      mockGameFindUnique.mockResolvedValue(null);
      const app = createTestApp();
      const res = await request(app).get('/api/games/game-abc').expect(404);

      expect(res.body.success).toBe(false);
    });

    it('returns 401 when not authenticated', async () => {
      mockAuthError = Object.assign(new Error('Auth required'), {
        statusCode: 401,
        code: 'AUTH_REQUIRED',
      });
      const app = createTestApp();
      await request(app).get('/api/games/game-abc').expect(401);
    });
  });

  describe('POST /api/games (create game)', () => {
    it('returns 401 when not authenticated', async () => {
      mockAuthError = Object.assign(new Error('Auth required'), {
        statusCode: 401,
        code: 'AUTH_REQUIRED',
      });
      const app = createTestApp();
      await request(app)
        .post('/api/games')
        .send({
          boardType: 'square8',
          maxPlayers: 2,
          timeControl: { initialTime: 600, increment: 5 },
        })
        .expect(401);
    });
  });
});

describe('persisted history', () => {
  describe('history access', () => {
    const gameId = '550e8400-e29b-41d4-a716-446655440000';
    const game = {
      ...mockGame,
      id: gameId,
      status: 'active',
      player2Id: 'second-player',
      allowSpectators: false,
    };
    const getHistory = () => request(createTestApp()).get(`/api/games/${gameId}/history`);

    beforeEach(() => {
      mockAuthUser = { id: 'spectator' };
      mockAuthError = null;
      mockMoveFindMany.mockClear();
    });

    it.each([
      { record: null, status: 404, code: 'GAME_NOT_FOUND' },
      { record: game, status: 403, code: 'RESOURCE_ACCESS_DENIED' },
    ])('returns $code without reading any moves', async ({ record, status, code }) => {
      mockGameFindUnique.mockResolvedValue(record);
      mockMoveFindMany.mockResolvedValue([]);

      const { body } = await getHistory().expect(status);

      expect(body.error.code).toBe(code);
      expect(body.data).toBeUndefined();
      expect(mockMoveFindMany).not.toHaveBeenCalled();
    });

    it.each([
      { viewer: 'spectator', allowSpectators: true },
      { viewer: game.player2Id, allowSpectators: false },
    ])('returns ordered history to the $viewer', async ({ viewer, allowSpectators }) => {
      mockAuthUser = { id: viewer };
      mockGameFindUnique.mockResolvedValue({ ...game, allowSpectators });
      mockMoveFindMany.mockResolvedValue(
        [game.player1Id, game.player2Id].map((playerId, index) => ({
          playerId,
          player: { username: playerId },
          moveNumber: index + 1,
          moveType: 'place_ring',
          moveData: { type: 'place_ring', player: index + 1 },
          timestamp: new Date(Date.UTC(2024, 0, 15, 10, 5, 30 + index)),
        }))
      );

      const { body } = await getHistory().expect(200);

      expect(mockMoveFindMany).toHaveBeenCalledWith(
        expect.objectContaining({ where: { gameId }, orderBy: { moveNumber: 'asc' } })
      );
      expect(body.data).toMatchObject({
        gameId,
        totalMoves: 2,
        moves: [
          {
            moveNumber: 1,
            moveType: 'place_ring',
            playerId: game.player1Id,
            timestamp: '2024-01-15T10:05:30.000Z',
          },
          { moveNumber: 2, moveType: 'place_ring', playerId: game.player2Id },
        ],
      });
    });
  });

  describe('imported move names', () => {
    const gameId = '550e8400-e29b-41d4-a716-446655440000';

    function row(moveData: unknown, playerId = 'user-123', username: string | null = 'Azure') {
      return {
        playerId,
        player: username === null ? null : { id: playerId, username },
        moveType: 'move_stack',
        moveData,
      };
    }

    async function history(rows: ReturnType<typeof row>[], maxPlayers = 2) {
      mockAuthUser = { id: 'user-123' };
      mockAuthError = null;
      mockGameFindUnique.mockResolvedValue({
        ...mockGame,
        id: gameId,
        maxPlayers,
        player2Id: 'other',
        status: 'completed',
      });
      mockMoveFindMany.mockResolvedValue(
        rows.map((move, i) => ({
          ...move,
          moveNumber: i + 1,
          timestamp: new Date(i * 1000),
        }))
      );
      const response = await request(createTestApp())
        .get('/api/games/' + gameId + '/history')
        .expect(200);
      return response.body.data.moves;
    }

    it.each([2, 3, 4])('does not credit the uploader for seat %i', async (player) => {
      const action = { type: 'move_stack', player, from: { x: 0, y: 1 }, to: { x: 1, y: 1 } };
      const moves = await history(
        [row({ type: 'place_ring', player: 1 }), row(JSON.stringify(action))],
        player
      );
      expect(moves[0].playerName).toBe('Azure');
      expect(moves[1]).toMatchObject({
        playerName: 'Player ' + player,
        playerId: 'user-123',
        moveData: action,
        moveType: 'move_stack',
      });
    });

    it('labels the swap before switching seats, using the recorded action', async () => {
      const moves = await history([
        row({ type: 'place_ring', player: 1 }),
        row({ type: 'swap_sides', player: 2 }, 'other', 'Indigo'),
        row({ player: 1 }, 'other', 'Indigo'),
        row({ player: 2 }),
        row({ player: 1 }),
      ]);
      expect(moves.map((move: { playerName: string }) => move.playerName)).toEqual([
        'Azure',
        'Indigo',
        'Indigo',
        'Azure',
        'Player 1',
      ]);
    });

    it('ignores a coarse swap category or a swap in a multiplayer import', async () => {
      const moves = await history([
        { ...row({ type: 'move_stack', player: 1 }), moveType: 'swap_sides' },
        row({ player: 1 }),
      ]);
      expect(moves[1].playerName).toBe('Azure');
      const multiplayer = await history(
        [row({ type: 'swap_sides', player: 2 }), row({ player: 1 })],
        3
      );
      expect(multiplayer[1].playerName).toBe('Azure');
    });

    it('preserves names without a trustworthy seat, including an unseated AI account', async () => {
      const moves = await history([
        row({ player: 2 }, 'shared-ai', 'Computer'),
        row({ player: 2 }, 'user-123', null),
        row({ player: 2 }, 'user-123', 'DeletedPlayer_12345678'),
        row({}),
        row({ player: '2' }),
        row({ player: 0 }),
        row({ player: 1.5 }),
        row({ player: 3 }),
      ]);
      expect(moves.map((move: { playerName: string }) => move.playerName)).toEqual([
        'Computer',
        'Deleted Player',
        'Deleted Player',
        'Azure',
        'Azure',
        'Azure',
        'Azure',
        'Azure',
      ]);
    });
  });

  describe('stored action payloads', () => {
    const gameId = '550e8400-e29b-41d4-a716-446655440000';
    const action = {
      type: 'move_stack',
      player: 1,
      from: { x: 2, y: 3 },
      to: { x: 2, y: 5 },
      decisionAutoResolved: { reason: 'timeout', choiceKind: 'movement' },
    };

    function history(moveData: unknown, moveType = 'move_stack') {
      mockAuthUser = { id: 'user-123' };
      mockAuthError = null;
      mockGameFindUnique.mockResolvedValue({ ...mockGame, id: gameId, status: 'active' });
      mockMoveFindMany.mockResolvedValue([
        {
          playerId: 'user-123',
          player: { username: 'sample' },
          moveNumber: 1,
          moveType,
          moveData,
          timestamp: new Date('2025-01-01'),
        },
      ]);
      return request(createTestApp()).get('/api/games/' + gameId + '/history');
    }

    it('returns the same replay coordinates and timeout badge for JSON text and objects', async () => {
      const direct = await history(action).expect(200);
      expect(direct.body.data.moves[0]).toMatchObject({
        moveData: action,
        autoResolved: action.decisionAutoResolved,
      });
      const encoded = await history(JSON.stringify(action)).expect(200);
      expect(encoded.body.data).toEqual(direct.body.data);
    });

    it('projects the choice type of an automatically resolved line reward', async () => {
      const decisionAutoResolved = { reason: 'timeout', choiceKind: 'line', choiceType: 'reward' };
      const result = await history(
        { type: 'choose_line_option', player: 1, decisionAutoResolved },
        'choose_line_option'
      ).expect(200);
      expect(result.body.data.moves[0].autoResolved).toEqual(decisionAutoResolved);
    });

    it.each(['{', '[]', 'null', '42', '"text"'])(
      'withholds invalid stored action %s',
      async (raw) => {
        const result = await history(raw).expect(409);
        expect(result.body.error.code).toBe('HISTORY_CONFLICT');
        expect(result.body.data).toBeUndefined();
      }
    );

    it('keeps the empty payload for legacy rows without move data', async () => {
      const result = await history(null).expect(200);
      expect(result.body.data.moves[0].moveData).toEqual({});
    });
  });

  it('does not publish a mixture of old metadata and a newer action', async () => {
    mockAuthUser = { id: 'user-123' };
    mockAuthError = null;
    const gameId = '550e8400-e29b-41d4-a716-446655440000';
    mockGameFindUnique.mockResolvedValue({
      ...mockGame,
      id: gameId,
      status: 'active',
      maxPlayers: 2,
      gameState: JSON.stringify({ _checkpoint: 1, _stateHash: 'saved', moveHistory: [{}] }),
    });
    mockMoveFindMany.mockResolvedValue([]);
    await request(createTestApp())
      .get('/api/games/' + gameId + '/history')
      .expect(409);
  });
  it.each([
    'winner seat',
    'winner account',
    'outcome',
    'score',
    'absent result winner',
    'wrong timeout winner',
  ])('withholds a completed game with a conflicting %s before its first move', async (field) => {
    mockAuthUser = { id: 'user-123' };
    mockAuthError = null;
    const gameId = '550e8400-e29b-41d4-a716-446655440000';
    const score = {
      ringsEliminated: { 1: 0, 2: 0 },
      territorySpaces: { 1: 0, 2: 0 },
      ringsRemaining: { 1: 18, 2: 18 },
    };
    const winner = field === 'wrong timeout winner' ? 1 : 2;
    mockGameFindUnique.mockResolvedValue({
      ...mockGame,
      id: gameId,
      player2Id: 'other',
      status: 'completed',
      winnerId: field === 'winner account' || winner === 1 ? 'user-123' : 'other',
      outcome: field === 'outcome' ? 'resignation' : 'timeout',
      finalScore: field === 'score' ? { ...score, territorySpaces: { 1: 2, 2: 0 } } : score,
      gameState: JSON.stringify({
        result: {
          reason: 'timeout',
          winner: field === 'absent result winner' ? undefined : winner,
          finalScore: score,
        },
      }),
      finalState: {
        winner: field === 'winner seat' ? 1 : winner,
        currentPlayer: 1,
        currentPhase: 'game_over',
      },
    });
    mockMoveFindMany.mockResolvedValue([]);
    const response = await request(createTestApp())
      .get('/api/games/' + gameId + '/history')
      .expect(409);
    expect(response.body.data).toBeUndefined();
  });
  it.each([
    { winner: 1, status: 409 },
    { winner: 2, status: 409 },
    { winner: 3, status: 200 },
  ])('returns $status for winner $winner after two resignations', async ({ winner, status }) => {
    mockAuthUser = { id: 'user-123' };
    mockAuthError = null;
    const gameId = '550e8400-e29b-41d4-a716-446655440000';
    const seats = ['user-123', 'second', 'third'];
    const timestamp = new Date('2025-01-01');
    const rows = [1, 2].map((player, i) => ({
      playerId: seats[player - 1],
      moveNumber: i + 1,
      moveType: 'resign',
      timestamp,
      moveData: { type: 'resign', player, moveNumber: i + 1, timestamp: timestamp.toISOString() },
    }));
    // All winner fields agree, but R185 makes both leavers ineligible.
    const result = { reason: 'resignation', winner };
    mockGameFindUnique.mockResolvedValue({
      ...mockGame,
      id: gameId,
      maxPlayers: 3,
      player2Id: seats[1],
      player3Id: seats[2],
      status: 'completed',
      outcome: result.reason,
      winnerId: seats[winner - 1],
      finalState: { winner },
      gameState: {
        rulesOptions: { departureProtocol: 'play-on-v1' },
        _checkpoint: rows.length,
        _stateHash: 'saved',
        moveHistory: rows.map((row) => row.moveData),
        result,
      },
    });
    mockMoveFindMany.mockResolvedValue(rows);
    const { body } = await request(createTestApp())
      .get('/api/games/' + gameId + '/history')
      .expect(status);
    if (status === 200) {
      expect(body.data.result).toEqual(result);
      expect(body.data.moves.map((move: { moveData: unknown }) => move.moveData)).toEqual(
        rows.map((row) => row.moveData)
      );
    } else {
      expect(body.error.code).toBe('HISTORY_CONFLICT');
      expect(body.data).toBeUndefined();
    }
  });

  it.each([
    { source: 'hosted', first: 'resign', nextSeat: 1, status: 409 },
    { source: 'hosted', first: 'timeout', nextSeat: 1, status: 409 },
    { source: 'final snapshot', first: 'resign', nextSeat: 1, status: 409 },
    { source: 'hosted', first: 'resign', nextSeat: 2, status: 200 },
    { source: 'legacy', first: 'resign', nextSeat: 1, status: 200 },
    { source: 'import', first: 'resign', nextSeat: 1, status: 200 },
    { source: 'two-player', first: 'resign', nextSeat: 1, status: 200 },
  ])(
    '$source history returns $status after seat 1 ($first) and seat $nextSeat (resign)',
    async ({ source, first, nextSeat, status }) => {
      mockAuthUser = { id: 'user-123' };
      mockAuthError = null;
      const gameId = '550e8400-e29b-41d4-a716-446655440000';
      const seats = ['user-123', 'second', 'third', 'fourth'];
      const maxPlayers = source === 'two-player' ? 2 : 4;
      const rows = [1, nextSeat].map((player, i) => {
        const type = i === 0 ? first : 'resign';
        const moveNumber = i + 1;
        const timestamp = new Date(i * 1000);
        return {
          playerId: seats[player - 1],
          moveNumber,
          moveType: type,
          timestamp,
          moveData: { type, player, moveNumber, timestamp: timestamp.toISOString() },
        };
      });
      const moveHistory = rows.map((row) => row.moveData);
      const rulesOptions = { departureProtocol: 'play-on-v1' };
      // Keep the rows and mirror consistent, with no result to trigger a winner check.
      mockGameFindUnique.mockResolvedValue({
        ...mockGame,
        id: gameId,
        maxPlayers,
        player2Id: seats[1],
        player3Id: maxPlayers === 4 ? seats[2] : null,
        player4Id: maxPlayers === 4 ? seats[3] : null,
        status: 'active',
        gameState: {
          ...(source !== 'import' && { _checkpoint: rows.length, _stateHash: 'saved' }),
          ...(source !== 'legacy' && source !== 'final snapshot' && { rulesOptions }),
          moveHistory,
        },
        finalState: source === 'final snapshot' ? { rulesOptions } : null,
      });
      mockMoveFindMany.mockResolvedValue(rows);
      const { body } = await request(createTestApp())
        .get('/api/games/' + gameId + '/history')
        .expect(status);
      if (status === 409) {
        expect(body.error.code).toBe('HISTORY_CONFLICT');
        expect(body.data).toBeUndefined();
      } else {
        expect(body.data.moves.map((move: { moveData: unknown }) => move.moveData)).toEqual(
          moveHistory
        );
      }
    }
  );

  it('serves only public score counters on completed history', async () => {
    mockAuthUser = { id: 'user-123' };
    mockAuthError = null;
    const gameId = '550e8400-e29b-41d4-a716-446655440000';
    const score = {
      ringsEliminated: { 1: 3, 2: 2 },
      territorySpaces: { 1: 6, 2: 12 },
      ringsRemaining: { 1: 15, 2: 16 },
    };
    mockGameFindUnique.mockResolvedValue({
      ...mockGame,
      id: gameId,
      maxPlayers: 2,
      status: 'completed',
      finalScore: { ...score, debug: 'private' },
      gameState: JSON.stringify({
        result: { reason: 'timeout', winner: 2, finalScore: score, private: 'omit' },
      }),
    });
    mockMoveFindMany.mockResolvedValue([]);
    const { body } = await request(createTestApp())
      .get('/api/games/' + gameId + '/history')
      .expect(200);
    expect(body.data.result).toEqual({ reason: 'timeout', winner: 2, finalScore: score });
    expect(mockGameFindUnique.mock.calls[0][0].select).toMatchObject({
      finalScore: true,
      winnerId: true,
    });
  });
  it.each(['completed', 'active'])(
    'projects metadata from serialized gameState for a %s game',
    async (status) => {
      mockAuthUser = { id: 'user-123' };
      mockAuthError = null;
      const gameId = '550e8400-e29b-41d4-a716-446655440000';
      const rulesOptions = { swapRuleEnabled: true, ringsPerPlayer: 14 };
      const result = { reason: 'resignation', winner: 2 };
      mockGameFindUnique.mockResolvedValue({
        ...mockGame,
        id: gameId,
        status,
        rngSeed: 0,
        gameState: JSON.stringify({ rulesOptions, result, _internalState: { secret: 'excluded' } }),
        finalState: JSON.stringify({ winner: 2 }),
      });
      mockMoveFindMany.mockResolvedValue([]);
      const { body } = await request(createTestApp())
        .get('/api/games/' + gameId + '/history')
        .expect(200);
      expect(body.data).toEqual({
        gameId,
        moves: [],
        totalMoves: 0,
        rngSeed: 0,
        rulesOptions,
        ...(status === 'completed' ? { result } : {}),
      });
    }
  );
});

it('counts distinct paired games instead of per-seat metrics and open searches', async () => {
  mockAuthUser = { id: 'user-123' };
  mockAuthError = null;
  mockQueueRows
    .mockResolvedValueOnce([{ boardType: 'hex8', joinedAt: new Date() }])
    .mockResolvedValueOnce([{ gameId: 'one' }]);
  mockQueueMetrics.mockResolvedValue({ _avg: { waitTimeMs: 123 }, _count: 2 });
  const { body } = await request(createTestApp()).get('/api/games/matchmaking/stats').expect(200);
  expect(body.data).toMatchObject({
    queueSize: 1,
    byBoardType: { hex8: 1 },
    recentStats: { avgWaitTimeMs: 123, matchCount24h: 1 },
  });
  expect(mockQueueRows).toHaveBeenLastCalledWith(
    expect.objectContaining({
      distinct: ['gameId'],
      where: expect.objectContaining({ status: 'matched', gameId: { not: null } }),
    })
  );
  expect(mockQueueMetrics.mock.calls[0][0].where.matchedAt.gte).toBeInstanceOf(Date);
});
