import express, { ErrorRequestHandler, Express, NextFunction, Request, Response } from 'express';
import request from 'supertest';
import { config } from '../../src/server/config';
import { errorHandler } from '../../src/server/middleware/errorHandler';
import { registerCreateGameRoute } from '../../src/server/routes/game/createGameRoute';
import { registerLeaveGameRoute } from '../../src/server/routes/game/leaveGameRoute';
import { registerUserGamesRoute } from '../../src/server/routes/game/userGamesRoute';
import type { GameRouteContext } from '../../src/server/routes/game/routeContext';
import type { WebSocketServer } from '../../src/server/websocket/server';

const mockUserId = '11111111-1111-4111-8111-111111111111';
const mockOtherUserId = '22222222-2222-4222-8222-222222222222';
const mockGameId = '33333333-3333-4333-8333-333333333333';

const mockGameFindUnique = jest.fn();
const mockGameCreate = jest.fn();
const mockGameUpdate = jest.fn();
const mockGameFindMany = jest.fn();
const mockGameCount = jest.fn();

const mockPrismaClient = {
  game: {
    findUnique: mockGameFindUnique,
    create: mockGameCreate,
    update: mockGameUpdate,
    findMany: mockGameFindMany,
    count: mockGameCount,
  },
};

const mockConsumeRateLimit = jest.fn();

jest.mock('../../src/server/config', () => {
  const actual = jest.requireActual('../../src/server/config');
  return { ...actual, config: { ...actual.config } };
});

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => mockPrismaClient,
  withQueryTimeoutStrict: async <T>(p: Promise<T>) => ({ success: true as const, data: await p }),
}));

jest.mock('../../src/server/middleware/rateLimiter', () => {
  const actual = jest.requireActual('../../src/server/middleware/rateLimiter');
  return {
    ...actual,
    consumeRateLimit: (...args: unknown[]) => mockConsumeRateLimit(...args),
  };
});

jest.mock('../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
    debug: jest.fn(),
  },
  httpLogger: {
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
  },
  withRequestContext: jest.fn(),
}));

function buildApp(
  wsServer: Partial<WebSocketServer> | null = null,
  onError?: ErrorRequestHandler
): Express {
  const app = express();
  app.use(express.json());
  app.use((req: Request, _res: Response, next: NextFunction) => {
    (req as Request & { user?: { id: string; email: string; username: string } }).user = {
      id: mockUserId,
      email: 'player@example.com',
      username: 'player1',
    };
    next();
  });

  const router = express.Router();
  const context: GameRouteContext = {
    getWebSocketServer: () => wsServer as WebSocketServer | null,
  };
  registerCreateGameRoute(router, context);
  registerLeaveGameRoute(router, context);
  registerUserGamesRoute(router);
  app.use('/api/games', router);
  if (onError) app.use(onError);

  app.use(
    (
      err: Error & { statusCode?: number; code?: string },
      _req: Request,
      res: Response,
      _next: NextFunction
    ) => {
      res.status(err.statusCode ?? 500).json({
        success: false,
        error: {
          code: err.code ?? 'INTERNAL_ERROR',
          message: err.message,
        },
      });
    }
  );
  return app;
}

const validCreatePayload = {
  boardType: 'square8',
  maxPlayers: 2,
  timeControl: { type: 'rapid', initialTime: 600, increment: 5 },
  isRated: false,
  isPrivate: false,
};

describe('Game lifecycle routes safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockConsumeRateLimit.mockResolvedValue({ allowed: true });
    mockGameFindUnique.mockResolvedValue(null);
  });

  describe('POST /api/games (createGameRoute)', () => {
    it.each([
      { maxPlayers: 2, difficulty: [2], expected: 'active' },
      { maxPlayers: 3, difficulty: [2, 4], expected: 'active' },
      { maxPlayers: 4, difficulty: [2, 4], expected: 'waiting' },
    ])('$maxPlayers seats: $expected', async ({ maxPlayers, difficulty, expected }) => {
      const ws = { notifyLobbyPlayers: jest.fn(), broadcastLobbyEvent: jest.fn() };
      mockGameCreate.mockImplementationOnce(async ({ data }) => ({ ...data, id: mockGameId }));
      const aiOpponents = { count: difficulty.length, difficulty, mode: 'service' };
      const res = await request(buildApp(ws))
        .post('/api/games')
        .send({ ...validCreatePayload, maxPlayers, aiOpponents });

      expect(res.status).toBe(201);
      expect(res.body.data.game).toMatchObject({
        status: expected,
        player1Id: mockUserId,
        gameState: { aiOpponents },
      });
      const saved = mockGameCreate.mock.calls[0][0].data;
      if (expected === 'active') {
        expect(saved.startedAt).toBeInstanceOf(Date);
        expect(res.body.message).toBe('Game created and started with AI opponents');
        expect(ws.notifyLobbyPlayers).toHaveBeenCalledWith([mockUserId]);
        expect(ws.broadcastLobbyEvent).not.toHaveBeenCalled();
      } else {
        expect(saved).not.toHaveProperty('startedAt');
        expect(res.body.message).toBe('Game created successfully');
        expect(ws.broadcastLobbyEvent).toHaveBeenCalledWith(
          'lobby:game_created',
          expect.objectContaining({ id: mockGameId, status: 'waiting' })
        );
      }
    });

    it.each([
      { maxPlayers: 2, isRated: false, difficulty: [2, 4], reason: 'Too many AI seats' },
      { maxPlayers: 3, isRated: true, difficulty: [2, 4], reason: 'AI games cannot be rated' },
      {
        maxPlayers: 3,
        isRated: false,
        difficulty: [2],
        reason: 'Must provide difficulty for each AI opponent',
      },
    ])('rejects $reason before writing', async ({ maxPlayers, isRated, difficulty, reason }) => {
      const res = await request(buildApp())
        .post('/api/games')
        .send({
          ...validCreatePayload,
          maxPlayers,
          isRated,
          aiOpponents: { count: 2, difficulty },
        });
      expect(res.status).toBe(400);
      expect(res.body.error.message).toBe(reason);
      expect(mockGameCreate).not.toHaveBeenCalled();
    });

    it('answers 400 when asked for an AI type that cannot be played', async () => {
      const res = await request(buildApp(null, errorHandler))
        .post('/api/games')
        .send({
          ...validCreatePayload,
          aiOpponents: { count: 1, difficulty: [5], aiType: 'ig_gmo' },
        });

      expect(res.status).toBe(400);
      expect(res.body.error.message).toContain('ig_gmo is not available');
      expect(mockGameCreate).not.toHaveBeenCalled();
    });

    it.each([
      ['outside production', false],
      ['in production', true],
    ])('refuses single rule options %s', async (_where, isProduction) => {
      const settings = config as { isProduction: boolean };
      const was = settings.isProduction;
      settings.isProduction = isProduction;
      try {
        const ask = (rulesOptions: object) =>
          request(buildApp(null, errorHandler))
            .post('/api/games')
            .send({ ...validCreatePayload, rulesOptions });
        for (const option of [
          { scoring: 'multiplier' },
          { pointsTarget: 36 },
          { territoryClaim: 'keep-a-stack' },
          { landTarget: 'alone' },
          { landSpaces: 21 },
          { claimStacks: 'one-player' },
          { territoryRules: 'land-target' },
          { realMoves: 'played' },
          { leaveRing: 'either' },
          { leftRings: 'safe' },
          { boardEdges: 'joined' },
          { territoryJoins: 'corners' },
        ]) {
          const answer = await ask(option);
          expect(answer.status).toBe(400);
          expect(answer.body.error.message).toBe(
            'Name the rules in rulesChoice. The single options are not accepted.'
          );
        }
        if (isProduction) expect((await ask({ ringsPerPlayer: 24 })).status).toBe(400);
        expect(mockGameCreate).not.toHaveBeenCalled();
      } finally {
        settings.isProduction = was;
      }
    });

    it.each([
      [
        undefined,
        {
          scoring: 'multiplier',
          pointsTarget: 60,
          territoryClaim: 'stack-at-start',
          recovery: 'empty-hand',
          realMoves: 'played',
          leaveRing: 'jumps',
          leftRings: 'safe',
          landSpaces: 32,
        },
      ],
      [
        { level: 'simple' },
        {
          scoring: 'multiplier',
          pointsTarget: 36,
          territoryClaim: 'keep-a-stack',
          recovery: 'no-placement',
          realMoves: 'played',
          landSpaces: 32,
        },
      ],
      [{ classic: true }, {}],
    ])('stores the full rules of a new game for the choice %j', async (rulesChoice, rules) => {
      mockGameCreate.mockResolvedValue({ id: 'g', gameState: {} });
      await request(buildApp(null, errorHandler))
        .post('/api/games')
        .send({ ...validCreatePayload, rulesChoice });
      expect(mockGameCreate.mock.calls[0][0].data.gameState.rulesOptions).toEqual({
        swapRuleEnabled: false,
        ...('scoring' in rules && { ringsPerPlayer: 24 }),
        ...rules,
      });
    });

    it.each([
      ['square8', 400],
      ['hex8', 400],
      ['square19', 201],
    ])('answers a request for sudden death on %s with %i', async (boardType, status) => {
      mockGameCreate.mockResolvedValue({ id: 'g', gameState: {} });
      const answer = await request(buildApp(null, errorHandler))
        .post('/api/games')
        .send({ ...validCreatePayload, boardType, rulesChoice: { claim: 'last-stack' } });
      expect(answer.status).toBe(status);
      expect(mockGameCreate).toHaveBeenCalledTimes(status === 201 ? 1 : 0);
      if (status === 400) expect(answer.body.error.message).toMatch(/Reload the page/);
    });

    it('retries prisma.game.create on P2002 inviteCode race collision instead of failing 500', async () => {
      const p2002 = Object.assign(new Error('Unique constraint failed'), {
        code: 'P2002',
        meta: { target: ['inviteCode'] },
      });
      mockGameCreate.mockRejectedValueOnce(p2002).mockResolvedValueOnce({
        id: mockGameId,
        boardType: 'square8',
        maxPlayers: 2,
        status: 'waiting',
        allowSpectators: true,
        inviteCode: 'RETRY123',
        player1Id: mockUserId,
      });

      const app = buildApp(null);
      const res = await request(app).post('/api/games').send(validCreatePayload);

      expect(res.status).toBe(201);
      expect(res.body.success).toBe(true);
      expect(mockGameCreate).toHaveBeenCalledTimes(2);
    });

    it('still returns 201 if post-commit WebSocket lobby broadcast throws', async () => {
      mockGameCreate.mockResolvedValueOnce({
        id: mockGameId,
        boardType: 'square8',
        maxPlayers: 2,
        status: 'waiting',
        allowSpectators: true,
        inviteCode: 'CODE1234',
        player1Id: mockUserId,
      });
      const ws = {
        broadcastLobbyEvent: jest.fn(() => {
          throw new Error('redis adapter disconnected');
        }),
        notifyLobbyPlayers: jest.fn(),
      };

      const app = buildApp(ws);
      const res = await request(app).post('/api/games').send(validCreatePayload);

      expect(res.status).toBe(201);
      expect(res.body.success).toBe(true);
      expect(res.body.data.game.id).toBe(mockGameId);
    });

    it('sets Retry-After header on 429 rate-limit responses', async () => {
      mockConsumeRateLimit.mockResolvedValueOnce({ allowed: false, retryAfter: 42.2 });

      const app = buildApp(null);
      const res = await request(app).post('/api/games').send(validCreatePayload);

      expect(res.status).toBe(429);
      expect(res.headers['retry-after']).toBe('43');
    });

    it('ignores a client-supplied X-Forwarded-For header when limiting by address', async () => {
      mockGameCreate.mockResolvedValueOnce({
        id: mockGameId,
        boardType: 'square8',
        maxPlayers: 2,
        status: 'waiting',
        allowSpectators: true,
        inviteCode: 'ARR12345',
        player1Id: mockUserId,
      });

      const app = express();
      app.use(express.json());
      app.use((req: Request, _res: Response, next: NextFunction) => {
        (req as Request & { user?: { id: string; email: string; username: string } }).user = {
          id: mockUserId,
          email: 'player@example.com',
          username: 'player1',
        };
        req.headers['x-forwarded-for'] = '203.0.113.10, 10.0.0.1';
        next();
      });
      const router = express.Router();
      registerCreateGameRoute(router, { getWebSocketServer: () => null });
      app.use('/api/games', router);
      app.use(
        (
          err: Error & { statusCode?: number; code?: string },
          _req: Request,
          res: Response,
          _next: NextFunction
        ) => {
          res.status(err.statusCode ?? 500).json({
            success: false,
            error: { code: err.code ?? 'INTERNAL_ERROR', message: err.message },
          });
        }
      );

      const res = await request(app).post('/api/games').send(validCreatePayload);

      expect(res.status).toBe(201);
      const ipCalls = mockConsumeRateLimit.mock.calls.filter(([name]) => name === 'gameCreateIp');
      expect(ipCalls).toHaveLength(1);
      expect(ipCalls[0][1]).not.toBe('203.0.113.10');
    });
  });

  describe('POST /api/games/:gameId/leave (leaveGameRoute)', () => {
    it('returns 200 after committed resignation even if follow-up winner lookup or broadcast throws', async () => {
      mockGameFindUnique
        .mockResolvedValueOnce({
          id: mockGameId,
          status: 'active',
          allowSpectators: true,
          player1Id: mockUserId,
          player2Id: mockOtherUserId,
          player3Id: null,
          player4Id: null,
          gameState: {},
        })
        .mockRejectedValueOnce(new Error('read replica transient timeout'));

      const ws = {
        handlePlayerResignFromHttp: jest.fn().mockResolvedValue(true),
        broadcastLobbyEvent: jest.fn(() => {
          throw new Error('ws broadcast failure');
        }),
      };

      const app = buildApp(ws);
      const res = await request(app)
        .post(`/api/games/${mockGameId}/leave`)
        .send({ expectedStatus: 'active' });

      expect(res.status).toBe(200);
      expect(res.body.success).toBe(true);
      expect(res.body.data).toEqual({ winnerId: null });
    });

    it('returns 200 after committed waiting-game leave even if lobby broadcast throws', async () => {
      mockGameFindUnique.mockResolvedValueOnce({
        id: mockGameId,
        status: 'waiting',
        maxPlayers: 2,
        allowSpectators: true,
        player1Id: mockUserId,
        player2Id: mockOtherUserId,
        player3Id: null,
        player4Id: null,
        gameState: {},
      });
      mockGameUpdate.mockResolvedValueOnce({ id: mockGameId });

      const ws = {
        refreshSeatsAfterLeave: jest.fn().mockResolvedValue(undefined),
        broadcastLobbyEvent: jest.fn(() => {
          throw new Error('lobby broadcast exploded');
        }),
        notifyLobbyPlayers: jest.fn(),
      };

      const app = buildApp(ws);
      const res = await request(app)
        .post(`/api/games/${mockGameId}/leave`)
        .send({ expectedStatus: 'waiting' });

      expect(res.status).toBe(200);
      expect(res.body.success).toBe(true);
    });

    it('sanitizes and clamps malformed aiOpponents.count in lobby:game_joined playerCount', async () => {
      mockGameFindUnique.mockResolvedValueOnce({
        id: mockGameId,
        status: 'waiting',
        maxPlayers: 4,
        allowSpectators: true,
        player1Id: mockUserId,
        player2Id: mockOtherUserId,
        player3Id: null,
        player4Id: null,
        gameState: { aiOpponents: { count: -3 } },
      });
      mockGameUpdate.mockResolvedValueOnce({ id: mockGameId });

      const ws = {
        refreshSeatsAfterLeave: jest.fn().mockResolvedValue(undefined),
        broadcastLobbyEvent: jest.fn(),
        notifyLobbyPlayers: jest.fn(),
      };

      const app = buildApp(ws);
      const res = await request(app).post(`/api/games/${mockGameId}/leave`).send({});

      expect(res.status).toBe(200);
      expect(ws.broadcastLobbyEvent).toHaveBeenCalledWith('lobby:game_joined', {
        gameId: mockGameId,
        playerCount: 1,
      });
    });
  });

  describe('GET /api/games/user/:userId (userGamesRoute)', () => {
    it('falls back to online_game / resultReason when recordMetadata.source or outcome is empty string', async () => {
      mockGameFindMany.mockResolvedValueOnce([
        {
          id: mockGameId,
          boardType: 'square8',
          status: 'completed',
          maxPlayers: 2,
          player1Id: mockUserId,
          player2Id: mockOtherUserId,
          player3Id: null,
          player4Id: null,
          winnerId: mockUserId,
          winner: { id: mockUserId, username: 'player1' },
          isRated: false,
          outcome: '   ',
          recordMetadata: { source: '   ' },
          gameState: {
            gameResult: { winner: 1, reason: 'ring_elimination' },
          },
          createdAt: new Date('2026-12-22T01:00:00.000Z'),
          endedAt: new Date('2026-12-22T01:10:00.000Z'),
          _count: { moves: 18 },
        },
      ]);
      mockGameCount.mockResolvedValueOnce(1);

      const app = buildApp(null);
      const res = await request(app).get(`/api/games/user/${mockUserId}`);

      expect(res.status).toBe(200);
      expect(res.body.data.games[0].source).toBe('online_game');
      expect(res.body.data.games[0].outcome).toBe('ring_elimination');
    });

    it('handles serialized ISO string timestamps safely without throwing TypeError', async () => {
      mockGameFindMany.mockResolvedValueOnce([
        {
          id: mockGameId,
          boardType: 'square8',
          status: 'completed',
          maxPlayers: 2,
          player1Id: mockUserId,
          player2Id: mockOtherUserId,
          player3Id: null,
          player4Id: null,
          winnerId: mockUserId,
          winner: { id: mockUserId, username: 'player1' },
          isRated: true,
          outcome: 'ring_elimination',
          recordMetadata: { source: 'online_game' },
          gameState: {},
          createdAt: '2026-12-22T01:00:00.000Z',
          endedAt: '2026-12-22T01:15:00.000Z',
          _count: { moves: 22 },
        },
      ]);
      mockGameCount.mockResolvedValueOnce(1);

      const app = buildApp(null);
      const res = await request(app).get(`/api/games/user/${mockUserId}`);

      expect(res.status).toBe(200);
      expect(res.body.data.games[0].createdAt).toBe('2026-12-22T01:00:00.000Z');
      expect(res.body.data.games[0].endedAt).toBe('2026-12-22T01:15:00.000Z');
    });
  });
});
