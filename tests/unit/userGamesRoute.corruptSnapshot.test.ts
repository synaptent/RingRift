import express, { Express, NextFunction, Request, Response } from 'express';
import request from 'supertest';
import { registerUserGamesRoute } from '../../src/server/routes/game/userGamesRoute';
import { historyResult } from '../../src/client/utils/completedGames';
import { errorHandler } from '../../src/server/middleware/errorHandler';

const mockUserId = '11111111-1111-4111-8111-111111111111';
const mockGameFindMany = jest.fn();
const mockGameCount = jest.fn();
const mockHttpWarn = jest.fn();

const mockPrismaClient = {
  game: {
    findMany: mockGameFindMany,
    count: mockGameCount,
  },
};

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => mockPrismaClient,
  withQueryTimeoutStrict: async <T>(p: Promise<T>) => ({ success: true as const, data: await p }),
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), warn: jest.fn(), error: jest.fn(), debug: jest.fn() },
  httpLogger: {
    info: jest.fn(),
    warn: (...args: unknown[]) => mockHttpWarn(...args),
    error: jest.fn(),
  },
}));

function buildApp(): Express {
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
  registerUserGamesRoute(router);
  app.use('/api/games', router);
  app.use(errorHandler);
  return app;
}

describe('GET /api/games/user/:userId corrupt snapshot resilience', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('distinguishes the online_game fallback from a stored source without changing old responses', async () => {
    const now = new Date('2026-12-24T00:00:00Z');
    const metadata = [
      undefined,
      null,
      {},
      { source: null },
      { source: '  ' },
      { source: 5 },
      { source: 'online_game' },
      { source: ' self_play ' },
      { source: 'archive_2026' },
    ];
    mockGameFindMany.mockResolvedValue(
      metadata.map((recordMetadata, index) => ({
        id: 'game-' + index,
        status: 'completed',
        boardType: 'square8',
        maxPlayers: 2,
        player1Id: mockUserId,
        player2Id: '22222222-2222-4222-8222-222222222222',
        gameState: JSON.stringify({ result: { reason: 'draw' } }),
        createdAt: now,
        endedAt: now,
        _count: { moves: 4 },
        recordMetadata,
      }))
    );
    mockGameCount.mockResolvedValue(metadata.length);

    const res = await request(buildApp()).get(`/api/games/user/${mockUserId}?status=completed`);
    expect(res.status).toBe(200);
    expect(res.body.data.pagination.total).toBe(metadata.length);
    const games = res.body.data.games;
    expect(games).toHaveLength(metadata.length);
    for (const game of games.slice(0, 6)) {
      expect(game).toMatchObject({ source: 'online_game', sourceAvailable: false });
    }
    expect(games[6]).toMatchObject({ source: 'online_game' });
    expect(games[6].sourceAvailable).not.toBe(false);
    expect(games[7].source).toBe('self_play');
    expect(games[8].source).toBe('archive_2026');
  });

  it('returns 200 with healthy games when one row has corrupt JSON gameState or invalid winner seat', async () => {
    const now = new Date('2026-12-24T00:00:00Z');
    mockGameFindMany.mockResolvedValue([
      {
        id: 'game-corrupt-json',
        boardType: 'square8',
        status: 'completed',
        maxPlayers: 2,
        player1Id: mockUserId,
        player2Id: '22222222-2222-4222-8222-222222222222',
        player3Id: null,
        player4Id: null,
        winnerId: mockUserId,
        winner: { id: mockUserId, username: 'player1' },
        gameState: '{not-valid-json',
        outcome: 'resignation',
        isRated: true,
        createdAt: now,
        endedAt: now,
        _count: { moves: 12 },
      },
      {
        id: 'game-invalid-winner',
        boardType: 'square8',
        status: 'completed',
        maxPlayers: 2,
        player1Id: mockUserId,
        player2Id: null,
        player3Id: null,
        player4Id: null,
        winnerId: null,
        winner: null,
        gameState: JSON.stringify({
          aiOpponents: { count: 1 },
          result: { reason: 'ring_elimination', winner: 9 },
        }),
        outcome: 'ring_elimination',
        isRated: false,
        createdAt: now,
        endedAt: now,
        _count: { moves: 20 },
      },
      {
        id: 'game-healthy',
        boardType: 'square8',
        status: 'completed',
        maxPlayers: 2,
        player1Id: mockUserId,
        player2Id: '22222222-2222-4222-8222-222222222222',
        player3Id: null,
        player4Id: null,
        winnerId: mockUserId,
        winner: { id: mockUserId, username: 'player1' },
        gameState: JSON.stringify({ result: { reason: 'territory_control', winner: 1 } }),
        outcome: 'territory_control',
        isRated: true,
        createdAt: now,
        endedAt: now,
        _count: { moves: 34 },
      },
    ]);
    mockGameCount.mockResolvedValue(3);

    const res = await request(buildApp()).get(`/api/games/user/${mockUserId}`);

    expect(res.status).toBe(200);
    expect(res.body.success).toBe(true);
    expect(res.body.data.games).toHaveLength(3);
    expect(res.body.data.games[0]).toMatchObject({
      id: 'game-corrupt-json',
      playerCount: 2,
      outcome: 'resignation',
    });
    expect(res.body.data.games[1]).toMatchObject({
      id: 'game-invalid-winner',
      playerCount: 2,
      outcome: 'ring_elimination',
    });
    expect(res.body.data.games[2]).toMatchObject({
      id: 'game-healthy',
      winnerSeat: 1,
      resultReason: 'territory_control',
    });
    expect(mockHttpWarn).toHaveBeenCalledTimes(2);
  });

  it.each(['draw', null])(
    'claims no result for an unreadable game stored as %s',
    async (outcome) => {
      const now = new Date('2026-12-24T00:00:00Z');
      mockGameFindMany.mockResolvedValue([
        {
          id: 'game-unknown',
          boardType: 'square8',
          status: 'completed',
          maxPlayers: 2,
          player1Id: mockUserId,
          player2Id: null,
          player3Id: null,
          player4Id: null,
          winnerId: null,
          winner: null,
          gameState: '{not-valid-json',
          outcome,
          isRated: false,
          createdAt: now,
          endedAt: now,
          _count: { moves: 20 },
        },
      ]);
      mockGameCount.mockResolvedValue(1);

      const res = await request(buildApp()).get(`/api/games/user/${mockUserId}`);

      expect(res.status).toBe(200);
      const [game] = res.body.data.games;
      expect(game).toMatchObject({ id: 'game-unknown', winnerId: null });
      expect(game).not.toHaveProperty('outcome');
      expect(game).not.toHaveProperty('resultReason');
      expect(game).not.toHaveProperty('winnerSeat');
    }
  );

  // The pages show "Unavailable" for a result that nothing proves, never a draw.
  it.each([
    ['Unavailable', null, 'draw'],
    ['Unavailable', null, null],
    ['Unavailable', null, 'ring_elimination'],
    ['Win', mockUserId, 'ring_elimination'],
    ['Loss', '22222222-2222-4222-8222-222222222222', 'draw'],
  ])(
    'shows %s for an unreadable finished game with winner %s and outcome %s',
    async (expected, winnerId, outcome) => {
      const now = new Date('2026-12-24T00:00:00Z');
      mockGameFindMany.mockResolvedValue([
        {
          id: 'game-unreadable',
          boardType: 'square8',
          status: 'completed',
          maxPlayers: 2,
          player1Id: mockUserId,
          player2Id: '22222222-2222-4222-8222-222222222222',
          player3Id: null,
          player4Id: null,
          winnerId,
          winner: null,
          gameState: '{not-valid-json',
          outcome,
          isRated: false,
          createdAt: now,
          endedAt: now,
          _count: { moves: 20 },
        },
      ]);
      mockGameCount.mockResolvedValue(1);

      const res = await request(buildApp()).get(`/api/games/user/${mockUserId}`);

      expect(res.status).toBe(200);
      expect(historyResult(res.body.data.games[0], mockUserId)).toBe(expected);
    }
  );
});
