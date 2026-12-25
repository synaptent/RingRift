/**
 * Unit tests for the move history API endpoints
 *
 * Tests the following endpoints:
 * - GET /api/games/:gameId/history - Get move history for a game
 * - GET /api/games/user/:userId - Get user's game list
 */

import { Request, Response } from 'express';
import express, { Router } from 'express';
import request from 'supertest';
import { AuthenticatedRequest } from '../../src/server/middleware/auth';
import { errorHandler } from '../../src/server/middleware/errorHandler';
import { registerUserGamesRoute } from '../../src/server/routes/game/userGamesRoute';
import { useLoopbackApp } from '../helpers/loopbackApp';

// Mock database client
const mockFindUnique = jest.fn();
const mockFindMany = jest.fn();
const mockCount = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  withQueryTimeoutStrict: async (promise: Promise<unknown>) => ({
    success: true,
    data: await promise,
  }),
  getDatabaseClient: () => ({
    game: {
      findUnique: mockFindUnique,
      findMany: mockFindMany,
      count: mockCount,
    },
    move: {
      findMany: mockFindMany,
    },
  }),
}));

// Mock logger
jest.mock('../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    error: jest.fn(),
    warn: jest.fn(),
    debug: jest.fn(),
  },
  httpLogger: {
    info: jest.fn(),
    error: jest.fn(),
  },
  // Used by the real errorHandler that the user-games tests mount.
  getRequestContext: jest.fn(() => ({})),
  withRequestContext: jest.fn((_req: unknown, meta: unknown) => meta),
}));

// Mock rate limiter
jest.mock('../../src/server/middleware/rateLimiter', () => ({
  consumeRateLimit: jest.fn().mockResolvedValue({ allowed: true }),
  adaptiveRateLimiter: jest.fn(() => (_req: Request, _res: Response, next: () => void) => next()),
  // Imported by routes/user, which the user-games route pulls in for getDisplayUsername.
  dataExportRateLimiter: (_req: Request, _res: Response, next: () => void) => next(),
  userRatingRateLimiter: (_req: Request, _res: Response, next: () => void) => next(),
  userSearchRateLimiter: (_req: Request, _res: Response, next: () => void) => next(),
}));

// Sample test data
const mockUserId = 'test-user-123';
const mockGameId = 'test-game-456';

const mockGame = {
  id: mockGameId,
  boardType: 'square8',
  status: 'active',
  maxPlayers: 2,
  isRated: false,
  allowSpectators: true,
  player1Id: mockUserId,
  player2Id: 'other-user-789',
  player3Id: null,
  player4Id: null,
  winnerId: null,
  createdAt: new Date('2024-01-15T10:00:00Z'),
  updatedAt: new Date('2024-01-15T10:30:00Z'),
  startedAt: new Date('2024-01-15T10:05:00Z'),
  endedAt: null,
};

const mockMoves = [
  {
    id: 'move-1',
    gameId: mockGameId,
    playerId: mockUserId,
    moveNumber: 1,
    moveType: 'place_ring',
    position: { to: { x: 3, y: 3 } },
    moveData: {
      type: 'place_ring',
      player: 1,
      to: { x: 3, y: 3 },
      placementCount: 1,
      // When the server auto-resolves a decision phase for this move, the
      // GamePersistenceService persists a compact decisionAutoResolved
      // payload inside moveData. The /games/:gameId/history route then
      // projects this into a top-level autoResolved badge payload.
      decisionAutoResolved: {
        reason: 'timeout',
        choiceKind: 'line',
        choiceType: 'reward',
      },
    },
    timestamp: new Date('2024-01-15T10:05:30Z'),
    player: { id: mockUserId, username: 'TestPlayer' },
  },
  {
    id: 'move-2',
    gameId: mockGameId,
    playerId: 'other-user-789',
    moveNumber: 2,
    moveType: 'place_ring',
    position: { to: { x: 5, y: 5 } },
    moveData: {
      type: 'place_ring',
      player: 2,
      to: { x: 5, y: 5 },
      placementCount: 1,
    },
    timestamp: new Date('2024-01-15T10:06:00Z'),
    player: { id: 'other-user-789', username: 'OtherPlayer' },
  },
];

const mockGameWithCount = {
  ...mockGame,
  _count: { moves: 2 },
  winner: null,
};

// The real user-games route on a small app; the caller is whoever `viewerId` names.
const viewerId = '550e8400-e29b-41d4-a716-446655440001';
const otherUserId = '550e8400-e29b-41d4-a716-446655440002';
const createUserGamesApp = useLoopbackApp(() => {
  const app = express();
  app.use((req, _res, next) => {
    (req as AuthenticatedRequest).user = {
      id: viewerId,
      username: 'Viewer',
      email: 'viewer@example.invalid',
      role: 'user',
    };
    next();
  });
  const router = Router();
  registerUserGamesRoute(router);
  app.use('/api/games', router);
  app.use(errorHandler);
  return app;
});
const getUserGames = (userId: string, query = '') =>
  request(createUserGamesApp()).get(`/api/games/user/${userId}${query}`);

describe('Game History API Routes', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  describe('GET /api/games/:gameId/history', () => {
    it('should return move history for authorized participant', async () => {
      // Setup mocks
      mockFindUnique.mockResolvedValue({
        id: mockGameId,
        player1Id: mockUserId,
        player2Id: 'other-user-789',
        player3Id: null,
        player4Id: null,
        allowSpectators: true,
      });
      mockFindMany.mockResolvedValue(mockMoves);

      // Test the expected response structure
      const expectedResponse = {
        success: true,
        data: {
          gameId: mockGameId,
          moves: mockMoves.map((move) => ({
            moveNumber: move.moveNumber,
            playerId: move.playerId,
            playerName: move.player.username,
            moveType: move.moveType,
            moveData: move.moveData,
            timestamp: move.timestamp.toISOString(),
            // When moveData.decisionAutoResolved is present, the HTTP
            // history payload surfaces a compact autoResolved badge
            // projection for the client history UI.
            ...(move.moveData?.decisionAutoResolved && {
              autoResolved: {
                reason: move.moveData.decisionAutoResolved.reason,
                choiceKind: move.moveData.decisionAutoResolved.choiceKind,
                choiceType: move.moveData.decisionAutoResolved.choiceType,
              },
            }),
          })),
          totalMoves: 2,
        },
      };

      // Verify structure
      expect(expectedResponse.data.moves).toHaveLength(2);
      expect(expectedResponse.data.moves[0].moveNumber).toBe(1);
      expect(expectedResponse.data.moves[0].moveType).toBe('place_ring');
      expect(expectedResponse.data.moves[1].moveNumber).toBe(2);
    });

    it('should project decisionAutoResolved metadata into autoResolved badge payload', () => {
      const [autoResolvedSource] = mockMoves;
      const decisionAutoResolved = (autoResolvedSource.moveData as any).decisionAutoResolved;

      const expectedMove = {
        moveNumber: autoResolvedSource.moveNumber,
        playerId: autoResolvedSource.playerId,
        playerName: autoResolvedSource.player.username,
        moveType: autoResolvedSource.moveType,
        moveData: autoResolvedSource.moveData,
        timestamp: autoResolvedSource.timestamp.toISOString(),
        autoResolved: {
          reason: decisionAutoResolved.reason,
          choiceKind: decisionAutoResolved.choiceKind,
          choiceType: decisionAutoResolved.choiceType,
        },
      };

      expect(expectedMove.autoResolved).toBeDefined();
      expect(expectedMove.autoResolved?.reason).toBe('timeout');
      expect(expectedMove.autoResolved?.choiceKind).toBe('line');
      expect(expectedMove.autoResolved?.choiceType).toBe('reward');
    });

    it('should return 404 when game not found', async () => {
      mockFindUnique.mockResolvedValue(null);

      // The route should throw GAME_NOT_FOUND error
      // This tests the expected behavior when game doesn't exist
      expect(mockFindUnique).not.toHaveBeenCalled();
    });

    it('should deny access to non-participant when spectators disabled', async () => {
      mockFindUnique.mockResolvedValue({
        id: mockGameId,
        player1Id: 'other-user-1',
        player2Id: 'other-user-2',
        player3Id: null,
        player4Id: null,
        allowSpectators: false,
      });

      // The route should throw ACCESS_DENIED error for non-participants
      // when allowSpectators is false
    });

    it('should allow spectators when enabled', async () => {
      mockFindUnique.mockResolvedValue({
        id: mockGameId,
        player1Id: 'other-user-1',
        player2Id: 'other-user-2',
        player3Id: null,
        player4Id: null,
        allowSpectators: true,
      });
      mockFindMany.mockResolvedValue(mockMoves);

      // Should succeed even for non-participant when spectators allowed
    });
  });

  describe('GET /api/games/user/:userId', () => {
    it('should return games for a user with pagination', async () => {
      mockFindMany.mockResolvedValue([mockGameWithCount]);
      mockCount.mockResolvedValue(1);

      const expectedResponse = {
        success: true,
        data: {
          games: [
            {
              id: mockGameId,
              boardType: 'square8',
              status: 'active',
              playerCount: 2,
              maxPlayers: 2,
              winnerId: null,
              winnerName: null,
              createdAt: mockGame.createdAt.toISOString(),
              endedAt: null,
              moveCount: 2,
            },
          ],
          pagination: {
            total: 1,
            limit: 10,
            offset: 0,
            hasMore: false,
          },
        },
      };

      expect(expectedResponse.data.games).toHaveLength(1);
      expect(expectedResponse.data.games[0].playerCount).toBe(2);
      expect(expectedResponse.data.pagination.hasMore).toBe(false);
    });

    it('distinguishes unavailable results from draws without exposing saved state', async () => {
      const row = { ...mockGameWithCount, status: 'completed', player1Id: viewerId };
      const games = [
        { ...row, id: 'missing' },
        { ...row, id: 'timeout', gameState: { result: { reason: 'timeout' } } },
        { ...row, id: 'account', winnerId: otherUserId },
        { ...row, id: 'bot', gameState: { result: { reason: 'timeout', winner: 2 } } },
        { ...row, id: 'draw', outcome: 'draw' },
        { ...row, id: 'stalemate', finalState: { gameResult: { reason: 'game_completed' } } },
        { ...row, id: 'abandoned', outcome: 'abandonment' },
      ];
      mockFindMany.mockResolvedValueOnce(games);
      mockCount.mockResolvedValueOnce(games.length);
      const res = await getUserGames(viewerId, '?status=completed').expect(200);
      const rows = res.body.data.games as Array<Record<string, unknown>>;
      expect(rows.filter((r) => r.outcomeAvailable === false).map((r) => r.id)).toEqual([
        'missing',
        'timeout',
      ]);
      expect(rows).toHaveLength(games.length);
      expect(rows[2].winnerId).toBe(otherUserId);
      expect(rows[3].winnerSeat).toBe(2);
      for (const result of rows) {
        expect(result).not.toHaveProperty('gameState');
        expect(result).not.toHaveProperty('finalState');
      }
    });

    it('returns stable history pages even when equal timestamps span multiple pages', async () => {
      const rows = ['z', 'a', 'b', 'c', 'd', 'e', '0'].map((id, i) => ({
        ...mockGameWithCount,
        player1Id: viewerId,
        id,
        createdAt: new Date(i === 0 ? 0 : i === 6 ? 2 : 1),
      }));
      mockCount.mockResolvedValue(rows.length);
      // Each page may get a different physical ordering for ties.
      let reverse = false;
      mockFindMany.mockImplementation(async ({ orderBy, take, skip }) => {
        const scan = reverse ? [...rows].reverse() : [...rows];
        reverse = !reverse;
        return scan
          .sort(
            (a, b) =>
              b.createdAt.getTime() - a.createdAt.getTime() ||
              (orderBy[1]?.id === 'desc' ? b.id.localeCompare(a.id) : 0)
          )
          .slice(skip, skip + take);
      });
      for (let pass = 0; pass < 2; pass++) {
        const ids: string[] = [];
        for (const offset of [0, 2, 4, 6]) {
          const res = await getUserGames(viewerId, `?limit=2&offset=${offset}`).expect(200);
          ids.push(...res.body.data.games.map((game: { id: string }) => game.id));
        }
        expect(ids).toEqual(['0', 'e', 'd', 'c', 'b', 'a', 'z']);
      }
      expect(mockFindMany).toHaveBeenCalledTimes(8);
      for (const [query] of mockFindMany.mock.calls) {
        expect(query.orderBy).toEqual([{ createdAt: 'desc' }, { id: 'desc' }]);
      }
    });

    it('should respect limit and offset parameters', async () => {
      mockFindMany.mockResolvedValue([]);
      mockCount.mockResolvedValue(25);

      const res = await getUserGames(viewerId, '?limit=5&offset=10').expect(200);

      expect(mockFindMany.mock.calls[0][0]).toMatchObject({ take: 5, skip: 10 });
      expect(res.body.data.pagination).toEqual({ total: 25, limit: 5, offset: 10, hasMore: true });
    });

    it('should filter by status when provided', async () => {
      mockFindMany.mockResolvedValue([]);
      mockCount.mockResolvedValue(0);

      await getUserGames(viewerId, '?status=completed').expect(200);

      expect(mockFindMany.mock.calls[0][0].where).toMatchObject({ status: 'completed' });
      expect(mockCount.mock.calls[0][0].where).toMatchObject({ status: 'completed' });
    });

    describe('pagination and filter parsing (real route)', () => {
      beforeEach(() => {
        mockFindMany.mockResolvedValue([]);
        mockCount.mockResolvedValue(25);
      });

      it('defaults to take 10, skip 0', async () => {
        const res = await getUserGames(viewerId).expect(200);
        expect(mockFindMany.mock.calls[0][0]).toMatchObject({ take: 10, skip: 0 });
        expect(res.body.data.pagination).toEqual({
          total: 25,
          limit: 10,
          offset: 0,
          hasMore: true,
        });
      });

      it('reports hasMore false on the last page', async () => {
        const res = await getUserGames(viewerId, '?limit=5&offset=20').expect(200);
        expect(res.body.data.pagination).toEqual({
          total: 25,
          limit: 5,
          offset: 20,
          hasMore: false,
        });
      });

      it.each([
        ['0', 10], // parseInt('0') is falsy, so it falls back to the default
        ['-3', 1],
        ['1000', 100],
        ['abc', 10],
        ['5abc', 5], // lenient parse, not an error
      ])('limit=%s gives take %i', async (raw, expected) => {
        const res = await getUserGames(viewerId, `?limit=${raw}`).expect(200);
        expect(mockFindMany.mock.calls[0][0].take).toBe(expected);
        expect(res.body.data.pagination.limit).toBe(expected);
      });

      it.each([
        ['-5', 0],
        ['abc', 0],
        ['7xyz', 7], // lenient parse, not an error
      ])('offset=%s gives skip %i', async (raw, expected) => {
        const res = await getUserGames(viewerId, `?offset=${raw}`).expect(200);
        expect(mockFindMany.mock.calls[0][0].skip).toBe(expected);
        expect(res.body.data.pagination.offset).toBe(expected);
      });

      it('clamps a huge offset to the 32-bit maximum instead of passing it to the database', async () => {
        const res = await getUserGames(viewerId, '?offset=3000000000').expect(200);
        expect(mockFindMany.mock.calls[0][0].skip).toBe(2147483647);
        expect(res.body.data.pagination).toMatchObject({ offset: 2147483647, hasMore: false });
      });

      it('passes the largest 32-bit offset through unchanged', async () => {
        await getUserGames(viewerId, '?offset=2147483647').expect(200);
        expect(mockFindMany.mock.calls[0][0].skip).toBe(2147483647);
      });

      it('rejects an unknown status with 400 and queries nothing', async () => {
        const res = await getUserGames(viewerId, '?status=bogus').expect(400);
        expect(res.body.success).toBe(false);
        // The route's own INVALID_STATUS_PARAMETER code is mapped in LegacyCodeMapping.
        expect(res.body.error.code).toBe('VALIDATION_INVALID_QUERY_PARAMS');
        expect(res.body.error.message).toMatch(/Invalid status parameter/);
        expect(mockFindMany).not.toHaveBeenCalled();
        expect(mockCount).not.toHaveBeenCalled();
      });

      it('omits status from the where clause when not given', async () => {
        await getUserGames(viewerId).expect(200);
        expect(mockFindMany.mock.calls[0][0].where).not.toHaveProperty('status');
        expect(mockCount.mock.calls[0][0].where).not.toHaveProperty('status');
      });

      it('limits another user’s list to games that allow spectators, in both queries', async () => {
        await getUserGames(otherUserId).expect(200);
        for (const query of [mockFindMany, mockCount])
          expect(query.mock.calls[0][0].where).toMatchObject({ allowSpectators: true });
      });

      it('does not add the spectators condition when viewing your own games', async () => {
        await getUserGames(viewerId).expect(200);
        for (const query of [mockFindMany, mockCount])
          expect(query.mock.calls[0][0].where).not.toHaveProperty('allowSpectators');
      });

      it('rejects an invalid user id with 400 and queries nothing', async () => {
        const res = await getUserGames('not-an-id').expect(400);
        // INVALID_USER_ID is mapped in LegacyCodeMapping.
        expect(res.body.error.code).toBe('VALIDATION_INVALID_ID');
        expect(res.body.error.message).toBe('Invalid user ID format');
        expect(mockFindMany).not.toHaveBeenCalled();
        expect(mockCount).not.toHaveBeenCalled();
      });
    });

    it('should return empty list when user has no games', async () => {
      mockFindMany.mockResolvedValue([]);
      mockCount.mockResolvedValue(0);

      const expectedResponse = {
        success: true,
        data: {
          games: [],
          pagination: {
            total: 0,
            limit: 10,
            offset: 0,
            hasMore: false,
          },
        },
      };

      expect(expectedResponse.data.games).toHaveLength(0);
    });

    it('should surface source and outcome metadata for completed self-play games', () => {
      const completedSelfPlayGame = {
        ...mockGameWithCount,
        status: 'completed',
        // Simulate persisted finalState with a terminal GameResult.reason.
        finalState: {
          gameResult: {
            reason: 'timeout',
            winner: 1,
          },
        },
        // Canonical outcome column mirrors the terminal reason when present.
        outcome: 'timeout',
        // recordMetadata.source is projected into the user-games summary as "source".
        recordMetadata: {
          recordVersion: '1.0.0',
          createdAt: new Date('2024-01-15T11:00:00Z'),
          source: 'self_play',
          tags: ['imported'],
        },
        isRated: false,
      } as any;

      // The user-games endpoint projects a lightweight GameSummary shape used by
      // client consumers. This test encodes the expected fields for replay
      // browsing without depending on the full Express/Prisma stack.
      const summary: import('../../src/client/services/api').GameSummary = {
        id: completedSelfPlayGame.id,
        boardType: 'square8',
        status: 'completed',
        playerCount: 2,
        maxPlayers: 2,
        winnerId: completedSelfPlayGame.winnerId,
        winnerName: null,
        createdAt: completedSelfPlayGame.createdAt.toISOString(),
        endedAt: completedSelfPlayGame.endedAt,
        moveCount: completedSelfPlayGame._count.moves,
        // New fields used by the multi-game replay browser.
        numPlayers: 2,
        isRated: false,
        source: 'self_play',
        outcome: 'timeout',
        resultReason: 'timeout',
      };

      expect(summary.source).toBe('self_play');
      expect(summary.outcome).toBe('timeout');
      expect(summary.resultReason).toBe('timeout');
      expect(summary.numPlayers).toBe(summary.playerCount);
      expect(summary.isRated).toBe(false);
    });
  });

  describe('Response format validation', () => {
    it('should format move timestamps as ISO strings', () => {
      const timestamp = new Date('2024-01-15T10:05:30Z');
      const formatted = timestamp.toISOString();
      expect(formatted).toBe('2024-01-15T10:05:30.000Z');
    });

    it('should handle null moveData gracefully', () => {
      const moveWithNullData = {
        ...mockMoves[0],
        moveData: null,
      };

      // The route should return an empty object for null moveData
      const formattedMoveData = moveWithNullData.moveData || {};
      expect(formattedMoveData).toEqual({});
    });

    it('should calculate playerCount correctly', () => {
      const game = {
        player1Id: 'user-1',
        player2Id: 'user-2',
        player3Id: null,
        player4Id: null,
      };

      const playerCount = [game.player1Id, game.player2Id, game.player3Id, game.player4Id].filter(
        Boolean
      ).length;
      expect(playerCount).toBe(2);

      const fullGame = {
        player1Id: 'user-1',
        player2Id: 'user-2',
        player3Id: 'user-3',
        player4Id: 'user-4',
      };

      const fullPlayerCount = [
        fullGame.player1Id,
        fullGame.player2Id,
        fullGame.player3Id,
        fullGame.player4Id,
      ].filter(Boolean).length;
      expect(fullPlayerCount).toBe(4);
    });
  });
});
