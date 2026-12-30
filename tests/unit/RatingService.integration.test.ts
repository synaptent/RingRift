/**
 * Integration tests for RatingService database operations
 *
 * These tests mock the database client to test the integration logic
 * of processGameResult, getPlayerRating, and getLeaderboard.
 */

import { pendingRating } from '../fixtures/pendingRating';
import { RatingService } from '../../src/server/services/RatingService';
import * as connection from '../../src/server/database/connection';

// Mock the database connection module
jest.mock('../../src/server/database/connection');

const mockGetDatabaseClient = connection.getDatabaseClient as jest.MockedFunction<
  typeof connection.getDatabaseClient
>;

describe('RatingService - Database Integration', () => {
  let mockPrisma: any;

  beforeEach(() => {
    jest.clearAllMocks();

    mockPrisma = {
      game: {
        findUnique: jest.fn(),
      },
      user: {
        findUnique: jest.fn(),
        findMany: jest.fn(),
        update: jest.fn(),
        count: jest.fn(),
      },
      ratingHistory: { count: jest.fn().mockResolvedValue(0), create: jest.fn() },
      gameRatingJob: { deleteMany: jest.fn().mockResolvedValue({ count: 1 }) },
      $transaction: jest.fn((callback) => callback(mockPrisma)),
    };

    mockGetDatabaseClient.mockReturnValue(mockPrisma);
  });

  describe('processGameResult', () => {
    it.each([
      ['already consumed', { ratingJob: null }],
      ['active', { status: 'active' }],
      ['AI reservation', { gameState: { aiOpponents: { count: 1 } } }],
      ['duplicate seats', { player2Id: 'player1' }],
      ['invalid winner', { winnerId: 'absent' }],
      ['wrong winner', { winnerId: 'player2' }],
      ['different roster', { player2Id: 'player3' }],
    ] as const)('does not pay a stale or invalid receipt (%s)', async (_, overrides) => {
      mockPrisma.game.findUnique.mockResolvedValue({ ...pendingRating(), ...overrides });
      expect(
        await RatingService.processGameResult('game1', 'player1', ['player1', 'player2'])
      ).toEqual([]);
      expect(mockPrisma.gameRatingJob.deleteMany).not.toHaveBeenCalled();
      expect(mockPrisma.user.update).not.toHaveBeenCalled();
    });
    it('never doubles an existing payment even with a pending job', async () => {
      mockPrisma.game.findUnique.mockResolvedValue(pendingRating());
      mockPrisma.ratingHistory.count.mockResolvedValue(1);
      expect(
        await RatingService.processGameResult('game1', 'player1', ['player1', 'player2'])
      ).toEqual([]);
      expect(mockPrisma.gameRatingJob.deleteMany).not.toHaveBeenCalled();
      expect(mockPrisma.user.update).not.toHaveBeenCalled();
    });
    it('retries a serialization conflict from a fresh read and preserves both K factors', async () => {
      mockPrisma.game.findUnique.mockResolvedValue(pendingRating());
      mockPrisma.user.findMany
        .mockResolvedValueOnce([
          { id: 'player1', rating: 1200, gamesPlayed: 19 },
          { id: 'player2', rating: 1200, gamesPlayed: 20 },
        ])
        .mockResolvedValueOnce([
          { id: 'player1', rating: 1412, gamesPlayed: 20 },
          { id: 'player2', rating: 1178, gamesPlayed: 18 },
        ]);
      mockPrisma.user.update.mockRejectedValueOnce(
        Object.assign(new Error('concurrent rating change'), { code: 'P2034' })
      );
      const actual = await RatingService.processGameResult('game1', 'player1', [
        'player1',
        'player2',
      ]);
      expect(mockPrisma.$transaction).toHaveBeenCalledTimes(2);
      expect(mockPrisma.$transaction).toHaveBeenCalledWith(expect.any(Function), {
        isolationLevel: 'Serializable',
        timeout: 30_000,
      });
      expect(actual.map((r) => r.newRating)).toEqual([
        RatingService.calculateRatingFromMatch(1412, 1178, 1, 16),
        RatingService.calculateRatingFromMatch(1178, 1412, 0, 32),
      ]);
    });

    it('defers a failed job without blocking another pending result', async () => {
      mockPrisma.gameRatingJob.findMany = jest
        .fn()
        .mockResolvedValue([{ gameId: 'bad' }, { gameId: 'good' }]);
      mockPrisma.gameRatingJob.updateMany = jest.fn();
      mockPrisma.game.findUnique
        .mockRejectedValueOnce(new Error('interrupted read'))
        .mockResolvedValueOnce(pendingRating());
      mockPrisma.user.findMany.mockResolvedValue([
        { id: 'player1', rating: 1200, gamesPlayed: 1 },
        { id: 'player2', rating: 1200, gamesPlayed: 3 },
      ]);
      const before = Date.now();
      expect(await RatingService.retryPendingRatings()).toBe(1);
      const [defer] = mockPrisma.gameRatingJob.updateMany.mock.calls[0];
      expect(defer.where).toEqual({ gameId: 'bad' });
      expect(defer.data.availableAt.getTime()).toBeGreaterThanOrEqual(before + 60000);
      expect(mockPrisma.gameRatingJob.updateMany).toHaveBeenCalledTimes(1);
      expect(mockPrisma.ratingHistory.create).toHaveBeenCalledTimes(2);
    });

    it('should skip processing for unrated games', async () => {
      mockPrisma.game.findUnique.mockResolvedValue({ isRated: false });

      const results = await RatingService.processGameResult('game-123', 'winner-id', [
        'player1',
        'player2',
      ]);

      expect(results).toEqual([]);
      expect(mockPrisma.user.findMany).not.toHaveBeenCalled();
    });

    it('should skip processing if fewer than 2 valid players', async () => {
      const results = await RatingService.processGameResult(
        'game-123',
        'winner-id',
        ['player1'] // Only one player
      );

      expect(results).toEqual([]);
    });

    it('should process 2-player game correctly', async () => {
      mockPrisma.game.findUnique.mockResolvedValue(pendingRating('player1', 2));
      mockPrisma.user.findMany.mockResolvedValue([
        { id: 'player1', rating: 1200, gamesPlayed: 10 },
        { id: 'player2', rating: 1200, gamesPlayed: 10 },
      ]);

      const results = await RatingService.processGameResult(
        'game-123',
        'player1', // player1 wins
        ['player1', 'player2']
      );

      expect(results).toHaveLength(2);

      // Winner should gain rating
      const winner = results.find((r) => r.playerId === 'player1');
      expect(winner?.change).toBeGreaterThan(0);

      // Loser should lose rating
      const loser = results.find((r) => r.playerId === 'player2');
      expect(loser?.change).toBeLessThan(0);

      // Verify transaction was called
      expect(mockPrisma.$transaction).toHaveBeenCalled();
    });

    it('should process draw correctly', async () => {
      mockPrisma.game.findUnique.mockResolvedValue(pendingRating(null, 2));
      mockPrisma.user.findMany.mockResolvedValue([
        { id: 'player1', rating: 1200, gamesPlayed: 10 },
        { id: 'player2', rating: 1200, gamesPlayed: 10 },
      ]);

      const results = await RatingService.processGameResult(
        'game-123',
        null, // Draw - no winner
        ['player1', 'player2']
      );

      expect(results).toHaveLength(2);

      // Both players should have minimal rating change for equal ratings
      results.forEach((result) => {
        expect(result.change).toBe(0);
      });
    });

    it('should use higher K-factor for new players', async () => {
      mockPrisma.game.findUnique.mockResolvedValue(pendingRating('player1', 2));

      // Player1 is new (5 games), Player2 is established (30 games)
      mockPrisma.user.findMany.mockResolvedValue([
        { id: 'player1', rating: 1200, gamesPlayed: 5 },
        { id: 'player2', rating: 1200, gamesPlayed: 30 },
      ]);

      const results = await RatingService.processGameResult(
        'game-123',
        'player1', // New player wins
        ['player1', 'player2']
      );

      // New player should have larger change due to higher K-factor
      const newPlayer = results.find((r) => r.playerId === 'player1');
      const establishedPlayer = results.find((r) => r.playerId === 'player2');

      // New player K=32, established K=16
      // With equal starting ratings, winner gains more with higher K
      expect(Math.abs(newPlayer!.change)).toBeGreaterThan(Math.abs(establishedPlayer!.change));
    });

    it('should handle multiplayer games', async () => {
      mockPrisma.game.findUnique.mockResolvedValue(pendingRating('player1', 3));
      mockPrisma.user.findMany.mockResolvedValue([
        { id: 'player1', rating: 1200, gamesPlayed: 10 },
        { id: 'player2', rating: 1200, gamesPlayed: 10 },
        { id: 'player3', rating: 1200, gamesPlayed: 10 },
      ]);

      const results = await RatingService.processGameResult(
        'game-123',
        'player1', // player1 wins
        ['player1', 'player2', 'player3']
      );

      expect(results).toHaveLength(3);

      // Winner should gain
      const winner = results.find((r) => r.playerId === 'player1');
      expect(winner?.change).toBeGreaterThan(0);

      // Others should lose
      const loser2 = results.find((r) => r.playerId === 'player2');
      const loser3 = results.find((r) => r.playerId === 'player3');
      expect(loser2?.change).toBeLessThan(0);
      expect(loser3?.change).toBeLessThan(0);
    });

    it('should return empty array when database unavailable', async () => {
      mockGetDatabaseClient.mockReturnValue(null);

      const results = await RatingService.processGameResult('game-123', 'winner-id', [
        'player1',
        'player2',
      ]);

      expect(results).toEqual([]);
    });

    it('should filter out null player IDs', async () => {
      mockPrisma.game.findUnique.mockResolvedValue(pendingRating('player1', 2));
      mockPrisma.user.findMany.mockResolvedValue([
        { id: 'player1', rating: 1200, gamesPlayed: 10 },
        { id: 'player2', rating: 1200, gamesPlayed: 10 },
      ]);

      const results = await RatingService.processGameResult('game-123', 'player1', [
        'player1',
        null as any,
        'player2',
        undefined as any,
      ]);

      // Should process only the 2 valid players
      expect(results).toHaveLength(2);
    });
  });

  describe('getPlayerRating', () => {
    it('should return player rating info with rank', async () => {
      mockPrisma.user.findUnique.mockResolvedValue({
        id: 'user-123',
        username: 'testplayer',
        rating: 1350,
        gamesPlayed: 25,
        gamesWon: 15,
        isActive: true,
      });
      mockPrisma.user.count.mockResolvedValue(10); // 10 players with higher rating

      const result = await RatingService.getPlayerRating('user-123');

      expect(result).toEqual({
        userId: 'user-123',
        username: 'testplayer',
        rating: 1350,
        gamesPlayed: 25,
        gamesWon: 15,
        rank: 11, // 10 higher + 1
        isProvisional: false, // 25 games > 20 threshold
      });
    });

    it('should mark rating as provisional for new players', async () => {
      mockPrisma.user.findUnique.mockResolvedValue({
        id: 'user-123',
        username: 'newplayer',
        rating: 1200,
        gamesPlayed: 5,
        gamesWon: 2,
        isActive: true,
      });
      mockPrisma.user.count.mockResolvedValue(0);

      const result = await RatingService.getPlayerRating('user-123');

      expect(result?.isProvisional).toBe(true);
    });

    it('keeps the provisional estimate for an account with no leaderboard entry', async () => {
      mockPrisma.user.findUnique.mockResolvedValue({
        id: 'new',
        username: 'New',
        rating: 1200,
        gamesPlayed: 0,
        gamesWon: 0,
        isActive: true,
      });
      mockPrisma.user.count.mockResolvedValue(2);
      expect(await RatingService.getPlayerRating('new')).toMatchObject({
        rank: 3,
        isProvisional: true,
      });
      expect(mockPrisma.user.count).toHaveBeenCalledWith({
        where: { isActive: true, gamesPlayed: { gt: 0 }, rating: { gt: 1200 } },
      });
    });

    it('should return null for non-existent user', async () => {
      mockPrisma.user.findUnique.mockResolvedValue(null);

      const result = await RatingService.getPlayerRating('non-existent');

      expect(result).toBeNull();
    });

    it('should return null for deactivated/deleted user without querying rank', async () => {
      mockPrisma.user.findUnique.mockResolvedValue({
        id: 'deleted-123',
        username: 'DeletedPlayer_abc',
        rating: 1400,
        gamesPlayed: 15,
        gamesWon: 9,
        isActive: false,
      });

      const result = await RatingService.getPlayerRating('deleted-123');

      expect(result).toBeNull();
      expect(mockPrisma.user.count).not.toHaveBeenCalled();
    });

    it('counts earlier ties among active ranked players for the same position as the leaderboard', async () => {
      mockPrisma.user.findUnique.mockResolvedValue({
        id: 'user-low',
        username: 'activeplayer',
        rating: 1150,
        gamesPlayed: 12,
        gamesWon: 4,
        isActive: true,
      });
      mockPrisma.user.count.mockResolvedValue(3);

      const result = await RatingService.getPlayerRating('user-low');

      expect(result?.rank).toBe(4);
      expect(mockPrisma.user.count).toHaveBeenCalledWith({
        where: {
          isActive: true,
          gamesPlayed: { gt: 0 },
          OR: [{ rating: { gt: 1150 } }, { rating: 1150, id: { lt: 'user-low' } }],
        },
      });
    });

    it('should throw when database unavailable', async () => {
      mockGetDatabaseClient.mockReturnValue(null);

      await expect(RatingService.getPlayerRating('user-123')).rejects.toThrow(
        'Database not available'
      );
    });
  });

  describe('getLeaderboard', () => {
    it('should return leaderboard entries with ranks', async () => {
      mockPrisma.user.findMany.mockResolvedValue([
        { id: 'user1', username: 'player1', rating: 1500, gamesPlayed: 50, gamesWon: 30 },
        { id: 'user2', username: 'player2', rating: 1400, gamesPlayed: 40, gamesWon: 20 },
        { id: 'user3', username: 'player3', rating: 1300, gamesPlayed: 30, gamesWon: 10 },
      ]);

      const result = await RatingService.getLeaderboard(10, 0);

      expect(result).toHaveLength(3);
      expect(result[0]).toEqual({
        userId: 'user1',
        username: 'player1',
        rating: 1500,
        wins: 30,
        losses: 20,
        gamesPlayed: 50,
        winRate: 60,
        rank: 1,
      });
      expect(result[1].rank).toBe(2);
      expect(result[2].rank).toBe(3);
    });

    it('should handle pagination offset for ranks', async () => {
      mockPrisma.user.findMany.mockResolvedValue([
        { id: 'user11', username: 'player11', rating: 1100, gamesPlayed: 20, gamesWon: 8 },
      ]);

      const result = await RatingService.getLeaderboard(10, 10); // Offset of 10

      expect(result[0].rank).toBe(11); // 10 + 0 + 1
    });

    it('should calculate win rate correctly', async () => {
      mockPrisma.user.findMany.mockResolvedValue([
        { id: 'user1', username: 'player1', rating: 1500, gamesPlayed: 100, gamesWon: 33 },
      ]);

      const result = await RatingService.getLeaderboard();

      expect(result[0].winRate).toBe(33); // 33/100 = 33%
    });

    it('should throw when database unavailable', async () => {
      mockGetDatabaseClient.mockReturnValue(null);

      await expect(RatingService.getLeaderboard()).rejects.toThrow('Database not available');
    });
  });

  describe('getLeaderboardCount', () => {
    it('should return total count of ranked players', async () => {
      mockPrisma.user.count.mockResolvedValue(42);

      const count = await RatingService.getLeaderboardCount();

      expect(count).toBe(42);
      expect(mockPrisma.user.count).toHaveBeenCalledWith({
        where: {
          isActive: true,
          gamesPlayed: { gt: 0 },
        },
      });
    });

    it('should throw when database unavailable', async () => {
      mockGetDatabaseClient.mockReturnValue(null);

      await expect(RatingService.getLeaderboardCount()).rejects.toThrow('Database not available');
    });
  });
});
