/**
 * RED -> GREEN parity & robustness tests for Wave 27 server services:
 * - src/server/services/RatingService.ts
 * - src/server/services/ratingEligibility.ts
 * - src/server/services/replayMetadata.ts
 * - src/server/services/GamePersistenceService.ts
 */

import { RatingService } from '../../src/server/services/RatingService';
import { ratedParticipants } from '../../src/server/services/ratingEligibility';
import { replayOpponents } from '../../src/server/services/replayMetadata';
import { GamePersistenceService } from '../../src/server/services/GamePersistenceService';
import { getDatabaseClient } from '../../src/server/database/connection';
import type { Move as PrismaMove } from '@prisma/client';
import type { GameResult } from '../../src/shared/types/game';

jest.mock('../../src/server/database/connection');
jest.mock('../../src/server/utils/logger');

describe('Wave 27: RatingService, ratingEligibility, replayMetadata, GamePersistenceService', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  describe('RatingService', () => {
    it('does not produce NaN for 1-player arrays or duplicate player IDs in calculateMultiplayerRatings', () => {
      const single = RatingService.calculateMultiplayerRatings([
        { id: 'p1', rating: 1200, rank: 1, gamesPlayed: 5 },
      ]);
      expect(single.get('p1')).toBe(1200);
      expect(Number.isFinite(single.get('p1'))).toBe(true);

      // Duplicate IDs only have 0 opponents -> must stay finite and unchanged
      const dupes = RatingService.calculateMultiplayerRatings([
        { id: 'p1', rating: 1300, rank: 1, gamesPlayed: 5 },
        { id: 'p1', rating: 1300, rank: 2, gamesPlayed: 5 },
      ]);
      expect(dupes.get('p1')).toBe(1300);
    });

    it('rejects non-finite Elo inputs in calculateExpectedScore and calculateNewRating', () => {
      expect(() => RatingService.calculateExpectedScore(Number.NaN, 1200)).toThrow(RangeError);
      expect(() => RatingService.calculateExpectedScore(1200, Number.POSITIVE_INFINITY)).toThrow(
        RangeError
      );
      expect(() => RatingService.calculateNewRating(1200, Number.NaN, 1, 32)).toThrow(RangeError);
      expect(() => RatingService.calculateNewRating(1200, 0.5, Number.NaN, 32)).toThrow(RangeError);
      expect(() => RatingService.calculateNewRating(1200, 0.5, 1, Number.NaN)).toThrow(RangeError);
    });

    it('clamps negative losses / >100% winRate and rejects invalid pagination in getLeaderboard/getRatingHistory', async () => {
      const mockDb = {
        user: {
          findMany: jest
            .fn()
            .mockResolvedValue([
              { id: 'u1', username: 'alice', rating: 1500, gamesPlayed: 3, gamesWon: 5 },
            ]),
        },
        ratingHistory: {
          findMany: jest.fn().mockResolvedValue([]),
          count: jest.fn().mockResolvedValue(0),
        },
      };
      (getDatabaseClient as jest.Mock).mockReturnValue(mockDb);

      const board = await RatingService.getLeaderboard(10, 0);
      expect(board[0].losses).toBe(0);
      expect(board[0].winRate).toBeLessThanOrEqual(100);

      await expect(RatingService.getLeaderboard(-1, 0)).rejects.toThrow(RangeError);
      await expect(RatingService.getLeaderboard(10, -2)).rejects.toThrow(RangeError);
      await expect(RatingService.getLeaderboard(1.5, 0)).rejects.toThrow(RangeError);
      await expect(RatingService.getRatingHistory('u1', -1, 0)).rejects.toThrow(RangeError);
      await expect(RatingService.getRatingHistory('u1', 10, -1)).rejects.toThrow(RangeError);
    });

    it('deduplicates playerIds before checking minimum player count in processGameResult', async () => {
      const result = await RatingService.processGameResult('g1', 'p1', ['p1', 'p1']);
      expect(result).toEqual([]);
      expect(getDatabaseClient).not.toHaveBeenCalled();
    });
  });

  describe('ratingEligibility', () => {
    const seats = {
      isRated: true,
      maxPlayers: 2,
      player1Id: 'a',
      player2Id: 'b',
      player3Id: null,
      player4Id: null,
    };

    it('rejects inconsistent outcomes and local AI opponents while keeping rated abandonments with a legitimate winner eligible', () => {
      expect(
        ratedParticipants(seats, 'a', {}, { reason: 'draw', winner: 1 } as Pick<
          GameResult,
          'reason' | 'winner'
        >)
      ).toBeUndefined();
      // A rated walk-out with an awarded legitimate winner must still update ratings
      expect(
        ratedParticipants(seats, 'a', {}, { reason: 'abandonment', winner: 1 } as Pick<
          GameResult,
          'reason' | 'winner'
        >)
      ).toEqual(['a', 'b']);
      // Inconsistent abandonment outcomes must be rejected:
      // 1) winnerless abandonment (null winnerId)
      expect(
        ratedParticipants(seats, null, {}, { reason: 'abandonment' } as Pick<
          GameResult,
          'reason' | 'winner'
        >)
      ).toBeUndefined();
      // 2) non-null winnerId with missing or out-of-range result.winner seat
      expect(
        ratedParticipants(seats, 'a', {}, { reason: 'abandonment' } as Pick<
          GameResult,
          'reason' | 'winner'
        >)
      ).toBeUndefined();
      expect(
        ratedParticipants(seats, 'a', {}, { reason: 'abandonment', winner: 3 } as Pick<
          GameResult,
          'reason' | 'winner'
        >)
      ).toBeUndefined();
      // 3) winnerId disagrees with finalState player at result.winner seat
      const mismatchedFinalState = {
        isRated: true,
        players: [
          { id: 'a', playerNumber: 1, type: 'human' },
          { id: 'b', playerNumber: 2, type: 'human' },
        ],
      } as unknown as Parameters<typeof ratedParticipants>[4];
      expect(
        ratedParticipants(
          seats,
          'a',
          {},
          { reason: 'abandonment', winner: 2 } as Pick<GameResult, 'reason' | 'winner'>,
          mismatchedFinalState
        )
      ).toBeUndefined();
      expect(
        ratedParticipants(seats, 'a', { aiOpponents: { count: 0 }, _localOpponents: ['ai-g-2'] })
      ).toBeUndefined();
    });
  });

  describe('replayMetadata', () => {
    it('guards non-array difficulty/aiTypes and invalid maxPlayers in replayOpponents', () => {
      // Non-array string aiTypes / difficulty must not index single characters!
      const projected = replayOpponents(
        {
          id: 'g1',
          maxPlayers: 2,
          gameState: {
            aiOpponents: {
              count: 1,
              difficulty: '5' as unknown as number[],
              aiTypes: 'mcts' as unknown as string[],
              aiType: 'mcts',
            },
          },
        },
        0
      );
      expect(projected).toHaveLength(1);
      expect(projected[0].aiDifficulty).toBeUndefined();
      expect(projected[0].aiType).toBe('mcts');

      // Invalid maxPlayers (NaN / 0) must throw instead of emitting playerNumber: NaN
      expect(() =>
        replayOpponents(
          { id: 'g1', maxPlayers: Number.NaN, gameState: { aiOpponents: { count: 1 } } },
          0
        )
      ).toThrow('Invalid saved opponent count');
    });
  });

  describe('GamePersistenceService', () => {
    it('initializes omitted optional board maps as empty Maps in deserializeGameState', () => {
      const minimalJson = JSON.stringify({
        id: 'g-min',
        boardType: 'square8',
        numPlayers: 2,
        currentPlayer: 1,
        currentPhase: 'ring_placement',
        turnNumber: 1,
        gameStatus: 'active',
        board: { type: 'square8' },
        players: [],
      });
      const state = GamePersistenceService.deserializeGameState(minimalJson);
      expect(state.board.stacks).toBeInstanceOf(Map);
      expect(state.board.markers).toBeInstanceOf(Map);
      expect(state.board.collapsedSpaces).toBeInstanceOf(Map);
      expect(state.board.territories).toBeInstanceOf(Map);
    });

    it('handles empty-string moveData/position gracefully in deserializeMove', () => {
      const dbMove = {
        id: 'm1',
        gameId: 'g1',
        playerId: 'p1',
        moveNumber: 1,
        moveType: 'no_line_action',
        position: '',
        moveData: '',
        timestamp: new Date(1000),
      } as unknown as PrismaMove;

      const move = GamePersistenceService.deserializeMove(dbMove);
      expect(move.type).toBe('no_line_action');
      expect(move.to).toEqual({ x: 0, y: 0 });
    });
  });
});
