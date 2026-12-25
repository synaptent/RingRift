import { serializableWrite } from '../database/serializableWrite';
import type { GameResult } from '../../shared/types/game';
import { readGameSnapshot } from './replayMetadata';
import { ratedParticipants, ratingSeats, seatPlaces } from './ratingEligibility';
import { RATING_CONSTANTS } from '../../shared/types/user';
import { getDatabaseClient } from '../database/connection';
import { logger } from '../utils/logger';

/**
 * Leaderboard entry returned by getLeaderboard()
 */
export interface LeaderboardEntry {
  userId: string;
  username: string;
  rating: number;
  wins: number;
  losses: number;
  gamesPlayed: number;
  winRate: number;
  rank: number;
}

/**
 * Player rating info returned by getPlayerRating()
 */
export interface PlayerRatingInfo {
  userId: string;
  username: string;
  rating: number;
  gamesPlayed: number;
  gamesWon: number;
  rank: number;
  isProvisional: boolean;
}

/**
 * Result of processing a game rating update
 */
export interface RatingUpdateResult {
  playerId: string;
  oldRating: number;
  newRating: number;
  change: number;
}

/**
 * Service for calculating and managing player Elo ratings.
 *
 * The Elo rating system is used to calculate relative skill levels.
 * Key concepts:
 * - Expected score: probability of winning based on rating difference
 * - K-factor: determines sensitivity of rating changes (higher = more volatile)
 * - Provisional period: new players have higher K-factor for faster calibration
 *
 * Formula: newRating = oldRating + K * (actualScore - expectedScore)
 * Expected score: 1 / (1 + 10^((opponentRating - playerRating) / 400))
 */
export class RatingService {
  /**
   * Get K-factor based on player's experience.
   * New players (< PROVISIONAL_GAMES) get higher K-factor for faster calibration.
   * Established players get standard K-factor for more stable ratings.
   *
   * @param gamesPlayed Number of rated games the player has completed
   * @returns K-factor to use for rating calculation
   */
  static getKFactor(gamesPlayed: number): number {
    if (gamesPlayed < RATING_CONSTANTS.PROVISIONAL_GAMES) {
      // Higher K-factor for new players - faster rating adjustment
      return RATING_CONSTANTS.K_FACTOR; // 32
    }
    // Lower K-factor for established players - more stable ratings
    return RATING_CONSTANTS.K_FACTOR / 2; // 16
  }

  /**
   * Calculate expected score based on rating difference.
   * Formula: 1 / (1 + 10^((Rb - Ra) / 400))
   *
   * @param playerRating Rating of the player
   * @param opponentRating Rating of the opponent
   * @returns Expected score (probability of winning) between 0 and 1
   */
  static calculateExpectedScore(playerRating: number, opponentRating: number): number {
    if (!Number.isFinite(playerRating) || !Number.isFinite(opponentRating)) {
      throw new RangeError('Ratings must be finite numbers');
    }
    return 1 / (1 + Math.pow(10, (opponentRating - playerRating) / 400));
  }

  /**
   * Alias for calculateExpectedScore (for backward compatibility)
   */
  static getExpectedScore(ratingA: number, ratingB: number): number {
    return this.calculateExpectedScore(ratingA, ratingB);
  }

  /**
   * Calculate new rating after a game.
   *
   * @param currentRating Player's current rating
   * @param expectedScore Expected score (from calculateExpectedScore)
   * @param actualScore Actual result: 1.0 = win, 0.5 = draw, 0.0 = loss
   * @param kFactor K-factor for rating adjustment (default based on experience)
   * @returns The new rating, clamped to min/max bounds
   */
  static calculateNewRating(
    currentRating: number,
    expectedScore: number,
    actualScore: number,
    kFactor: number = RATING_CONSTANTS.K_FACTOR
  ): number {
    if (
      !Number.isFinite(currentRating) ||
      !Number.isFinite(expectedScore) ||
      !Number.isFinite(actualScore) ||
      !Number.isFinite(kFactor)
    ) {
      throw new RangeError('Elo calculation inputs must be finite numbers');
    }
    const ratingChange = Math.round(kFactor * (actualScore - expectedScore));
    let newRating = currentRating + ratingChange;

    // Clamp rating within bounds
    newRating = Math.max(
      RATING_CONSTANTS.MIN_RATING,
      Math.min(RATING_CONSTANTS.MAX_RATING, newRating)
    );

    return newRating;
  }

  /**
   * Calculate rating using player and opponent ratings directly.
   * Convenience method that combines expected score calculation and rating update.
   *
   * @param playerRating Current rating of the player
   * @param opponentRating Current rating of the opponent
   * @param actualScore Actual result: 1.0 = win, 0.5 = draw, 0.0 = loss
   * @param kFactor K-factor for rating adjustment
   * @returns The new rating for the player
   */
  static calculateRatingFromMatch(
    playerRating: number,
    opponentRating: number,
    actualScore: number,
    kFactor: number = RATING_CONSTANTS.K_FACTOR
  ): number {
    const expectedScore = this.calculateExpectedScore(playerRating, opponentRating);
    return this.calculateNewRating(playerRating, expectedScore, actualScore, kFactor);
  }

  /**
   * Calculate rating changes for a multiplayer game (e.g. 3 or 4 players).
   * Treats the game as a set of pairwise matches against all opponents.
   *
   * @param players Array of players with their id, rating, and final rank (1 = winner)
   * @returns Map of player IDs to new ratings
   */
  static calculateMultiplayerRatings(
    players: { id: string; rating: number; rank: number; gamesPlayed?: number }[]
  ): Map<string, number> {
    const newRatings = new Map<string, number>();

    for (const player of players) {
      if (!Number.isFinite(player.rating) || !Number.isFinite(player.rank)) {
        throw new RangeError('Player rating and rank must be finite numbers');
      }
      let totalExpectedScore = 0;
      let totalActualScore = 0;
      let opponentCount = 0;

      for (const opponent of players) {
        if (player.id === opponent.id) continue;
        opponentCount++;

        // Calculate expected score against this opponent
        totalExpectedScore += this.calculateExpectedScore(player.rating, opponent.rating);

        // Calculate actual score based on rank (lower rank is better)
        if (player.rank < opponent.rank) {
          totalActualScore += 1; // Win
        } else if (player.rank === opponent.rank) {
          totalActualScore += 0.5; // Draw
        }
        // Loss = 0, no addition needed
      }

      const ratingChange =
        opponentCount > 0
          ? Math.round(
              (this.getKFactor(player.gamesPlayed ?? 0) / opponentCount) *
                (totalActualScore - totalExpectedScore)
            )
          : 0;
      let newRating = player.rating + ratingChange;

      newRating = Math.max(
        RATING_CONSTANTS.MIN_RATING,
        Math.min(RATING_CONSTANTS.MAX_RATING, newRating)
      );

      newRatings.set(player.id, newRating);
    }

    return newRatings;
  }

  /**
   * Process a completed game and update player ratings in the database.
   *
   * @param gameId ID of the completed game
   * @param winnerId ID of the winner, or null for a draw
   * @param playerIds Array of all player IDs in the game
   * @returns Array of rating update results
   */
  static async processGameResult(
    gameId: string,
    winnerId: string | null,
    playerIds: string[]
  ): Promise<RatingUpdateResult[]> {
    const validPlayerIds = Array.from(new Set(playerIds.filter(Boolean)));
    if (validPlayerIds.length < 2) {
      logger.warn('Not enough players for rating update', {
        gameId,
        playerCount: validPlayerIds.length,
      });
      return [];
    }
    return this.consumeJob(gameId, { winnerId, playerIds: validPlayerIds });
  }

  /** Retry one bounded batch on startup and periodically. A broken record
   * must not monopolise the front of the queue. Multiple hosts may race. */
  static async retryPendingRatings(): Promise<number> {
    const db = getDatabaseClient();
    if (!db) return 0;
    const jobs = await db.gameRatingJob.findMany({
      where: { availableAt: { lte: new Date() } },
      orderBy: [{ availableAt: 'asc' }, { gameId: 'asc' }],
      take: 25,
      select: { gameId: true },
    });
    let count = 0;
    for (const { gameId } of jobs) {
      try {
        if ((await this.consumeJob(gameId)).length) {
          count++;
          continue;
        }
      } catch (error) {
        logger.error('Pending rating attempt failed', {
          gameId,
          error: error instanceof Error ? error.message : String(error),
        });
      }
      // No-op if another host already committed this game.
      try {
        await db.gameRatingJob.updateMany({
          where: { gameId },
          data: { availableAt: new Date(Date.now() + 60000) },
        });
      } catch (error) {
        logger.error('Failed to postpone pending rating job', {
          gameId,
          error: error instanceof Error ? error.message : String(error),
        });
      }
    }
    return count;
  }

  private static async consumeJob(
    gameId: string,
    expected?: { winnerId: string | null; playerIds: string[] }
  ): Promise<RatingUpdateResult[]> {
    const db = getDatabaseClient();
    if (!db) {
      logger.warn('Database not available for rating update', { gameId });
      return [];
    }
    try {
      return await serializableWrite(db, async (tx) => {
        const game = await tx.game.findUnique({
          where: { id: gameId },
          select: {
            ...ratingSeats,
            status: true,
            winnerId: true,
            gameState: true,
            ratingJob: { select: { gameId: true } },
          },
        });
        if (!game?.isRated) {
          logger.info('Skipping rating update for unrated game', { gameId });
          return [];
        }
        if (game.status !== 'completed' || !game.ratingJob) return [];
        const { winnerId } = game;
        const snapshot = readGameSnapshot(game.gameState);
        const ids = ratedParticipants(
          game,
          winnerId,
          snapshot,
          snapshot.result as GameResult | undefined
        );
        if (
          !ids ||
          (expected &&
            (expected.winnerId !== winnerId ||
              expected.playerIds.length !== ids.length ||
              !ids.every((id) => expected.playerIds.includes(id))))
        ) {
          logger.error('Invalid rating roster or outcome', { gameId });
          return [];
        }
        const places = seatPlaces(ids, winnerId, snapshot.result as GameResult | undefined);
        if (places === null) {
          logger.error('Saved places disagree with the roster or winner', { gameId });
          return [];
        }
        if (await tx.ratingHistory.count({ where: { gameId } })) {
          logger.error('Unexpected pre-existing history on pending rating', { gameId });
          return [];
        }
        const players = await tx.user.findMany({
          where: { id: { in: ids } },
          select: { id: true, rating: true, gamesPlayed: true },
          orderBy: { id: 'asc' },
        });
        if (players.length !== ids.length) {
          logger.warn('Some players not found for rating update', {
            gameId,
            expected: ids.length,
            found: players.length,
          });
          logger.error('Players not found for rating update', { gameId });
          return [];
        }
        // Claim and write in the same serializable transaction. If any
        // write fails the job remains visible, with no partial counters.
        const claim = await tx.gameRatingJob.deleteMany({ where: { gameId } });
        if (claim.count !== 1) return [];
        // With two players the pairwise Elo sum contains one opponent
        // and divides K by one, exactly the direct formula.
        const next = this.calculateMultiplayerRatings(
          players.map((player) => ({
            ...player,
            // Without saved places, everyone but the winner shares second.
            rank: places?.get(player.id) ?? (player.id === winnerId ? 1 : 2),
          }))
        );
        const results: RatingUpdateResult[] = [];
        for (const player of players) {
          const newRating = next.get(player.id) ?? player.rating;
          const change = newRating - player.rating;
          await tx.user.update({
            where: { id: player.id },
            data: {
              rating: newRating,
              gamesPlayed: { increment: 1 },
              ...(winnerId === player.id && { gamesWon: { increment: 1 } }),
            },
          });
          await tx.ratingHistory.create({
            data: {
              gameId,
              userId: player.id,
              oldRating: player.rating,
              newRating,
              change,
            },
          });
          results.push({ playerId: player.id, oldRating: player.rating, newRating, change });
        }
        return results.sort((a, b) => ids.indexOf(a.playerId) - ids.indexOf(b.playerId));
      });
    } catch (error) {
      logger.error('Failed to process game result for ratings', {
        gameId,
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }

  /**
   * Get a player's current rating and rank.
   *
   * @param userId ID of the user
   * @returns Player rating info including rank, or null if user not found
   */
  static async getPlayerRating(userId: string): Promise<PlayerRatingInfo | null> {
    const prisma = getDatabaseClient();
    if (!prisma) {
      throw new Error('Database not available');
    }

    try {
      const user = await prisma.user.findUnique({
        where: { id: userId },
        select: {
          id: true,
          username: true,
          rating: true,
          gamesPlayed: true,
          gamesWon: true,
          isActive: true,
        },
      });

      if (!user || !user.isActive) {
        return null;
      }

      // Calculate rank (number of active ranked players with higher rating + 1)
      const higherRatedCount = await prisma.user.count({
        where: {
          isActive: true,
          gamesPlayed: { gt: 0 },
          rating: { gt: user.rating },
        },
      });

      return {
        userId: user.id,
        username: user.username,
        rating: user.rating,
        gamesPlayed: user.gamesPlayed,
        gamesWon: user.gamesWon,
        rank: higherRatedCount + 1,
        isProvisional: user.gamesPlayed < RATING_CONSTANTS.PROVISIONAL_GAMES,
      };
    } catch (error) {
      logger.error('Failed to get player rating', {
        userId,
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }

  /**
   * Get the leaderboard of top players.
   *
   * @param limit Maximum number of players to return (default 50)
   * @param offset Offset for pagination (default 0)
   * @returns Array of leaderboard entries sorted by rating
   */
  static async getLeaderboard(limit: number = 50, offset: number = 0): Promise<LeaderboardEntry[]> {
    if (!Number.isInteger(limit) || limit < 0 || !Number.isInteger(offset) || offset < 0) {
      throw new RangeError('Leaderboard limit and offset must be non-negative integers');
    }
    const prisma = getDatabaseClient();
    if (!prisma) {
      throw new Error('Database not available');
    }

    try {
      const users = await prisma.user.findMany({
        where: {
          isActive: true,
          gamesPlayed: { gt: 0 },
        },
        select: {
          id: true,
          username: true,
          rating: true,
          gamesPlayed: true,
          gamesWon: true,
        },
        orderBy: [{ rating: 'desc' }, { id: 'asc' }],
        take: limit,
        skip: offset,
      });

      return users.map((user, index) => ({
        userId: user.id,
        username: user.username,
        rating: user.rating,
        wins: user.gamesWon,
        losses: Math.max(0, user.gamesPlayed - user.gamesWon),
        gamesPlayed: user.gamesPlayed,
        winRate:
          user.gamesPlayed > 0
            ? Math.min(
                100,
                Math.max(0, Math.round((user.gamesWon / user.gamesPlayed) * 10000) / 100)
              )
            : 0,
        rank: offset + index + 1,
      }));
    } catch (error) {
      logger.error('Failed to get leaderboard', {
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }

  /**
   * Get total count of ranked players (for pagination).
   *
   * @returns Total number of active players with at least one game
   */
  static async getLeaderboardCount(): Promise<number> {
    const prisma = getDatabaseClient();
    if (!prisma) {
      throw new Error('Database not available');
    }

    try {
      return await prisma.user.count({
        where: {
          isActive: true,
          gamesPlayed: { gt: 0 },
        },
      });
    } catch (error) {
      logger.error('Failed to get leaderboard count', {
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }

  /**
   * Get rating history for a player.
   *
   * @param userId ID of the user
   * @param limit Maximum number of entries to return (default 30)
   * @param offset Offset for pagination (default 0)
   * @returns Rating history entries and total count
   */
  static async getRatingHistory(
    userId: string,
    limit: number = 30,
    offset: number = 0
  ): Promise<{
    history: Array<{
      id: string;
      gameId: string | null;
      oldRating: number;
      newRating: number;
      change: number;
      timestamp: Date;
    }>;
    total: number;
  }> {
    if (!Number.isInteger(limit) || limit < 0 || !Number.isInteger(offset) || offset < 0) {
      throw new RangeError('Rating history limit and offset must be non-negative integers');
    }
    const prisma = getDatabaseClient();
    if (!prisma) {
      throw new Error('Database not available');
    }

    try {
      const [history, total] = await Promise.all([
        prisma.ratingHistory.findMany({
          where: { userId },
          orderBy: [{ timestamp: 'desc' }, { id: 'desc' }],
          take: limit,
          skip: offset,
          select: {
            id: true,
            gameId: true,
            oldRating: true,
            newRating: true,
            change: true,
            timestamp: true,
          },
        }),
        prisma.ratingHistory.count({ where: { userId } }),
      ]);

      return { history, total };
    } catch (error) {
      logger.error('Failed to get rating history', {
        userId,
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }
}

export default RatingService;
