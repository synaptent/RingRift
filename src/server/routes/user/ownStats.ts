import type { Request } from 'express';
import { GameStatus as PrismaGameStatus } from '@prisma/client';
import type { PrismaClient } from '@prisma/client';
import { withQueryTimeoutStrict } from '../../database/connection';
import { ErrorCodes } from '../../errors';
import { createError } from '../../middleware/errorHandler';
import { winRatePercent } from '../../services/leaderboardPage';
import { RatingService } from '../../services/RatingService';
import { httpLogger } from '../../utils/logger';

/** Statistics, last ten games and rating history that a player sees about themselves. */
export async function ownStats(req: Request, prisma: PrismaClient, userId: string) {
  const userResult = await withQueryTimeoutStrict(
    prisma.user.findUnique({
      where: { id: userId },
      select: {
        rating: true,
        gamesPlayed: true,
        gamesWon: true,
      },
    })
  );

  if (!userResult.success) {
    throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
  }

  const user = userResult.data;
  if (!user) {
    throw createError('User not found', 404, 'USER_NOT_FOUND');
  }

  // Get recent games
  const recentGamesResult = await withQueryTimeoutStrict(
    prisma.game.findMany({
      where: {
        OR: [
          { player1Id: userId },
          { player2Id: userId },
          { player3Id: userId },
          { player4Id: userId },
        ],
        status: { in: [PrismaGameStatus.completed, PrismaGameStatus.finished] },
      },
      orderBy: { endedAt: 'desc' },
      take: 10,
      select: {
        id: true,
        boardType: true,
        status: true,
        winnerId: true,
        endedAt: true,
        player1Id: true,
        player2Id: true,
        player3Id: true,
        player4Id: true,
      },
    })
  );

  if (!recentGamesResult.success) {
    throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
  }

  const recentGames = recentGamesResult.data;

  const gamesLost = Math.max(0, user.gamesPlayed - user.gamesWon);

  // Get rating history from database (last 30 entries); non-critical on failure
  let ratingHistory: Array<{
    date: Date;
    rating: number;
    change: number;
    gameId: string | null;
  }> = [];
  try {
    const { history: ratingHistoryData } = await RatingService.getRatingHistory(userId, 30, 0);
    ratingHistory = ratingHistoryData.map((entry) => ({
      date: entry.timestamp,
      rating: entry.newRating,
      change: entry.change,
      gameId: entry.gameId,
    }));
  } catch (historyError) {
    httpLogger.warn(req, 'Rating history unavailable for user stats', {
      userId,
      error: historyError instanceof Error ? historyError.message : String(historyError),
    });
  }

  // If no history yet, include current rating as starting point
  if (ratingHistory.length === 0) {
    ratingHistory.push({ date: new Date(), rating: user.rating, change: 0, gameId: null });
  }

  return {
    rating: user.rating,
    gamesPlayed: user.gamesPlayed,
    gamesWon: user.gamesWon,
    gamesLost,
    winRate: winRatePercent(user),
    recentGames,
    ratingHistory,
  };
}
