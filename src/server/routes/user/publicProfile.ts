import type { Request } from 'express';
import { GameStatus as PrismaGameStatus } from '@prisma/client';
import type { PrismaClient } from '@prisma/client';
import { withQueryTimeoutStrict } from '../../database/connection';
import { ErrorCodes } from '../../errors';
import { createError } from '../../middleware/errorHandler';
import { winRatePercent } from '../../services/leaderboardPage';
import { RatingService } from '../../services/RatingService';
import { replayMetadata } from '../../services/replayMetadata';
import { withDisplayNames } from '../../utils/deletedUsers';
import { httpLogger } from '../../utils/logger';

/** What anyone may see about a player: rating, record and the last ten games open to spectators. */
export async function publicProfile(req: Request, prisma: PrismaClient, userId: string) {
  const userResult = await withQueryTimeoutStrict(
    prisma.user.findUnique({
      where: { id: userId, isActive: true },
      select: {
        id: true,
        username: true,
        rating: true,
        gamesPlayed: true,
        gamesWon: true,
        createdAt: true,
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

  // Recent completed games (public info only)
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
        allowSpectators: true,
      },
      orderBy: { endedAt: 'desc' },
      take: 10,
      select: {
        id: true,
        boardType: true,
        winnerId: true,
        // Only the winner and the way a game ended leave this handler.
        gameState: true,
        finalState: true,
        outcome: true,
        endedAt: true,
        maxPlayers: true,
        player1: { select: { id: true, username: true } },
        player2: { select: { id: true, username: true } },
        player3: { select: { id: true, username: true } },
        player4: { select: { id: true, username: true } },
      },
    })
  ).catch(() => {
    httpLogger.warn(req, 'Public recent games unavailable');
    return { success: false } as const;
  });
  if (recentGamesResult.success) {
    recentGamesResult.data = recentGamesResult.data.map(withDisplayNames);
  }

  // Rating history (last 30 entries)
  let ratingHistory: Array<{ date: Date; rating: number; change: number }> = [];
  try {
    const { history } = await RatingService.getRatingHistory(userId, 30, 0);
    ratingHistory = history.map((entry) => ({
      date: entry.timestamp,
      rating: entry.newRating,
      change: entry.change,
    }));
  } catch {
    // Rating history unavailable - not critical
  }

  if (ratingHistory.length === 0) {
    ratingHistory.push({ date: user.createdAt, rating: user.rating, change: 0 });
  }

  return {
    user: {
      id: user.id,
      username: user.username,
      rating: user.rating,
      gamesPlayed: user.gamesPlayed,
      gamesWon: user.gamesWon,
      winRate: winRatePercent(user),
      isProvisional: user.gamesPlayed < 20,
      memberSince: user.createdAt,
    },
    recentGamesAvailable: recentGamesResult.success,
    recentGames: recentGamesResult.success
      ? recentGamesResult.data.map(({ gameState, finalState, outcome, ...publicFields }) => {
          // An unreadable snapshot cannot erase the rest of a public profile.
          // The winning account, if recorded, is independent of the final seat.
          try {
            const metadata = replayMetadata({
              gameState,
              finalState,
              outcome,
              status: 'completed',
              maxPlayers: publicFields.maxPlayers,
            });
            if ('result' in metadata) {
              const { winner, reason } = metadata.result;
              if (winner != null) return { ...publicFields, winnerSeat: winner };
              if (reason === 'draw' || reason === 'game_completed') return publicFields;
              // Nobody won, but it was not a draw either.
              if (reason === 'abandonment' && !publicFields.winnerId)
                return { ...publicFields, resultReason: reason };
            }
          } catch {
            httpLogger.warn(req, 'Public game result unavailable', { gameId: publicFields.id });
          }
          return publicFields.winnerId
            ? publicFields
            : { ...publicFields, outcomeAvailable: false };
        })
      : [],
    ratingHistory,
  };
}
