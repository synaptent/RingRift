import type { Request } from 'express';
import type { PrismaClient } from '@prisma/client';
import { withQueryTimeoutStrict } from '../../database/connection';
import { ErrorCodes } from '../../errors';
import { createError } from '../../middleware/errorHandler';
import { winRatePercent } from '../../services/leaderboardPage';
import { readGameSnapshot, replayMetadata } from '../../services/replayMetadata';
import { getDisplayUsername } from '../../utils/deletedUsers';
import { httpLogger } from '../../utils/logger';

/** Stored outcomes that always have a winner, so a null winnerId means an AI won. */
const OUTCOMES_WITH_A_WINNER: ReadonlySet<string> = new Set([
  'ring_elimination',
  'territory_control',
  'last_player_standing',
  'timeout',
  'resignation',
]);

/** Everything stored about a player, for the download of their own data. */
export async function userDataExport(req: Request, prisma: PrismaClient, userId: string) {
  // Limit games exported to prevent excessive load
  const MAX_EXPORT_GAMES = 1000;
  const MAX_MOVES_PER_GAME = 500;

  // Fetch user profile data (excluding sensitive fields)
  const userResult = await withQueryTimeoutStrict(
    prisma.user.findUnique({
      where: { id: userId },
      select: {
        id: true,
        email: true,
        username: true,
        role: true,
        rating: true,
        gamesPlayed: true,
        gamesWon: true,
        createdAt: true,
        lastLoginAt: true,
        emailVerified: true,
        isActive: true,
        updatedAt: true,
        // Note: We intentionally exclude:
        // - passwordHash (security)
        // - tokenVersion (internal)
        // - verificationToken, passwordResetToken (security)
        // - deletedAt (internal)
      },
    })
  );

  if (!userResult.success) {
    throw createError('Export query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
  }

  const user = userResult.data;
  if (!user) {
    throw createError('User not found', 404, 'USER_NOT_FOUND');
  }

  // Fetch games where user participated (limited to prevent excessive load)
  const gamesResult = await withQueryTimeoutStrict(
    prisma.game.findMany({
      where: {
        OR: [
          { player1Id: userId },
          { player2Id: userId },
          { player3Id: userId },
          { player4Id: userId },
        ],
      },
      select: {
        id: true,
        createdAt: true,
        startedAt: true,
        endedAt: true,
        status: true,
        outcome: true,
        winnerId: true,
        boardType: true,
        maxPlayers: true,
        isRated: true,
        player1Id: true,
        player2Id: true,
        player3Id: true,
        player4Id: true,
        player1: { select: { id: true, username: true } },
        player2: { select: { id: true, username: true } },
        player3: { select: { id: true, username: true } },
        player4: { select: { id: true, username: true } },
        moves: {
          select: {
            moveNumber: true,
            moveType: true,
            timestamp: true,
            playerId: true,
            position: true,
          },
          orderBy: { moveNumber: 'asc' },
          take: MAX_MOVES_PER_GAME,
        },
      },
      orderBy: { createdAt: 'desc' },
      take: MAX_EXPORT_GAMES,
    })
  );

  if (!gamesResult.success) {
    throw createError('Export query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
  }

  const games = gamesResult.data;
  const wasGamesTruncated = games.length >= MAX_EXPORT_GAMES;

  // A tiebreak win can be filed under draw and an AI has no winnerId.
  // Older games may record the winning seat only in the final position.
  const isUnclearResult = (game: (typeof games)[number]) =>
    (game.status === 'completed' || game.status === 'finished') &&
    game.winnerId == null &&
    !(game.outcome != null && OUTCOMES_WITH_A_WINNER.has(game.outcome));
  const unclearIds = games.filter(isUnclearResult).map((game) => game.id);
  const savedOutcomes = new Map<string, 'loss' | 'abandoned'>();
  const exportSnapshot = (raw: unknown, gameId: string) => {
    try {
      return readGameSnapshot(raw);
    } catch {
      // A malformed copy should not hide a result in the other one.
      httpLogger.warn(req, 'Exported game snapshot unavailable', { gameId });
      return {};
    }
  };
  // Bound the number of large saved positions loaded at once.
  const batchSize = 20;
  for (let start = 0; start < unclearIds.length; start += batchSize) {
    const savedResult = await withQueryTimeoutStrict(
      prisma.game.findMany({
        where: { id: { in: unclearIds.slice(start, start + batchSize) } },
        select: {
          id: true,
          status: true,
          outcome: true,
          maxPlayers: true,
          gameState: true,
          finalState: true,
        },
      })
    );
    if (!savedResult.success) {
      throw createError('Export query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }
    for (const { id, gameState, finalState, ...saved } of savedResult.data) {
      try {
        const metadata = replayMetadata({
          ...saved,
          gameState: exportSnapshot(gameState, id),
          finalState: exportSnapshot(finalState, id),
        });
        if ('result' in metadata) {
          if (metadata.result.winner != null) savedOutcomes.set(id, 'loss');
          else if (metadata.result.reason === 'abandonment') savedOutcomes.set(id, 'abandoned');
        }
      } catch {
        httpLogger.warn(req, 'Exported game result unavailable', { gameId: id });
      }
    }
  }

  // Transform games to user-friendly format
  const formattedGames = games.map((game) => {
    // Determine user's result in this game
    let result: 'win' | 'loss' | 'draw' | 'in_progress' | 'abandoned' = 'in_progress';
    if (game.status === 'completed' || game.status === 'finished') {
      if (game.winnerId === userId) {
        result = 'win';
      } else if (!isUnclearResult(game)) {
        result = 'loss';
      } else {
        result = savedOutcomes.get(game.id) ?? 'draw';
      }
    } else if (game.status === 'abandoned' || game.status === 'cancelled') {
      result = 'abandoned';
    }

    // Find opponent(s) - get usernames of other players
    const playerSlots = [
      { id: game.player1Id, user: game.player1 },
      { id: game.player2Id, user: game.player2 },
      { id: game.player3Id, user: game.player3 },
      { id: game.player4Id, user: game.player4 },
    ];

    const opponents = playerSlots
      .filter((slot) => slot.id && slot.id !== userId)
      .map((slot) => getDisplayUsername(slot.user?.username));

    // Format moves with user context
    const formattedMoves = game.moves.map((move) => ({
      moveNumber: move.moveNumber,
      moveType: move.moveType,
      timestamp: move.timestamp,
      isUserMove: move.playerId === userId,
    }));

    return {
      id: game.id,
      createdAt: game.createdAt,
      startedAt: game.startedAt,
      completedAt: game.endedAt,
      status: game.status,
      result,
      boardType: game.boardType,
      isRated: game.isRated,
      opponent: opponents.length === 1 ? opponents[0] : opponents.length > 0 ? opponents : null,
      moves: formattedMoves,
    };
  });

  // Calculate statistics (clamped to valid bounds)
  const losses = Math.max(0, user.gamesPlayed - user.gamesWon);

  // Build export data structure
  return {
    exportedAt: new Date().toISOString(),
    exportFormat: '1.0',
    profile: {
      id: user.id,
      username: user.username,
      email: user.email,
      createdAt: user.createdAt,
      emailVerified: user.emailVerified,
      role: user.role,
      isActive: user.isActive,
      lastLoginAt: user.lastLoginAt,
      updatedAt: user.updatedAt,
    },
    statistics: {
      rating: user.rating,
      gamesPlayed: user.gamesPlayed,
      wins: user.gamesWon,
      losses,
      winRate: winRatePercent(user),
    },
    games: formattedGames,
    preferences: {}, // Placeholder for future preferences storage
    exportLimits: {
      maxGames: MAX_EXPORT_GAMES,
      maxMovesPerGame: MAX_MOVES_PER_GAME,
      wasGamesTruncated,
      gamesExported: formattedGames.length,
      totalGamesPlayed: user.gamesPlayed,
    },
  };
}
