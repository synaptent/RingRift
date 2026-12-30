import { readGameSnapshot, replayMetadata } from '../../services/replayMetadata';
import { Router, Response } from 'express';
import { Prisma, GameStatus as PrismaGameStatus } from '@prisma/client';
import { getDatabaseClient, withQueryTimeoutStrict } from '../../database/connection';
import { AuthenticatedRequest, getAuthUserId } from '../../middleware/auth';
import { createError, asyncHandler } from '../../middleware/errorHandler';
import { ErrorCodes } from '../../errors';
import { DatabaseIdSchema } from '../../../shared/validation/schemas';
import { BoardType, GameStatus } from '../../../shared/types/game';
import { getDisplayUsername } from '../user';
import { httpLogger } from '../../utils/logger';
import { routeParam } from '../../utils/routeParam';

// Largest value a 32-bit signed integer column (Prisma `skip`) accepts.
const MAX_OFFSET = 2147483647;

function toIsoTimestamp(value: Date | string | null | undefined): string | null {
  if (value == null) {
    return null;
  }
  if (value instanceof Date) {
    return Number.isNaN(value.getTime()) ? null : value.toISOString();
  }
  if (typeof value === 'string') {
    const parsed = new Date(value);
    return Number.isNaN(parsed.getTime()) ? null : parsed.toISOString();
  }
  return null;
}

/**
 * @openapi
 * /games/user/{userId}:
 *   get:
 *     summary: Get games for a specific user
 *     description: |
 *       Returns a list of games that a specific user has participated in.
 *       Results are paginated and sorted by creation date (newest first).
 *     tags: [Games]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: path
 *         name: userId
 *         required: true
 *         schema:
 *           type: string
 *         description: User ID
 *       - in: query
 *         name: limit
 *         schema:
 *           type: integer
 *           minimum: 1
 *           maximum: 100
 *           default: 10
 *         description: Number of results to return
 *       - in: query
 *         name: offset
 *         schema:
 *           type: integer
 *           minimum: 0
 *           default: 0
 *         description: Pagination offset
 *       - in: query
 *         name: status
 *         schema:
 *           type: string
 *           enum: [waiting, active, completed, abandoned, paused, finished, cancelled]
 *         description: A completed page also includes older finished games, returned as completed. Other filters are exact.
 *     responses:
 *       200:
 *         description: User games retrieved successfully
 *         content:
 *           application/json:
 *             schema:
 *               type: object
 *               properties:
 *                 success:
 *                   type: boolean
 *                   example: true
 *                 data:
 *                   type: object
 *                   properties:
 *                     games:
 *                       type: array
 *                       items:
 *                         type: object
 *                         properties:
 *                           id:
 *                             type: string
 *                           boardType:
 *                             type: string
 *                           status:
 *                             type: string
 *                           playerCount:
 *                             type: integer
 *                           maxPlayers:
 *                             type: integer
 *                           outcomeAvailable:
 *                             type: boolean
 *                             description: False when the completed game lacks a recorded result.
 *                           winnerId:
 *                             type: string
 *                             nullable: true
 *                           createdAt:
 *                             type: string
 *                             format: date-time
 *                           endedAt:
 *                             type: string
 *                             format: date-time
 *                             nullable: true
 *                           moveCount:
 *                             type: integer
 *                     pagination:
 *                       type: object
 *                       properties:
 *                         total:
 *                           type: integer
 *                         limit:
 *                           type: integer
 *                         offset:
 *                           type: integer
 *                         hasMore:
 *                           type: boolean
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
export function registerUserGamesRoute(router: Router): void {
  router.get(
    '/user/:userId',
    asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
      const userId = routeParam(req, 'userId');

      const userIdResult = DatabaseIdSchema.safeParse(userId);
      if (!userIdResult.success) {
        throw createError('Invalid user ID format', 400, 'INVALID_USER_ID');
      }

      const limit = Math.min(Math.max(parseInt(req.query.limit as string) || 10, 1), 100);
      const offset = Math.min(Math.max(parseInt(req.query.offset as string) || 0, 0), MAX_OFFSET);
      const statusParam = req.query.status as string | undefined;

      const validStatuses = new Set([
        'waiting',
        'active',
        'completed',
        'cancelled',
        'paused',
        'abandoned',
        'finished',
      ]);
      let status: PrismaGameStatus | undefined;
      if (statusParam) {
        if (!validStatuses.has(statusParam)) {
          throw createError(
            `Invalid status parameter. Must be one of: ${[...validStatuses].join(', ')}`,
            400,
            'INVALID_STATUS_PARAMETER'
          );
        }
        status = statusParam as PrismaGameStatus;
      }

      const prisma = getDatabaseClient();
      if (!prisma) {
        throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
      }

      const whereClause: Prisma.GameWhereInput = {
        ...(getAuthUserId(req) !== userId && { allowSpectators: true }),
        OR: [
          { player1Id: userId },
          { player2Id: userId },
          { player3Id: userId },
          { player4Id: userId },
        ],
      };

      if (status === 'completed') {
        whereClause.status = { in: ['completed', 'finished'] };
      } else if (status) {
        whereClause.status = status;
      }

      const [gamesResult, totalResult] = await Promise.all([
        withQueryTimeoutStrict(
          prisma.game.findMany({
            where: whereClause,
            // Equal creation times must have the same order on both sides of a page boundary.
            orderBy: [{ createdAt: 'desc' }, { id: 'desc' }],
            take: limit,
            skip: offset,
            include: {
              _count: {
                select: { moves: true },
              },
              winner: { select: { id: true, username: true } },
            },
          })
        ),
        withQueryTimeoutStrict(prisma.game.count({ where: whereClause })),
      ]);

      if (!gamesResult.success || !totalResult.success) {
        throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
      }

      const games = gamesResult.data;
      const total = totalResult.data;

      const formattedGames = games.map((game) => {
        const participantIds = [
          game.player1Id,
          game.player2Id,
          game.player3Id,
          game.player4Id,
        ].filter(Boolean);
        // An unreadable snapshot in one row must not erase the rest of a user's game history.
        let snapshot: Record<string, unknown> = {};
        let metadata: ReturnType<typeof replayMetadata> | undefined;
        try {
          snapshot = readGameSnapshot(game.gameState);
          metadata = replayMetadata({ ...game, gameState: snapshot });
        } catch {
          httpLogger.warn(req, 'User game history metadata unavailable', { gameId: game.id });
        }
        const ai = (snapshot.aiOpponents as { count?: number } | undefined)?.count;
        const playerCount = Math.min(
          game.maxPlayers,
          participantIds.length +
            (typeof ai === 'number' && Number.isInteger(ai) && ai > 0 ? ai : 0)
        );
        const result = metadata && 'result' in metadata ? metadata.result : undefined;
        const resultReason = result?.reason;
        const winnerSeat = result?.winner;
        // An AI may win without a winning account,
        // and missing result evidence alone does not establish a draw.
        const unavailable =
          (game.status === 'completed' || game.status === 'finished') &&
          !game.winnerId &&
          winnerSeat == null &&
          resultReason !== 'draw' &&
          resultReason !== 'game_completed' &&
          resultReason !== 'abandonment';
        const gameRecord = game as typeof game & { recordMetadata?: Prisma.JsonObject | null };
        const recordMetadata = gameRecord.recordMetadata;
        const source =
          typeof recordMetadata?.source === 'string' ? recordMetadata.source.trim() : '';

        const rawOutcome = gameRecord.outcome;
        const outcome =
          typeof rawOutcome === 'string' && rawOutcome.trim().length > 0
            ? rawOutcome.trim()
            : resultReason;

        return {
          id: game.id,
          boardType: game.boardType as BoardType,
          // The history and replay clients validate the whole completed page.
          // Preserve the old spelling for explicit finished and unfiltered reads.
          status:
            status === 'completed' && game.status === 'finished'
              ? 'completed'
              : (game.status as GameStatus),
          playerCount,
          numPlayers: playerCount,
          maxPlayers: game.maxPlayers,
          winnerId: game.winnerId,
          ...(winnerSeat != null && { winnerSeat }),
          ...(unavailable && { outcomeAvailable: false }),
          winnerName: game.winner ? getDisplayUsername(game.winner.username) : null,
          createdAt: toIsoTimestamp(game.createdAt) ?? new Date(0).toISOString(),
          endedAt: toIsoTimestamp(game.endedAt),
          moveCount: game._count.moves,
          isRated: gameRecord.isRated === true,
          // Keep the historical fallback for older clients without presenting
          // it as recorded metadata to the replay browser.
          source: source || 'online_game',
          ...(!source && { sourceAvailable: false }),
          // The draw category also holds tiebreak wins, so alone it does not show a draw.
          ...(outcome && (metadata || outcome !== 'draw') && { outcome }),
          ...(resultReason && { resultReason }),
        };
      });

      res.json({
        success: true,
        data: {
          games: formattedGames,
          pagination: {
            total,
            limit,
            offset,
            hasMore: offset + limit < total,
          },
        },
      });
    })
  );
}
