import { Router, Response } from 'express';
import { GameStatus as PrismaGameStatus } from '@prisma/client';
import { getDatabaseClient } from '../../database/connection';
import { AuthenticatedRequest, getAuthUserId } from '../../middleware/auth';
import { createError, asyncHandler } from '../../middleware/errorHandler';
import { GameIdParamSchema } from '../../../shared/validation/schemas';
import { validateParams } from '../../middleware/validateRequest';
import { readGameSnapshot } from '../../services/replayMetadata';
import { httpLogger, logger } from '../../utils/logger';
import type { GameRouteContext } from './routeContext';
import { assertUserIsGameParticipant } from './accessControl';
import { refreshSeatsBestEffort } from './seatRefresh';
import { routeParam } from '../../utils/routeParam';

/**
 * @openapi
 * /games/{gameId}/leave:
 *   post:
 *     summary: Leave or resign from a game
 *     description: |
 *       Leaves a waiting game or resigns from an active game.
 *
 *       If the game is **waiting**:
 *       - Remaining players keep their relative order. The first remaining player hosts.
 *       - If no players remain, the game is cancelled
 *
 *       If the game is **active**:
 *       - This counts as a resignation
 *       - With two players the game ends immediately
 *       - With three or four players the others play on, and the game ends at once
 *         only when one player has not left. A resignation during another player's
 *         turn takes effect when that turn ends
 *       - Rating changes are applied when the game ends (if rated)
 *
 *       Leaving an ended game is a no-op. A paused game keeps its seats.
 *     tags: [Games]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: path
 *         name: gameId
 *         required: true
 *         schema:
 *           type: string
 *           format: uuid
 *         description: Game ID to leave
 *     requestBody:
 *       description: Send the observed status so a delayed action cannot turn into a different action.
 *       content:
 *         application/json:
 *           schema:
 *             type: object
 *             properties:
 *               expectedStatus:
 *                 type: string
 *                 enum: [waiting, active]
 *     responses:
 *       200:
 *         description: Left/resigned from game successfully
 *         content:
 *           application/json:
 *             schema:
 *               type: object
 *               properties:
 *                 success:
 *                   type: boolean
 *                   example: true
 *                 message:
 *                   type: string
 *                   example: Left game successfully
 *       400:
 *         description: Invalid game ID format
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             example:
 *               success: false
 *               error:
 *                 code: GAME_INVALID_ID
 *                 message: Invalid game ID format
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       403:
 *         description: Not a participant in this game
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             example:
 *               success: false
 *               error:
 *                 code: GAME_ACCESS_DENIED
 *                 message: Access denied
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       409:
 *         description: Game already changed or paused. The requested action was not applied. Refresh before retrying.
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
export function registerLeaveGameRoute(router: Router, context: GameRouteContext): void {
  router.post(
    '/:gameId/leave',
    validateParams(GameIdParamSchema),
    asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
      const gameId = routeParam(req, 'gameId');
      const userId = getAuthUserId(req);

      const prisma = getDatabaseClient();
      if (!prisma) {
        throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
      }

      const game = await prisma.game.findUnique({
        where: { id: gameId },
      });

      if (!game) {
        throw createError('Game not found', 404, 'GAME_NOT_FOUND');
      }

      assertUserIsGameParticipant(userId, {
        player1Id: game.player1Id,
        player2Id: game.player2Id,
        player3Id: game.player3Id,
        player4Id: game.player4Id,
      });

      // Legacy callers can leave either state. A lobby click must never become
      // a resignation if another player starts the game while it is in flight.
      const expectedStatus: unknown = req.body?.expectedStatus;
      if (expectedStatus !== undefined) {
        if (expectedStatus !== 'waiting' && expectedStatus !== 'active') {
          throw createError(
            'Expected game status must be waiting or active.',
            400,
            'VALIDATION_ERROR'
          );
        }
        if (expectedStatus !== game.status) {
          throw createError(
            game.status === 'active'
              ? 'This game has started. You are still playing.'
              : 'The game status changed. Refresh the game before leaving.',
            409,
            'GAME_STATUS_CHANGED'
          );
        }
      }
      const wsServer = context.getWebSocketServer();

      if (game.status === PrismaGameStatus.active) {
        // A timeout can mean the durable result already committed. Never
        // choose a second winner or apply ratings outside the locked session.
        if (!wsServer?.handlePlayerResignFromHttp) {
          throw createError(
            'The game host is unavailable. Reconnect to resign.',
            503,
            'SERVER_SERVICE_UNAVAILABLE'
          );
        }
        const accepted = await wsServer
          .handlePlayerResignFromHttp(gameId, userId)
          .catch((err: unknown) => {
            logger.error('Failed to route resignation through GameSession', {
              gameId,
              userId,
              error: err instanceof Error ? err.message : String(err),
            });
            throw createError(
              'Could not confirm resignation. Reconnect to check the game.',
              503,
              'SERVER_SERVICE_UNAVAILABLE'
            );
          });
        if (!accepted)
          throw createError('Game changed. Refresh to see the result.', 409, 'GAME_NOT_ACTIVE');
        let winnerId: string | null = null;
        let playsOn = false;
        try {
          const updated = await prisma.game.findUnique({
            where: { id: gameId },
            select: { winnerId: true, status: true },
          });
          winnerId = updated?.winnerId ?? null;
          playsOn = updated?.status === PrismaGameStatus.active;
        } catch (lookupErr: unknown) {
          logger.warn('Failed to fetch winnerId after committed resignation', {
            gameId,
            userId,
            error: lookupErr instanceof Error ? lookupErr.message : String(lookupErr),
          });
        }
        if (game.allowSpectators && !playsOn) {
          try {
            wsServer.broadcastLobbyEvent('lobby:game_cancelled', { gameId });
          } catch (wsErr: unknown) {
            logger.warn('Failed to broadcast lobby cancellation after committed resignation', {
              gameId,
              userId,
              error: wsErr instanceof Error ? wsErr.message : String(wsErr),
            });
          }
        }
        httpLogger.info(req, 'Player resigned from game', { gameId, userId, winnerId, playsOn });
        res.json({
          success: true,
          message: 'Resigned from game',
          data: { winnerId, ...(playsOn && { playsOn }) },
        });
        return;
      }

      if (game.status === PrismaGameStatus.paused) {
        throw createError(
          'A paused game keeps its players. Resume before resigning.',
          409,
          'GAME_NOT_ACTIVE'
        );
      }
      if (game.status !== PrismaGameStatus.waiting) {
        // Seats on a completed record establish replay identity and private access.
        res.json({ success: true, message: 'Left game successfully' });
        return;
      }

      const remaining = [game.player1Id, game.player2Id, game.player3Id, game.player4Id].filter(
        (id): id is string => !!id && id !== userId
      );
      const empty = remaining.length === 0;
      let reserved = 0;
      try {
        const ai = readGameSnapshot(game.gameState).aiOpponents as { count?: unknown } | undefined;
        const rawReserved = ai?.count;
        if (typeof rawReserved === 'number' && Number.isInteger(rawReserved) && rawReserved > 0) {
          reserved = rawReserved;
        }
      } catch (snapshotErr: unknown) {
        logger.warn('Waiting game snapshot unavailable while leaving', {
          gameId,
          userId,
          error: snapshotErr instanceof Error ? snapshotErr.message : String(snapshotErr),
        });
      }
      // Close gaps only before play begins. A leaving host must not strand
      // the lobby with an empty first seat or move a bot into a human seat.
      await prisma.game
        .update({
          where: {
            id: gameId,
            status: PrismaGameStatus.waiting,
            player1Id: game.player1Id,
            player2Id: game.player2Id,
            player3Id: game.player3Id,
            player4Id: game.player4Id,
          },
          data: {
            player1Id: remaining[0] ?? null,
            player2Id: remaining[1] ?? null,
            player3Id: remaining[2] ?? null,
            player4Id: null,
            updatedAt: new Date(),
            ...(empty && { status: PrismaGameStatus.abandoned, endedAt: new Date() }),
          },
        })
        .catch((error: unknown) => {
          if (error && typeof error === 'object' && 'code' in error && error.code === 'P2025') {
            throw createError(
              'The seats changed. Refresh the game and try again.',
              409,
              'GAME_SEATS_CHANGED'
            );
          }
          throw error;
        });
      // The departure is already committed: a 500 here made clients retry into 403.
      await refreshSeatsBestEffort(
        async () => wsServer?.refreshSeatsAfterLeave?.(gameId, userId, empty),
        'Seat refresh failed after a committed leave',
        gameId,
        userId
      );
      if (wsServer) {
        try {
          if (!game.allowSpectators) {
            wsServer.notifyLobbyPlayers([...remaining, userId]);
          } else if (empty) {
            wsServer.broadcastLobbyEvent('lobby:game_cancelled', { gameId });
          } else {
            const maxPlayers =
              typeof game.maxPlayers === 'number' &&
              Number.isInteger(game.maxPlayers) &&
              game.maxPlayers > 0
                ? game.maxPlayers
                : remaining.length + reserved;
            wsServer.broadcastLobbyEvent('lobby:game_joined', {
              gameId,
              playerCount: Math.min(maxPlayers, remaining.length + reserved),
            });
          }
        } catch (wsErr: unknown) {
          logger.warn('Failed to publish lobby update after committed leave', {
            gameId,
            userId,
            error: wsErr instanceof Error ? wsErr.message : String(wsErr),
          });
        }
      }

      httpLogger.info(req, 'Player left game', { gameId, userId });

      res.json({
        success: true,
        message: 'Left game successfully',
      });
    })
  );
}
